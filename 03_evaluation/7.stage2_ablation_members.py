#  PREREQUISITES, in this session
#    - contiguous_split_rebuild.py has run, so F_full_clean.npy and
#      y_full.npy are on Drive
#    - X_godas_graph_nodes_n and godas_nino_label are in memory
#    - the DA-GSTNN architecture cells have run, so the member class
#      can be reconstructed
#
#  Four to eight minutes. One model is run over 442 sequences, the rest
#  is Stage III refitting.
# ═══════════════════════════════════════════════════════════════════════

import pickle
import types
import pathlib
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor, BaggingRegressor

# ── locate the data folder ───────────────────────────────────────────
#  Set DASTE_DATA to the folder holding the arrays and this is used
#  directly. Otherwise the newest folder under Drive that contains all
#  of NEED is taken. Nothing is hard-coded, so the deposited copy
#  carries no author folder names.
NEED = ('F_full_clean.npy', 'y_full.npy')

def find_root():
    env = os.environ.get('DASTE_DATA')
    if env and all((pathlib.Path(env) / n).is_file() for n in NEED):
        return pathlib.Path(env)
    for base in (pathlib.Path('/content/drive/MyDrive/Work 1'),
                 pathlib.Path('/content/drive/MyDrive'),
                 pathlib.Path('.')):
        if not base.is_dir():
            continue
        for hit in sorted(base.rglob(NEED[0]),
                          key=lambda p: p.stat().st_mtime, reverse=True):
            if all((hit.parent / n).is_file() for n in NEED):
                return hit.parent
    raise SystemExit(
        "Could not find " + ", ".join(NEED) + ".\n"
        "Set DASTE_DATA to the folder that holds them, for example\n"
        "    import os; os.environ['DASTE_DATA'] = '/content/drive/MyDrive/...'")

OUT = find_root()
print("using", OUT)

SEED, LEAD, WINDOW = 42, 3, 12
OFFSET = WINDOW + LEAD - 1
EMBARGO, K_FOLDS = 12, 5
N_BOOT, BOOT_BLOCK = 2000, 12
LO, HI = 2.5, 97.5

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"device: {device}")

# ── prerequisites ────────────────────────────────────────────────────
for f in ('F_full_clean.npy', 'y_full.npy', 'dagstnn_noDA.pt'):
    if not (OUT / f).exists():
        raise SystemExit(f"MISSING: {OUT/f}")
for nm in ('X_godas_graph_nodes_n', 'godas_nino_label'):
    if nm not in globals():
        raise SystemExit(f"MISSING: {nm}\nRun Cell 42 and the restore "
                         f"cell in this session first.")

F = np.load(OUT / 'F_full_clean.npy')
y = np.load(OUT / 'y_full.npy').ravel()
lab = np.asarray(godas_nino_label).ravel()               # noqa: F821
Xg = np.asarray(X_godas_graph_nodes_n)                   # noqa: F821
N = len(y)
CV = F[:, 0:10]            # MS-ConvLSTM members
DA = F[:, 10:20]           # DA-GSTNN members, Stage II applied
CN = F[:, 20:30]           # 3D-CNN members
print(f"F {F.shape}   graph {Xg.shape}   labels {len(lab)}")


def r_of(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def rmse_of(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float).ravel()
                                  - np.asarray(b, float).ravel()) ** 2)))


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (np.nan, np.nan) if v.size == 0 else (
        float(np.percentile(v, LO)), float(np.percentile(v, HI)))


def ym(i):
    return f"{1980 + int(i)//12}-{int(i)%12+1:02d}"


# ═══════════ PART 0, load the no-DA model, whatever shape it is ══════
print("\n" + "=" * 72)
print("PART 0, identifying dagstnn_noDA.pt")
print("=" * 72)


class _Shim:
    pass


_shimmed = []


class _Tolerant(pickle.Unpickler):
    def find_class(self, mod, name):
        try:
            return super().find_class(mod, name)
        except (AttributeError, ModuleNotFoundError):
            _shimmed.append(f"{mod}.{name}")
            return type(name, (_Shim,), {})


_tol = types.ModuleType('tolerant_pickle')
_tol.Unpickler, _tol.load = _Tolerant, pickle.load
_tol.Pickler, _tol.dump = pickle.Pickler, pickle.dump
_tol.HIGHEST_PROTOCOL = pickle.HIGHEST_PROTOCOL

obj = torch.load(OUT / 'dagstnn_noDA.pt', map_location=device,
                 pickle_module=_tol, weights_only=False)
print(f"  top level type: {type(obj).__name__}")
if _shimmed:
    print(f"  shimmed containers: {sorted(set(_shimmed))}")


def find_modules(o, depth=0):
    """Every nn.Module reachable inside the checkpoint."""
    if isinstance(o, nn.Module):
        return [o]
    if depth > 2:
        return []
    found = []
    if isinstance(o, dict):
        for v in o.values():
            found += find_modules(v, depth + 1)
    elif isinstance(o, (list, tuple)):
        for v in o:
            found += find_modules(v, depth + 1)
    elif hasattr(o, '__dict__'):
        for k, v in list(vars(o).items()):
            if k in ('_parameters', '_buffers'):
                continue
            found += find_modules(v, depth + 1)
    return found


nets = find_modules(obj)
if not nets:
    # a bare state_dict, so rebuild the architecture and load into it
    sd = obj.get('state_dict', obj) if isinstance(obj, dict) else obj
    if not (isinstance(sd, dict) and
            all(torch.is_tensor(v) for v in sd.values())):
        raise SystemExit(
            f"cannot find a network in dagstnn_noDA.pt. Top level is "
            f"{type(obj).__name__}, keys "
            f"{list(obj)[:10] if isinstance(obj, dict) else 'n/a'}")
    if 'DAGSTNN' not in globals() or 'DA_GSTNN_CONFIG' not in globals():
        raise SystemExit(
            "dagstnn_noDA.pt holds only weights, so the DAGSTNN class "
            "and DA_GSTNN_CONFIG must be in the session. Run Step 3.7 "
            "and Step 3.9, then re-run this script.")
    mp = dict(DA_GSTNN_CONFIG['model_params'])            # noqa: F821
    mp['use_domain_classifier'] = False
    net = DAGSTNN(**mp)                                   # noqa: F821
    missing, unexpected = net.load_state_dict(sd, strict=False)
    print(f"  rebuilt from a state_dict, missing {len(missing)}, "
          f"unexpected {len(unexpected)}")
    if len(missing) > 5:
        raise SystemExit(
            f"  too many missing keys to trust this reconstruction: "
            f"{list(missing)[:8]}")
    nets = [net]

print(f"  networks found: {len(nets)}  "
      f"({', '.join(sorted({type(n).__name__ for n in nets}))})")
if len(nets) > 1:
    print("  NOTE: more than one network inside. Using all of them, so "
          "the no-DA side is itself an ensemble and the matched "
          "comparison below changes meaning. Check this before quoting.")


# ── run the no-DA model over all 442 sequences ───────────────────────
def run_net(net, X, batch=64):
    net = net.eval().to(device)
    Xt = torch.FloatTensor(X).to(device)
    with torch.no_grad():
        parts = [net(Xt[i:i + batch]).cpu().numpy()
                 for i in range(0, len(Xt), batch)]
    p = np.concatenate(parts, 0)
    return p[:, -1] if p.ndim == 2 and p.shape[1] > 1 else p.ravel()


print("\n  running the no-DA model over all 442 sequences ...")
NODA = np.column_stack([run_net(n, Xg) for n in nets])
print(f"  no-DA predictions {NODA.shape}")
noda_mean = NODA.mean(1)

# a sanity check that the no-DA model is a real trained network and not
# a degenerate one, which would make the ablation look spuriously strong
if np.std(noda_mean) < 1e-6:
    raise SystemExit("  the no-DA model outputs a constant. Stopping.")
print(f"  output spread: std {np.std(noda_mean):.4f}  "
      f"(targets std {np.std(y):.4f})")

# ═══════════ PART 1, branch level, matched one against one ═══════════
print("\n" + "=" * 72)
print("PART 1, branch level, no-DA against each DA member")
print("=" * 72)

da_r = np.array([r_of(DA[:, j], y) for j in range(DA.shape[1])])
da_e = np.array([rmse_of(DA[:, j], y) for j in range(DA.shape[1])])
nd_r, nd_e = r_of(noda_mean, y), rmse_of(noda_mean, y)

print(f"\n  evaluated on all {N} months, {ym(OFFSET)} to {ym(N-1+OFFSET)}")
print(f"\n  {'DA members, r':<22}{np.round(da_r, 4)}")
print(f"  {'DA member r range':<22}{da_r.min():.4f} to {da_r.max():.4f}, "
      f"median {np.median(da_r):.4f}")
print(f"  {'no-DA, r':<22}{nd_r:.4f}")
beat = int((da_r > nd_r).sum())
print(f"  DA members beating no-DA: {beat} of {len(da_r)}")
print(f"\n  {'DA member RMSE range':<22}{da_e.min():.4f} to {da_e.max():.4f}, "
      f"median {np.median(da_e):.4f}")
print(f"  {'no-DA, RMSE':<22}{nd_e:.4f}")
print(f"\n  for reference only, the ten-member DA mean: "
      f"r {r_of(DA.mean(1), y):.4f}, RMSE {rmse_of(DA.mean(1), y):.4f}")
print("  that figure carries a bagging advantage the no-DA side does "
      "not have, so it is not the ablation number.")

# paired bootstrap, no-DA against the MEDIAN DA member
med_j = int(np.argsort(da_r)[len(da_r) // 2])
med = DA[:, med_j]
print(f"\n  paired bootstrap, no-DA against DA member {med_j} "
      f"(the median member)")


def block_idx(n, block, rng):
    k = int(np.ceil(n / block))
    s = rng.integers(0, n, size=k)
    return np.concatenate([(x + np.arange(block)) % n for x in s])[:n]


rng = np.random.default_rng(SEED)
d_r, d_e = [], []
for _ in range(N_BOOT):
    s = block_idx(N, BOOT_BLOCK, rng)
    ys = y[s]
    d_r.append(r_of(med[s], ys) - r_of(noda_mean[s], ys))
    d_e.append(rmse_of(med[s], ys) - rmse_of(noda_mean[s], ys))
rlo, rhi = ci(d_r)
elo, ehi = ci(d_e)
print(f"    r, DA minus no-DA      {r_of(med, y) - nd_r:+.4f}  "
      f"[{rlo:+.3f}, {rhi:+.3f}]  "
      f"{'excludes zero, DA helps' if rlo > 0 else ('excludes zero, DA HURTS' if rhi < 0 else 'includes zero, not separable')}")
print(f"    RMSE, DA minus no-DA   {rmse_of(med, y) - nd_e:+.4f}  "
      f"[{elo:+.3f}, {ehi:+.3f}]  "
      f"{'excludes zero, DA helps' if ehi < 0 else ('excludes zero, DA HURTS' if elo > 0 else 'includes zero, not separable')}")

# ═══════════ PART 2, system level, under the strict protocol ═════════
print("\n" + "=" * 72)
print(f"PART 2, full system, blocked K={K_FOLDS} with embargo {EMBARGO}")
print("=" * 72)
print("  the graph slot is swapped, every other column is identical")


def folds_blocked(n, k, emb):
    edges = np.linspace(0, n, k + 1).astype(int)
    out = []
    for j in range(k):
        te = np.arange(edges[j], edges[j + 1])
        tr = np.setdiff1d(np.arange(n),
                          np.arange(max(edges[j] - emb, 0),
                                    min(edges[j + 1] + emb, n)))
        out.append((tr, te))
    return out


FOLDS = folds_blocked(N, K_FOLDS, EMBARGO)
gap = min(int(np.min(np.abs(te[:, None] - tr[None, :])))
          for tr, te in FOLDS)
print(f"  smallest train-to-test separation {gap} sequences, "
      f"{'OK' if gap >= WINDOW else 'TOO SMALL'}")
if gap < WINDOW:
    raise SystemExit("embargo too small")


def oof(branch, use_gbr=False):
    """Out-of-fold predictions for a system whose graph slot holds
    `branch`, a single column. Everything else is held fixed."""
    pred = np.zeros(N)
    for tr, te in FOLDS:
        if use_gbr:
            Z = np.column_stack([CV, branch, CN])      # 21 columns
            base = GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.05, max_depth=4,
                subsample=0.8, random_state=SEED)
            m = BaggingRegressor(estimator=base, n_estimators=10,
                                 max_samples=1.0, random_state=SEED,
                                 n_jobs=-1).fit(Z[tr], y[tr])
            pred[te] = m.predict(Z[te])
        else:
            Z = np.column_stack([CV.mean(1), branch, CN.mean(1)])
            m = RidgeCV(alphas=[1e-3, 1e-2, 1e-1, 1, 10.0]).fit(
                Z[tr], y[tr])
            pred[te] = m.predict(Z[te])
    return pred


print(f"\n  RidgeCV path, three architecture means, all ten DA members")
sys_rows = []
nd_sys = oof(noda_mean, use_gbr=False)
nd_sys_r, nd_sys_e = r_of(nd_sys, y), rmse_of(nd_sys, y)
da_sys_r, da_sys_e = [], []
for j in range(DA.shape[1]):
    p = oof(DA[:, j], use_gbr=False)
    da_sys_r.append(r_of(p, y))
    da_sys_e.append(rmse_of(p, y))
    sys_rows.append(dict(path='RidgeCV', branch=f'DA member {j}',
                         r=round(da_sys_r[-1], 4),
                         RMSE=round(da_sys_e[-1], 4)))
da_sys_r, da_sys_e = np.array(da_sys_r), np.array(da_sys_e)
sys_rows.append(dict(path='RidgeCV', branch='no-DA',
                     r=round(nd_sys_r, 4), RMSE=round(nd_sys_e, 4)))

print(f"    system with DA member : r {da_sys_r.min():.4f} to "
      f"{da_sys_r.max():.4f}, median {np.median(da_sys_r):.4f}")
print(f"    system with no-DA     : r {nd_sys_r:.4f}")
print(f"    DA members giving a better system: "
      f"{int((da_sys_r > nd_sys_r).sum())} of {len(da_sys_r)}")
print(f"    system with DA member : RMSE {da_sys_e.min():.4f} to "
      f"{da_sys_e.max():.4f}, median {np.median(da_sys_e):.4f}")
print(f"    system with no-DA     : RMSE {nd_sys_e:.4f}")

print(f"\n  GBR path, 21 matched columns, median DA member only")
da_gbr = oof(DA[:, med_j], use_gbr=True)
nd_gbr = oof(noda_mean, use_gbr=True)
print(f"    with DA member {med_j} : r {r_of(da_gbr, y):.4f}  "
      f"RMSE {rmse_of(da_gbr, y):.4f}")
print(f"    with no-DA        : r {r_of(nd_gbr, y):.4f}  "
      f"RMSE {rmse_of(nd_gbr, y):.4f}")
sys_rows += [dict(path='GBR', branch=f'DA member {med_j}',
                  r=round(r_of(da_gbr, y), 4),
                  RMSE=round(rmse_of(da_gbr, y), 4)),
             dict(path='GBR', branch='no-DA',
                  r=round(r_of(nd_gbr, y), 4),
                  RMSE=round(rmse_of(nd_gbr, y), 4))]

print(f"\n  paired bootstrap on the GBR path, DA minus no-DA")
rng = np.random.default_rng(SEED)
g_r, g_e = [], []
for _ in range(N_BOOT):
    s = block_idx(N, BOOT_BLOCK, rng)
    ys = y[s]
    g_r.append(r_of(da_gbr[s], ys) - r_of(nd_gbr[s], ys))
    g_e.append(rmse_of(da_gbr[s], ys) - rmse_of(nd_gbr[s], ys))
rlo2, rhi2 = ci(g_r)
elo2, ehi2 = ci(g_e)
print(f"    r     {r_of(da_gbr, y) - r_of(nd_gbr, y):+.4f}  "
      f"[{rlo2:+.3f}, {rhi2:+.3f}]  "
      f"{'excludes zero, DA helps' if rlo2 > 0 else ('excludes zero, DA HURTS' if rhi2 < 0 else 'includes zero, not separable')}")
print(f"    RMSE  {rmse_of(da_gbr, y) - rmse_of(nd_gbr, y):+.4f}  "
      f"[{elo2:+.3f}, {ehi2:+.3f}]  "
      f"{'excludes zero, DA helps' if ehi2 < 0 else ('excludes zero, DA HURTS' if elo2 > 0 else 'includes zero, not separable')}")

# ── save ─────────────────────────────────────────────────────────────
pd.DataFrame(sys_rows).to_csv(OUT / 'ablation_system.csv', index=False)
pd.DataFrame(dict(member=np.arange(len(da_r)), branch_r=np.round(da_r, 4),
                  branch_RMSE=np.round(da_e, 4),
                  system_r=np.round(da_sys_r, 4),
                  system_RMSE=np.round(da_sys_e, 4))
             ).to_csv(OUT / 'ablation_branch.csv', index=False)
np.save(OUT / 'noDA_predictions.npy', noda_mean)
print("\n" + "=" * 72)
print("written to Drive")
print("  ablation_branch.csv, ablation_system.csv, noDA_predictions.npy")
print("=" * 72)
