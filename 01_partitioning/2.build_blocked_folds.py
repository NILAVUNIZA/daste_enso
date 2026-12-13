═══════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor, BaggingRegressor
from sklearn.metrics import f1_score

from pathlib import Path
DATA_ROOT = Path(os.environ.get("DASTE_DATA", "./data"))
OUT.mkdir(parents=True, exist_ok=True)

SEED, LEAD, WINDOW, THRESH = 42, 3, 12, 0.5
EMBARGO = 12                       # sequences held out between train and test
N_TEST = 89                        # same size as the published test set
OFFSET = WINDOW + LEAD - 1         # target of sequence i is at label i+14

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"device: {device}\n")


def r_of(a, b):
    return float(np.corrcoef(np.asarray(a).ravel(),
                             np.asarray(b).ravel())[0, 1])


def rmse_of(a, b):
    return float(np.sqrt(np.mean((np.asarray(a).ravel()
                                  - np.asarray(b).ravel()) ** 2)))


def phases(v):
    o = np.ones_like(np.asarray(v), dtype=int)
    o[np.asarray(v) >= THRESH] = 2
    o[np.asarray(v) <= -THRESH] = 0
    return o


def ym(label_index):
    m = int(label_index)
    return 1980 + m // 12, m % 12 + 1


# ═══════════════ PART A, the clean meta-feature matrix ═══════════════
print("=" * 70)
print("PART A, rebuilding the 442 x 30 meta-feature matrix")
print("=" * 70)

# The spatial and graph inputs are already built, normalised and saved.
# The restore cell loads them. Rebuilding them from raw fields would
# risk a different answer for no gain, so we use the published arrays.
# Only the ConvLSTM input is not saved, so that one we rebuild, with
# the same two notebook functions the training run used.

for nm in ('trained_ensemble', 'dagstnn_ensemble', 'trained_cnn3d_ensemble',
           'X_godas_spatial_n', 'X_godas_graph_nodes_n',
           'y_godas_spatial_reg', 'godas_input_decoded', 'godas_nino_label',
           'tropical_pacific_bounds', 'get_data_for_training',
           'prep_sequences'):
    if nm not in globals():
        raise SystemExit(
            f"MISSING: {nm}\n"
            "Run the restore cell, the data-preparation cell (Cell 42) "
            "and the architecture cells first, in the same session.")
print("all prerequisites present")

lab = np.asarray(godas_nino_label).ravel()                   # noqa: F821
print(f"godas_nino_label: {len(lab)} months, "
      f"{ym(0)[0]}-{ym(0)[1]:02d} to {ym(len(lab)-1)[0]}-"
      f"{ym(len(lab)-1)[1]:02d}")

Xs_n = np.asarray(X_godas_spatial_n)                         # noqa: F821
Xg_n = np.asarray(X_godas_graph_nodes_n)                     # noqa: F821
y_full = np.asarray(y_godas_spatial_reg).ravel()             # noqa: F821
N = len(y_full)
print(f"\nloaded arrays")
print(f"  spatial  {Xs_n.shape}   -> 3D-CNN")
print(f"  graph    {Xg_n.shape}   -> DA-GSTNN")
print(f"  targets  {y_full.shape}")
if not (len(Xs_n) == len(Xg_n) == N):
    raise SystemExit("the three loaded arrays disagree on length")

# ── GATE A1, the graph array must carry the CMIP5-fitted signature ───
_m, _s = float(np.nanmean(Xg_n)), float(np.nanstd(Xg_n))
print(f"\nGATE A1, graph signature: mean {_m:+.6f}  std {_s:.6f}")
print(f"          want roughly    mean -0.046283  std 2.892253")
if abs(_m) < 1e-6 and abs(_s - 1.0) < 1e-6:
    raise SystemExit(
        "  GODAS-fitted array detected. This is the one that gives "
        "DA-GSTNN r = 0.5846 instead of 0.6679. Re-run Cell 42 so the "
        "scaler is fitted on CMIP5, rebuild the array, then re-run.")
print("  CMIP5-fitted  OK")

# ── the ConvLSTM input, rebuilt with the notebook's own functions ────
# mu and sd were fitted on CMIP5 and saved inside the ConvLSTM
# checkpoint, so take them from there rather than from the session.
if isinstance(trained_ensemble, dict) and 'mu' in trained_ensemble:  # noqa
    _mu = np.asarray(trained_ensemble['mu'])                 # noqa: F821
    _sd = np.asarray(trained_ensemble['sd'])                 # noqa: F821
    print(f"\nConvLSTM mu/sd from the checkpoint, shapes "
          f"{_mu.shape} / {_sd.shape}")
elif 'mu' in globals() and 'sd' in globals():
    _mu, _sd = np.asarray(mu), np.asarray(sd)                # noqa: F821
    print("\nConvLSTM mu/sd from the session")
else:
    raise SystemExit("mu and sd not found, in the checkpoint or the session")

gd_f, gd_t, _gt = get_data_for_training(                     # noqa: F821
    godas_input_decoded, godas_nino_label, tropical_pacific_bounds)
Xc_t, yc_t = prep_sequences(gd_f, gd_t, _mu, _sd, WINDOW, LEAD)  # noqa
Xc = np.asarray(Xc_t)
print(f"ConvLSTM input rebuilt  {Xc.shape}")

if len(Xc) != N:
    raise SystemExit(
        f"ConvLSTM input has {len(Xc)} sequences, the saved arrays have "
        f"{N}. The two pipelines disagree, so stopping.")

# the two pipelines must agree on the targets, or the columns of
# F_full would be describing different months
_dy = float(np.max(np.abs(np.asarray(yc_t).ravel() - y_full)))
print(f"target agreement between the two pipelines: max |diff| {_dy:.2e}")
if _dy > 1e-4:
    raise SystemExit(
        "  the ConvLSTM pipeline and the saved arrays disagree on the "
        "targets. Stopping before anything is written.")
print("  aligned  OK")

# ── ensemble inference, tolerant of a shimmed wrapper class ──────────
#    The member networks carry the weights. The wrapper is only a
#    container, so if its class body was not re-defined this session
#    we iterate the members ourselves and get identical numbers.

KEYS = ('models', 'ensemble_models', 'member_models', 'nets',
        'estimators', 'ensemble')
SEQ = (list, tuple, nn.ModuleList)


def members_of(obj):
    """The trained member networks inside an ensemble wrapper.
    Handles a plain dict checkpoint, a plain-object wrapper, and an
    nn.Module wrapper that holds its members in a ModuleList."""
    if isinstance(obj, dict):
        for k in KEYS:
            v = obj.get(k)
            if isinstance(v, SEQ) and len(v):
                return list(v)
        mods = [v for v in obj.values() if isinstance(v, nn.Module)]
        if len(mods) > 1:
            return mods
    for k in KEYS:
        v = getattr(obj, k, None)
        if isinstance(v, SEQ) and len(v):
            return list(v)
    if isinstance(obj, SEQ) and len(obj):
        return list(obj)
    # A shimmed container is a plain object, so it has no .children().
    # Its restored __dict__ still carries nn.Module's _modules, so read
    # the submodule registry straight out of it.
    reg = getattr(obj, '_modules', None)
    if isinstance(reg, dict) and reg:
        for k in KEYS:
            v = reg.get(k)
            if isinstance(v, SEQ) and len(v):
                return list(v)
        lists = [v for v in reg.values()
                 if isinstance(v, SEQ) and len(v) > 1]
        if lists:
            return list(max(lists, key=len))
    try:
        kids = list(obj.children())
        lists = [c for c in kids if isinstance(c, nn.ModuleList) and len(c)]
        if lists:
            return list(max(lists, key=len))      # the widest ModuleList
        if len(kids) > 1:
            return kids
    except Exception:
        pass
    seen = (list(obj) if isinstance(obj, dict)
            else list(vars(obj))[:14] if hasattr(obj, '__dict__') else '?')
    raise SystemExit(
        f"cannot find the member networks inside "
        f"{type(obj).__name__}. Keys or attributes seen: {seen}")


def to_ns(a, n):
    """Normalise any ensemble output to (n_samples, n_models)."""
    a = np.asarray(a)
    if a.ndim == 3:                       # one axis is the lead horizon
        if a.shape[0] == n:               # (samples, models, horizon)
            a = a[:, :, -1]
        elif a.shape[1] == n:             # (models, samples, horizon)
            a = a[:, :, -1].T
        else:                             # (horizon, ...)
            return to_ns(a[-1], n)
    if a.ndim == 2 and a.shape[0] != n:
        a = a.T
    if a.ndim == 1:
        a = a.reshape(n, -1)
    return a


def run_members(obj, X, name, batch=64):
    """(n_samples, n_models). Uses the wrapper's own method when it
    survived the restore, otherwise loops the members directly."""
    n = len(X)
    for meth, kw, key in (
            ('predict_with_uncertainty', {}, 'members'),
            ('predict', {'return_uncertainty': True}, 'ensemble_members')):
        fn = getattr(obj, meth, None)
        if callable(fn):
            try:
                return to_ns(np.asarray(fn(X, **kw)[key]), n)
            except Exception as e:
                print(f"   {name}: {meth} failed ({e}), looping members")
            break
    mem = members_of(obj)
    print(f"   {name}: looping {len(mem)} members directly")
    Xt = torch.FloatTensor(X).to(device)
    cols = []
    for m in mem:
        m = m.eval().to(device)
        parts = [m(Xt[i:i + batch]).cpu().numpy()
                 for i in range(0, n, batch)]
        p = np.concatenate(parts, 0)
        cols.append(p[:, -1] if p.ndim == 2 and p.shape[1] > 1 else p.ravel())
    return np.column_stack(cols)


print("running the three ensembles on all 442 sequences ...")
with torch.no_grad():
    cv_m = run_members(trained_ensemble, Xc, 'MS-ConvLSTM')      # noqa: F821
    dg_m = run_members(dagstnn_ensemble, Xg_n, 'DA-GSTNN')       # noqa: F821
    cn_m = run_members(trained_cnn3d_ensemble, Xs_n, '3D-CNN')   # noqa: F821
for _nm, _a in (('MS-ConvLSTM', cv_m), ('DA-GSTNN', dg_m), ('3D-CNN', cn_m)):
    print(f"   {_nm:<12} {_a.shape}")
    if _a.shape != (N, 10):
        raise SystemExit(f"{_nm} resolved to {_a.shape}, expected ({N}, 10)")

F_full = np.column_stack([cv_m, dg_m, cn_m])
print(f"F_full: {F_full.shape}   (expect 442 x 30)")

# ── GATE A2, the published component values on the old test set ──────
sp = np.load(OUT / 'meta_splits_FIXED.npz')
tr_A = np.asarray(sp['train_idx']).ravel()
te_A = np.asarray(sp['test_idx']).ravel()
WANT = {'MS-ConvLSTM': (slice(0, 10), 0.6234, trained_ensemble),    # noqa
        'DA-GSTNN':    (slice(10, 20), 0.6679, dagstnn_ensemble),  # noqa
        '3D-CNN':      (slice(20, 30), 0.8130, trained_cnn3d_ensemble)}  # noqa


def member_weights(obj, k):
    """Per-member weights if the wrapper stored any, else None.
    Some of these ensembles average their members unevenly."""
    w = (obj.get('weights') if isinstance(obj, dict)
         else getattr(obj, 'weights', None))
    if w is None or len(np.ravel(w)) != k:
        return None
    w = np.asarray(w, dtype=float).ravel()
    return w / w.sum()


print("\nGATE A2, components on the published test set")
ok = True
for nm, (sl, want, obj) in WANT.items():
    blk = F_full[te_A, sl]
    r_simple = r_of(blk.mean(1), y_full[te_A])
    w = member_weights(obj, blk.shape[1])
    r_weight = r_of(blk @ w, y_full[te_A]) if w is not None else None

    # whichever averaging the published figure used is the right one
    cands = [('simple', r_simple)]
    if r_weight is not None:
        cands.append(('weighted', r_weight))
    how, got = min(cands, key=lambda c: abs(c[1] - want))
    good = abs(got - want) < 2e-3
    ok &= good

    extra = '' if r_weight is None else f"   (weighted {r_weight:.4f})"
    print(f"  {nm:13}{got:8.4f}  want {want:.4f}  [{how}]"
          f"{extra}  {'OK' if good else '<-- MISMATCH'}")
    if good and how == 'weighted':
        print(f"     NOTE: this block averages unevenly, weights "
              f"{np.round(w, 3)}")
        print("     the 30 columns are left as raw member predictions, "
              "which is what Stage III was fitted on. Reported here "
              "only so the Table 2 figure is traceable.")
if not ok:
    raise SystemExit(
        "\n  the rebuilt matrix does not reproduce Table 2. Stopping "
        "before anything is written. Send me this output.")

np.save(OUT / 'F_full_clean.npy', F_full)
np.save(OUT / 'y_full.npy', y_full)
print(f"\n  written {OUT/'F_full_clean.npy'}")
print(f"  written {OUT/'y_full.npy'}")
print("  these are on Drive, so they survive the runtime this time.")

# ═══════════════ PART B, the two partitions ══════════════════════════
print("\n" + "=" * 70)
print("PART B, Stage III on two partitions")
print("=" * 70)

#  Split B: contiguous test block at the end, embargo in front of it
te_B = np.arange(N - N_TEST, N)
tr_B = np.arange(0, N - N_TEST - EMBARGO)
emb_B = np.arange(N - N_TEST - EMBARGO, N - N_TEST)
print(f"\nSplit B construction")
print(f"  train    {len(tr_B):3}  sequences 0 to {tr_B[-1]}")
print(f"  embargo  {len(emb_B):3}  sequences {emb_B[0]} to {emb_B[-1]}  "
      f"(dropped)")
print(f"  test     {len(te_B):3}  sequences {te_B[0]} to {te_B[-1]}")
last_train_input = tr_B[-1] + WINDOW - 1
print(f"  last training input month  : label {last_train_input}")
print(f"  first test input month     : label {te_B[0]}")
print(f"  input windows disjoint     : "
      f"{'yes' if last_train_input < te_B[0] else 'NO'}")
print(f"  months between last train target and first test target: "
      f"{(te_B[0] + OFFSET) - (tr_B[-1] + OFFSET)}")


def monthly_climatology(labels):
    c = np.zeros(12)
    for m in range(12):
        c[m] = labels[m::12].mean()
    return c


CLIM = monthly_climatology(lab)


def evaluate(train_idx, test_idx, name):
    ytr, yte = y_full[train_idx], y_full[test_idx]
    Ftr, Fte = F_full[train_idx], F_full[test_idx]
    am = lambda Z: np.column_stack([Z[:, 0:10].mean(1), Z[:, 10:20].mean(1),
                                    Z[:, 20:30].mean(1)])

    ridge = RidgeCV(alphas=[1e-3, 1e-2, 1e-1, 1, 10.0])
    ridge.fit(am(Ftr), ytr)
    p_ridge = ridge.predict(am(Fte))

    base = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                     max_depth=4, subsample=0.8,
                                     random_state=SEED)
    meta = BaggingRegressor(estimator=base, n_estimators=10,
                            max_samples=1.0, random_state=SEED, n_jobs=-1)
    meta.fit(Ftr, ytr)
    p_meta = meta.predict(Fte)

    tgt = test_idx + OFFSET
    p_pers = lab[test_idx + WINDOW - 1]
    clim_te = CLIM[tgt % 12]
    e_pers, e_clim = rmse_of(p_pers, yte), rmse_of(clim_te, yte)

    rows = []
    for nm, pred in (('persistence', p_pers),
                     ('climatology', clim_te),
                     ('MS-ConvLSTM', Fte[:, 0:10].mean(1)),
                     ('DA-GSTNN', Fte[:, 10:20].mean(1)),
                     ('3D-CNN', Fte[:, 20:30].mean(1)),
                     ('RidgeCV', p_ridge),
                     ('DA-STE', p_meta)):
        e = rmse_of(pred, yte)
        rows.append(dict(
            split=name, model=nm,
            r=round(r_of(pred, yte), 4), RMSE=round(e, 4),
            RMSSS_clim=round(1 - e / e_clim, 4),
            RMSSS_pers=round(1 - e / e_pers, 4),
            phase_acc=round(float(np.mean(phases(pred) == phases(yte))) * 100, 2),
            macroF1=round(float(f1_score(phases(yte), phases(pred),
                                         average='macro', zero_division=0)), 4)))

    a, b = ym(tgt.min()), ym(tgt.max())
    tr_t = set(train_idx + OFFSET)
    adj = sum(1 for t in tgt if (t - 1 in tr_t) or (t + 1 in tr_t))
    print(f"\n{name}")
    print(f"  train {len(train_idx):3}, test {len(test_idx):3}, "
          f"test months {a[0]}-{a[1]:02d} to {b[0]}-{b[1]:02d}")
    print(f"  test months adjacent to a training month: "
          f"{adj} of {len(tgt)}  ({100*adj/len(tgt):.0f}%)")
    print(f"  ridge coefficients: {np.round(ridge.coef_, 4)}")
    return pd.DataFrame(rows), p_meta, adj


dfA, pA, adjA = evaluate(tr_A, te_A, 'A scattered (published)')
dfB, pB, adjB = evaluate(tr_B, te_B, 'B contiguous + embargo')

print("\n" + "=" * 70)
print("SIDE BY SIDE")
print("=" * 70)
both = pd.concat([dfA, dfB])
piv = both.pivot(index='model', columns='split',
                 values=['r', 'RMSE', 'RMSSS_pers'])
order = ['persistence', 'climatology', 'MS-ConvLSTM', 'DA-GSTNN',
         '3D-CNN', 'RidgeCV', 'DA-STE']
print(piv.reindex(order).to_string())

both.to_csv(OUT / 'split_comparison.csv', index=False)
np.savez(OUT / 'meta_splits_CONTIGUOUS.npz',
         train_idx=tr_B, test_idx=te_B, embargo_idx=emb_B)
print(f"\n  written {OUT/'split_comparison.csv'}")
print(f"  written {OUT/'meta_splits_CONTIGUOUS.npz'}")

# ═══════════════ PART C, what the response letter needs ══════════════
print("\n" + "=" * 70)
print("PART C, numbers for the response")
print("=" * 70)

dA = dfA.set_index('model')
dB = dfB.set_index('model')
print(f"\n  DA-STE r        A {dA.loc['DA-STE','r']:.4f}  "
      f"B {dB.loc['DA-STE','r']:.4f}   "
      f"change {dB.loc['DA-STE','r'] - dA.loc['DA-STE','r']:+.4f}")
print(f"  persistence r   A {dA.loc['persistence','r']:.4f}  "
      f"B {dB.loc['persistence','r']:.4f}")
mA = dA.loc['DA-STE','r'] - dA.loc['persistence','r']
mB = dB.loc['DA-STE','r'] - dB.loc['persistence','r']
print(f"  margin over persistence   A {mA:+.4f}   B {mB:+.4f}")
print(f"  RMSSS vs persistence      A "
      f"{dA.loc['DA-STE','RMSSS_pers']:+.4f}   "
      f"B {dB.loc['DA-STE','RMSSS_pers']:+.4f}")
print(f"\n  adjacency   A {adjA}/{len(te_A)}   B {adjB}/{len(te_B)}")

#  how much of Split B's test set was inside Split A's Stage II target
overlap = len(np.intersect1d(te_B, tr_A))
print(f"\n  CAVEAT TO DISCLOSE")
print(f"  {overlap} of the {len(te_B)} Split B test sequences were in the "
      f"Split A training set,")
print(f"  so Stage II saw them as unlabelled target data. Split B is "
      f"therefore")
print(f"  still slightly optimistic. Fully removing this needs Stage II "
      f"re-run on")
print(f"  the Split B training months only.")

print("\nSend me this entire output.")