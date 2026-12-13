# ═══════════════════════════════════════════════════════════════════════
#  THE DECIDING TEST, SKILL AGAINST PERSISTENCE ACROSS LEAD TIME
#
#  Everything run so far is h = 3, which is the worst possible lead at
#  which to make this paper's case. Persistence on Nino 3.4 at three
#  months has r near 0.80 because the index barely moves in a quarter.
#  Persistence decays fast with lead, so the question the paper lives or
#  dies on is whether DA-STE clears it anywhere.
#
#  WHAT THIS IS, STATED PRECISELY, BECAUSE IT MATTERS FOR THE LETTER
#    Stage I and Stage II are frozen. They were trained at h = 3 and are
#    NOT retrained here. Their 30 outputs are treated as state features
#    describing the input window, and STAGE III IS REFITTED AT EACH LEAD
#    to map those features onto the target L months after the window
#    ends. That is a legitimate forecast system and it is how the result
#    must be described. It is NOT a claim that the networks themselves
#    were trained at each lead.
#
#    The comparison with persistence stays fair at every lead, because
#    both sides see exactly the same information: the observed state at
#    the final month of the input window, and nothing after it.
#
#  PROTOCOL
#    Blocked K-fold with embargo, the strict protocol, at every lead.
#    The embargo GROWS with lead, to WINDOW + L sequences, so that no
#    training target can fall inside a test input window and no training
#    window can contain a test target. A fixed 12-month embargo would
#    leak at long lead, which is a trap worth avoiding by construction.
#
#  PREREQUISITES
#    F_full_clean.npy and y_full.npy on Drive, godas_nino_label in
#    memory. No network inference. Five to ten minutes.
# ═══════════════════════════════════════════════════════════════════════

import pathlib
import os
import numpy as np
import pandas as pd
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

SEED, WINDOW = 42, 12
LEADS = (1, 3, 6, 9, 12, 18, 24)
K_FOLDS = 5
N_BOOT, BOOT_BLOCK = 2000, 12
LO, HI = 2.5, 97.5
MIN_TRAIN = 100

for f in ('F_full_clean.npy', 'y_full.npy'):
    if not (OUT / f).exists():
        raise SystemExit(f"MISSING: {OUT/f}\nRun the rebuild script first.")
if 'godas_nino_label' not in globals():
    raise SystemExit("MISSING: godas_nino_label\nRun Cell 42 first.")

F = np.load(OUT / 'F_full_clean.npy')
lab = np.asarray(godas_nino_label).ravel()               # noqa: F821
NSEQ, NLAB = len(F), len(lab)
print(f"F {F.shape}   labels {NLAB}")

MODELS = ('persistence', 'climatology', 'MS-ConvLSTM', 'DA-GSTNN',
          '3D-CNN', 'RidgeCV', 'DA-STE')
CLIM = np.array([lab[m::12].mean() for m in range(12)])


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


def block_idx(n, block, rng):
    k = int(np.ceil(n / block))
    s = rng.integers(0, n, size=k)
    return np.concatenate([(x + np.arange(block)) % n for x in s])[:n]


def n_eff(a, b):
    def lag1(v):
        v = np.asarray(v, float).ravel() - np.mean(v)
        d = float((v * v).sum())
        return float((v[:-1] * v[1:]).sum() / d) if d > 0 else 0.0
    p = min(max(lag1(a) * lag1(b), -0.99), 0.99)
    return len(np.asarray(a).ravel()) * (1 - p) / (1 + p)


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


rows, margin_rows = [], []
print(f"\n{'lead':>5}{'n':>6}{'emb':>5}{'n_eff':>7}  "
      f"{'persist r':>10}{'DA-STE r':>10}{'3D-CNN r':>10}"
      f"{'margin':>9}  {'95% CI':<18}verdict")
print("-" * 104)

for L in LEADS:
    # sequences whose target still exists in the label series
    last = NLAB - 1 - (WINDOW - 1) - L
    idx = np.arange(0, min(NSEQ, last + 1))
    n = len(idx)
    if n < 200:
        print(f"{L:>5}{n:>6}   lead too long for this record, skipped")
        continue

    yL = lab[idx + WINDOW - 1 + L]          # target L months after window
    pers = lab[idx + WINDOW - 1]            # last observed month
    clim = CLIM[(idx + WINDOW - 1 + L) % 12]
    FL = F[idx]

    # embargo grows with lead, so no training target can sit inside a
    # test input window, and no training window can contain a test target
    emb = WINDOW + L
    FOLDS = folds_blocked(n, K_FOLDS, emb)
    FOLDS = [(tr, te) for tr, te in FOLDS if len(tr) >= MIN_TRAIN]
    gap = min(int(np.min(np.abs(te[:, None] - tr[None, :])))
              for tr, te in FOLDS)
    if gap <= WINDOW - 1 + L:
        raise SystemExit(
            f"lead {L}: separation {gap} is not larger than "
            f"{WINDOW - 1 + L}, a training target could reach a test "
            f"window. Stopping rather than reporting a leaky number.")

    pred = {m: np.full(n, np.nan) for m in MODELS}
    pred['persistence'], pred['climatology'] = pers, clim
    pred['MS-ConvLSTM'] = FL[:, 0:10].mean(1)
    pred['DA-GSTNN'] = FL[:, 10:20].mean(1)
    pred['3D-CNN'] = FL[:, 20:30].mean(1)

    for tr, te in FOLDS:
        am = lambda Z: np.column_stack([Z[:, 0:10].mean(1),
                                        Z[:, 10:20].mean(1),
                                        Z[:, 20:30].mean(1)])
        ridge = RidgeCV(alphas=[1e-3, 1e-2, 1e-1, 1, 10.0]).fit(
            am(FL[tr]), yL[tr])
        pred['RidgeCV'][te] = ridge.predict(am(FL[te]))
        base = GradientBoostingRegressor(n_estimators=200,
                                         learning_rate=0.05, max_depth=4,
                                         subsample=0.8, random_state=SEED)
        meta = BaggingRegressor(estimator=base, n_estimators=10,
                                max_samples=1.0, random_state=SEED,
                                n_jobs=-1).fit(FL[tr], yL[tr])
        pred['DA-STE'][te] = meta.predict(FL[te])

    ok = np.isfinite(pred['DA-STE'])          # months actually predicted
    yv = yL[ok]
    pv = {m: np.asarray(pred[m])[ok] for m in MODELS}

    ne = n_eff(yv, pv['DA-STE'])
    e_p = rmse_of(pv['persistence'], yv)
    e_c = rmse_of(pv['climatology'], yv)
    for m in MODELS:
        e = rmse_of(pv[m], yv)
        rows.append(dict(lead=L, model=m, n=int(ok.sum()),
                         embargo=emb, n_eff=round(ne, 1),
                         r=round(r_of(pv[m], yv), 4), RMSE=round(e, 4),
                         RMSSS_pers=round(1 - e / e_p, 4),
                         RMSSS_clim=round(1 - e / e_c, 4)))

    # paired bootstrap, DA-STE against persistence on the same resample
    rng = np.random.default_rng(SEED)
    d_r, d_s = [], []
    for _ in range(N_BOOT):
        s = block_idx(len(yv), BOOT_BLOCK, rng)
        ys = yv[s]
        d_r.append(r_of(pv['DA-STE'][s], ys) - r_of(pv['persistence'][s], ys))
        ep = rmse_of(pv['persistence'][s], ys)
        d_s.append(1 - rmse_of(pv['DA-STE'][s], ys) / ep if ep > 0 else np.nan)
    mlo, mhi = ci(d_r)
    slo, shi = ci(d_s)
    point = r_of(pv['DA-STE'], yv) - r_of(pv['persistence'], yv)
    v = ('AHEAD' if mlo > 0 else
         'BEHIND' if mhi < 0 else 'not separable')
    # Correlation and skill score diverge at long lead. Persistence
    # there has near-zero correlation but a very large error, while a
    # damped forecast has modest correlation and much smaller error.
    # Judging on correlation alone would report no skill on a lead
    # where the skill score is strongly positive, so both are tested.
    vs = ('AHEAD' if slo > 0 else
          'BEHIND' if shi < 0 else 'not separable')
    print(f"{L:>5}{int(ok.sum()):>6}{emb:>5}{ne:>7.1f}  "
          f"{r_of(pv['persistence'], yv):>10.4f}"
          f"{r_of(pv['DA-STE'], yv):>10.4f}"
          f"{r_of(pv['3D-CNN'], yv):>10.4f}"
          f"{point:>+9.4f}  [{mlo:+6.3f}, {mhi:+6.3f}]  "
          f"r:{v:<14} RMSSS:{vs}")
    margin_rows.append(dict(lead=L, n=int(ok.sum()), n_eff=round(ne, 1),
                            pers_r=round(r_of(pv['persistence'], yv), 4),
                            daste_r=round(r_of(pv['DA-STE'], yv), 4),
                            cnn_r=round(r_of(pv['3D-CNN'], yv), 4),
                            margin_r=round(point, 4),
                            margin_lo=round(mlo, 4), margin_hi=round(mhi, 4),
                            RMSSS=round(1 - rmse_of(pv['DA-STE'], yv)
                                        / e_p, 4),
                            RMSSS_lo=round(slo, 4), RMSSS_hi=round(shi, 4),
                            verdict_r=v, verdict_RMSSS=vs))

df = pd.DataFrame(rows)
mg = pd.DataFrame(margin_rows)
df.to_csv(OUT / 'multilead_strict.csv', index=False)
mg.to_csv(OUT / 'multilead_margins.csv', index=False)

print("\n" + "=" * 90)
print("FULL TABLE, pooled out-of-fold under the strict protocol")
print("=" * 90)
piv = df.pivot(index='model', columns='lead', values='r')
print("\ncorrelation")
print(piv.reindex(list(MODELS)).round(4).to_string())
print("\nRMSE skill score against persistence  (0 means no better)")
print(df.pivot(index='model', columns='lead',
               values='RMSSS_pers').reindex(list(MODELS)).round(4).to_string())

print("\n" + "=" * 90)
print("THE ANSWER")
print("=" * 90)
a_r = sorted(mg[mg.verdict_r == 'AHEAD'].lead.astype(int).tolist())
a_s = sorted(mg[mg.verdict_RMSSS == 'AHEAD'].lead.astype(int).tolist())
print(f"\n  significantly ahead of persistence on CORRELATION at "
      f"h = {a_r if a_r else 'no lead'}")
print(f"  significantly ahead of persistence on RMSE SKILL  at "
      f"h = {a_s if a_s else 'no lead'}")

if a_s or a_r:
    both = sorted(set(a_r) | set(a_s))
    print(f"\n  The paper has a skill claim, at h = {both}.")
    print("  It belongs at those leads and must be reported against "
          "persistence\n  with these intervals, and with h = 3 shown "
          "alongside rather than\n  omitted. Skill that appears on RMSE "
          "but not on correlation is a\n  real result and should be "
          "described as what it is: smaller errors\n  from a damped "
          "forecast, not better phase tracking.")
else:
    print("\n  DA-STE is not significantly ahead of persistence at any "
          "lead, on\n  either measure.")
    ns = sorted(set(mg[mg.verdict_r == 'not separable'].lead.astype(int))
                | set(mg[mg.verdict_RMSSS == 'not separable']
                      .lead.astype(int)))
    if ns:
        print(f"  Closest it comes, not separable from persistence, at "
              f"h = {ns}.")
    print("\n  There is no forecast-skill claim to defend. What remains "
          "is the\n  distribution-alignment result and the evaluation-"
          "protocol finding,\n  both of which are real and neither of "
          "which is a skill claim.")

print(f"\n  written {OUT/'multilead_strict.csv'}")
print(f"  written {OUT/'multilead_margins.csv'}")

