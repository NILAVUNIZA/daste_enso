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

SEED, LEAD, WINDOW = 42, 3, 12
OFFSET = WINDOW + LEAD - 1
N_BOOT = 2000
BLOCKS = (6, 12, 18)          # 6 is the published choice
PRIMARY = 6
LO, HI = 2.5, 97.5

# ── load ─────────────────────────────────────────────────────────────
for f in ('F_full_clean.npy', 'y_full.npy', 'meta_splits_CONTIGUOUS.npz',
          'meta_splits_FIXED.npz'):
    if not (OUT / f).exists():
        raise SystemExit(
            f"MISSING: {OUT/f}\nRun contiguous_split_rebuild.py first.")
if 'godas_nino_label' not in globals():
    raise SystemExit(
        "MISSING: godas_nino_label\nRun the data-preparation cell "
        "(Cell 42) in this session first.")

F = np.load(OUT / 'F_full_clean.npy')
y = np.load(OUT / 'y_full.npy').ravel()
lab = np.asarray(godas_nino_label).ravel()               # noqa: F821

spA = np.load(OUT / 'meta_splits_FIXED.npz')
spB = np.load(OUT / 'meta_splits_CONTIGUOUS.npz')
SPLITS = {
    'A scattered (published)': (np.sort(np.asarray(spA['train_idx']).ravel()),
                                np.sort(np.asarray(spA['test_idx']).ravel())),
    'B contiguous + embargo':  (np.sort(np.asarray(spB['train_idx']).ravel()),
                                np.sort(np.asarray(spB['test_idx']).ravel())),
}
print(f"F {F.shape}   y {y.shape}   labels {len(lab)}")


def ym(i):
    return 1980 + int(i) // 12, int(i) % 12 + 1


def r_of(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def rmse_of(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float).ravel()
                                  - np.asarray(b, float).ravel()) ** 2)))


def clim_table(labels):
    return np.array([labels[m::12].mean() for m in range(12)])


CLIM = clim_table(lab)


# ── Stage III, refitted per split, exactly as the rebuild does ───────
def predictions(tr, te):
    """Test-set predictions for every model on one split."""
    ytr = y[tr]
    Ftr, Fte = F[tr], F[te]

    def am(Z):
        return np.column_stack([Z[:, 0:10].mean(1), Z[:, 10:20].mean(1),
                                Z[:, 20:30].mean(1)])

    ridge = RidgeCV(alphas=[1e-3, 1e-2, 1e-1, 1, 10.0]).fit(am(Ftr), ytr)

    base = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                     max_depth=4, subsample=0.8,
                                     random_state=SEED)
    meta = BaggingRegressor(estimator=base, n_estimators=10, max_samples=1.0,
                            random_state=SEED, n_jobs=-1).fit(Ftr, ytr)

    return {
        'persistence': lab[te + WINDOW - 1],
        'climatology': CLIM[(te + OFFSET) % 12],
        'MS-ConvLSTM': Fte[:, 0:10].mean(1),
        'DA-GSTNN':    Fte[:, 10:20].mean(1),
        '3D-CNN':      Fte[:, 20:30].mean(1),
        'RidgeCV':     ridge.predict(am(Fte)),
        'DA-STE':      meta.predict(Fte),
    }


# ── moving-block bootstrap ───────────────────────────────────────────
def block_indices(n, block, rng):
    """One resample of length n, built from wrapped moving blocks."""
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=k)
    idx = np.concatenate([(s + np.arange(block)) % n for s in starts])
    return idx[:n]


def n_effective(a, b):
    """Bretherton effective sample size from lag-1 autocorrelation.
    Measured in ARRAY order, which is calendar order for Split B and
    scattered order for Split A. That difference is the whole point."""
    def lag1(v):
        v = np.asarray(v, float).ravel()
        v = v - v.mean()
        d = float((v * v).sum())
        return float((v[:-1] * v[1:]).sum() / d) if d > 0 else 0.0
    n = len(np.asarray(a).ravel())
    p = lag1(a) * lag1(b)
    p = min(max(p, -0.99), 0.99)
    return n * (1 - p) / (1 + p), lag1(a), lag1(b)


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan
    return float(np.percentile(v, LO)), float(np.percentile(v, HI))


def bootstrap(yte, preds, block, n_boot=N_BOOT, seed=SEED):
    """Resample the test set once per draw and score every quantity on
    the SAME draw, so differences between models stay paired."""
    rng = np.random.default_rng(seed)
    n = len(yte)
    names = list(preds)
    acc = {nm: {'r': [], 'RMSE': []} for nm in names}
    marg = {'r_vs_pers': [], 'r_vs_cnn': [],
            'RMSSS_pers': [], 'rmse_vs_cnn': []}

    for _ in range(n_boot):
        s = block_indices(n, block, rng)
        ys = yte[s]
        cur = {}
        for nm in names:
            p = np.asarray(preds[nm]).ravel()[s]
            rr, ee = r_of(p, ys), rmse_of(p, ys)
            acc[nm]['r'].append(rr)
            acc[nm]['RMSE'].append(ee)
            cur[nm] = (rr, ee)
        marg['r_vs_pers'].append(cur['DA-STE'][0] - cur['persistence'][0])
        marg['r_vs_cnn'].append(cur['DA-STE'][0] - cur['3D-CNN'][0])
        e_p = cur['persistence'][1]
        marg['RMSSS_pers'].append(1 - cur['DA-STE'][1] / e_p
                                  if e_p > 0 else np.nan)
        marg['rmse_vs_cnn'].append(cur['DA-STE'][1] - cur['3D-CNN'][1])
    return acc, marg


# ═══════════════════════ run ═════════════════════════════════════════
rows, margin_rows, sens_rows = [], [], []

for split, (tr, te) in SPLITS.items():
    yte = y[te]
    preds = predictions(tr, te)
    tgt = te + OFFSET
    a, b = ym(tgt.min()), ym(tgt.max())

    print("\n" + "=" * 70)
    print(f"{split}")
    print("=" * 70)
    print(f"  train {len(tr)}, test {len(te)}, "
          f"test targets {a[0]}-{a[1]:02d} to {b[0]}-{b[1]:02d}")

    neff, l1y, l1p = n_effective(yte, preds['DA-STE'])
    print(f"  lag-1 autocorrelation in array order: "
          f"truth {l1y:+.3f}, DA-STE {l1p:+.3f}")
    print(f"  effective sample size: {neff:.1f} of {len(te)} months")

    acc, marg = bootstrap(yte, preds, PRIMARY)

    print(f"\n  point estimates with {100-2*LO:.0f}% moving-block "
          f"intervals, block {PRIMARY}")
    print(f"  {'model':<14}{'r':>8}  {'95% CI':<18}"
          f"{'RMSE':>8}  {'95% CI':<18}")
    for nm in ('persistence', 'climatology', 'MS-ConvLSTM', 'DA-GSTNN',
               '3D-CNN', 'RidgeCV', 'DA-STE'):
        p = preds[nm]
        r_pt, e_pt = r_of(p, yte), rmse_of(p, yte)
        rlo, rhi = ci(acc[nm]['r'])
        elo, ehi = ci(acc[nm]['RMSE'])
        print(f"  {nm:<14}{r_pt:8.4f}  [{rlo:6.3f}, {rhi:6.3f}]    "
              f"{e_pt:8.4f}  [{elo:6.3f}, {ehi:6.3f}]")
        rows.append(dict(split=split, model=nm, n_eff=round(neff, 1),
                         r=round(r_pt, 4), r_lo=round(rlo, 4),
                         r_hi=round(rhi, 4), RMSE=round(e_pt, 4),
                         RMSE_lo=round(elo, 4), RMSE_hi=round(ehi, 4)))

    # ── the paired comparisons, the decisive part ────────────────────
    print("\n  PAIRED differences, same resample for both models")
    pt = {
        'DA-STE r minus persistence r':
            r_of(preds['DA-STE'], yte) - r_of(preds['persistence'], yte),
        'DA-STE r minus 3D-CNN r':
            r_of(preds['DA-STE'], yte) - r_of(preds['3D-CNN'], yte),
        'DA-STE RMSSS against persistence':
            1 - rmse_of(preds['DA-STE'], yte)
              / rmse_of(preds['persistence'], yte),
        'DA-STE RMSE minus 3D-CNN RMSE':
            rmse_of(preds['DA-STE'], yte) - rmse_of(preds['3D-CNN'], yte),
    }
    keymap = {'DA-STE r minus persistence r': 'r_vs_pers',
              'DA-STE r minus 3D-CNN r': 'r_vs_cnn',
              'DA-STE RMSSS against persistence': 'RMSSS_pers',
              'DA-STE RMSE minus 3D-CNN RMSE': 'rmse_vs_cnn'}
    for label, point in pt.items():
        d = np.asarray(marg[keymap[label]], float)
        lo, hi = ci(d)
        # An interval can exclude zero in EITHER direction. Report the
        # separation and the direction as two separate facts, because
        # "significantly worse" is not the same as "not separable" and
        # reading one as the other would misstate the result.
        excl = (lo > 0) or (hi < 0)
        # for RMSE and for RMSE differences a lower value is better
        lower_is_better = 'RMSE minus' in label
        favourable = (hi < 0) if lower_is_better else (lo > 0)
        if not excl:
            verdict = 'includes zero, not separable'
        elif favourable:
            verdict = 'excludes zero, DA-STE ahead'
        else:
            verdict = 'excludes zero, DA-STE BEHIND'
        print(f"    {label:<36}{point:+8.4f}  "
              f"[{lo:+6.3f}, {hi:+6.3f}]  {verdict}")
        margin_rows.append(dict(split=split, quantity=label,
                                point=round(point, 4), lo=round(lo, 4),
                                hi=round(hi, 4), excludes_zero=bool(excl),
                                favours_daste=bool(favourable),
                                verdict=verdict))

    # ── block length sensitivity ─────────────────────────────────────
    print(f"\n  block length sensitivity on the margin over persistence")
    for bl in BLOCKS:
        _, mg = bootstrap(yte, preds, bl)
        lo, hi = ci(mg['r_vs_pers'])
        slo, shi = ci(mg['RMSSS_pers'])
        tag = '  <- published' if bl == PRIMARY else ''
        print(f"    block {bl:>2}   r margin [{lo:+6.3f}, {hi:+6.3f}]"
              f"   RMSSS [{slo:+6.3f}, {shi:+6.3f}]{tag}")
        sens_rows.append(dict(split=split, block=bl,
                              r_margin_lo=round(lo, 4),
                              r_margin_hi=round(hi, 4),
                              RMSSS_lo=round(slo, 4), RMSSS_hi=round(shi, 4)))

# ── save ─────────────────────────────────────────────────────────────
pd.DataFrame(rows).to_csv(OUT / 'bootstrap_both_splits.csv', index=False)
pd.DataFrame(margin_rows).to_csv(OUT / 'bootstrap_margins.csv', index=False)
pd.DataFrame(sens_rows).to_csv(OUT / 'bootstrap_block_sensitivity.csv',
                               index=False)

print("\n" + "=" * 70)
print("written to Drive")
print("  bootstrap_both_splits.csv")
print("  bootstrap_margins.csv")
print("  bootstrap_block_sensitivity.csv")
print("=" * 70)
