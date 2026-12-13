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
EMBARGO = 12                 # >= WINDOW, so no two windows can overlap
N_BOOT = 2000
BLOCKS = (6, 12, 18, 24)     # bootstrap block lengths to report
PRIMARY_BLOCK = 12           # pooled series is contiguous, so 6 is short
LO, HI = 2.5, 97.5

SCHEMES = [('blocked K=5', 'blocked', 5),
           ('blocked K=8', 'blocked', 8),
           ('rolling origin, 5', 'rolling', 5)]

# ── load ─────────────────────────────────────────────────────────────
for f in ('F_full_clean.npy', 'y_full.npy'):
    if not (OUT / f).exists():
        raise SystemExit(
            f"MISSING: {OUT/f}\nRun contiguous_split_rebuild.py first.")
if 'godas_nino_label' not in globals():
    raise SystemExit("MISSING: godas_nino_label\nRun Cell 42 first.")

F = np.load(OUT / 'F_full_clean.npy')
y = np.load(OUT / 'y_full.npy').ravel()
lab = np.asarray(godas_nino_label).ravel()               # noqa: F821
N = len(y)
print(f"F {F.shape}   y {y.shape}   labels {len(lab)}")


def ym(i):
    return 1980 + int(i) // 12, int(i) % 12 + 1


def ymstr(i):
    a = ym(i)
    return f"{a[0]}-{a[1]:02d}"


def r_of(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def rmse_of(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float).ravel()
                                  - np.asarray(b, float).ravel()) ** 2)))


CLIM = np.array([lab[m::12].mean() for m in range(12)])

MODELS = ('persistence', 'climatology', 'MS-ConvLSTM', 'DA-GSTNN',
          '3D-CNN', 'RidgeCV', 'DA-STE')


# ── fold construction ────────────────────────────────────────────────
def folds_blocked(n, k, emb):
    """K contiguous test blocks. Training excludes the block and an
    embargo on BOTH sides, so no training window touches a test one."""
    edges = np.linspace(0, n, k + 1).astype(int)
    out = []
    for j in range(k):
        te = np.arange(edges[j], edges[j + 1])
        lo, hi = edges[j] - emb, edges[j + 1] + emb
        tr = np.setdiff1d(np.arange(n), np.arange(max(lo, 0),
                                                  min(hi, n)))
        out.append((tr, te))
    return out


ROLL_TEST = 60      # fixed test block, anchored at the end of the record
MIN_TRAIN = 100     # below this a fold measures small-sample fitting,
                    # not the method, so it is excluded and said so


def folds_rolling(n, k, emb, test_size=ROLL_TEST):
    """Expanding window, blocks anchored at the end of the record.
    Each block uses only sequences that precede it, minus the embargo.
    A fixed test size keeps the first training set large enough to be
    a fair test. Sizing the blocks by n // (k+1) instead leaves the
    first fold with about 65 sequences, which is not."""
    out = []
    for j in range(k):
        start = n - (k - j) * test_size
        if start <= emb:
            continue
        te = np.arange(start, min(start + test_size, n))
        tr = np.arange(0, start - emb)
        out.append((tr, te))
    return out


def make_folds(kind, k):
    return (folds_blocked(N, k, EMBARGO) if kind == 'blocked'
            else folds_rolling(N, k, EMBARGO))


# ── Stage III, refitted per fold ─────────────────────────────────────
def fit_predict(tr, te):
    ytr, Ftr, Fte = y[tr], F[tr], F[te]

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


# ── bootstrap, paired across models within each resample ─────────────
def block_indices(n, block, rng):
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=k)
    idx = np.concatenate([(s + np.arange(block)) % n for s in starts])
    return idx[:n]


def n_effective(a, b):
    def lag1(v):
        v = np.asarray(v, float).ravel()
        v = v - v.mean()
        d = float((v * v).sum())
        return float((v[:-1] * v[1:]).sum() / d) if d > 0 else 0.0
    p = min(max(lag1(a) * lag1(b), -0.99), 0.99)
    return len(np.asarray(a).ravel()) * (1 - p) / (1 + p)


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (np.nan, np.nan) if v.size == 0 else (
        float(np.percentile(v, LO)), float(np.percentile(v, HI)))


def verdict(lo, hi, lower_is_better=False):
    excl = (lo > 0) or (hi < 0)
    fav = (hi < 0) if lower_is_better else (lo > 0)
    if not excl:
        return 'includes zero, not separable', excl, fav
    return ('excludes zero, DA-STE ahead' if fav
            else 'excludes zero, DA-STE BEHIND'), excl, fav


def bootstrap_pooled(yp, preds, block, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(yp)
    acc = {m: {'r': [], 'RMSE': []} for m in MODELS}
    marg = {'r_vs_pers': [], 'r_vs_cnn': [],
            'RMSSS_pers': [], 'rmse_vs_cnn': []}
    for _ in range(n_boot):
        s = block_indices(n, block, rng)
        ys = yp[s]
        cur = {}
        for m in MODELS:
            p = preds[m][s]
            rr, ee = r_of(p, ys), rmse_of(p, ys)
            acc[m]['r'].append(rr)
            acc[m]['RMSE'].append(ee)
            cur[m] = (rr, ee)
        marg['r_vs_pers'].append(cur['DA-STE'][0] - cur['persistence'][0])
        marg['r_vs_cnn'].append(cur['DA-STE'][0] - cur['3D-CNN'][0])
        ep = cur['persistence'][1]
        marg['RMSSS_pers'].append(1 - cur['DA-STE'][1] / ep
                                  if ep > 0 else np.nan)
        marg['rmse_vs_cnn'].append(cur['DA-STE'][1] - cur['3D-CNN'][1])
    return acc, marg


# ═══════════════════════════ run ═════════════════════════════════════
fold_rows, pooled_rows, margin_rows, sens_rows = [], [], [], []

for name, kind, k in SCHEMES:
    folds = make_folds(kind, k)
    print("\n" + "=" * 72)
    print(f"{name}   embargo {EMBARGO} sequences on "
          f"{'both sides' if kind == 'blocked' else 'the near side'}")
    print("=" * 72)

    # ── integrity of the design, checked not assumed ─────────────────
    gaps, covered = [], []
    for tr, te in folds:
        if len(tr) == 0:
            continue
        gaps.append(int(np.min(np.abs(te[:, None] - tr[None, :]))))
        covered.append(te)
    min_gap = min(gaps)
    cov = np.unique(np.concatenate(covered))
    print(f"  folds {len(folds)}, months predicted out of fold "
          f"{len(cov)} of {N}")
    print(f"  smallest train-to-test separation: {min_gap} sequences")
    if min_gap < WINDOW:
        raise SystemExit(
            f"  embargo too small, windows of length {WINDOW} would "
            f"overlap at a separation of {min_gap}")
    print(f"  input windows disjoint everywhere: yes")

    # ── fold loop ────────────────────────────────────────────────────
    pooled = {m: [] for m in MODELS}
    yp, order = [], []
    print(f"\n  {'fold':<6}{'train':>7}{'test':>6}  {'period':<20}"
          f"{'DA-STE r':>10}{'pers r':>9}")
    for j, (tr, te) in enumerate(folds, 1):
        if len(tr) < MIN_TRAIN:
            print(f"  {j:<6}{len(tr):>7}{len(te):>6}  "
                  f"{'SKIPPED, train < ' + str(MIN_TRAIN):<20}")
            continue
        pr = fit_predict(tr, te)
        tgt = te + OFFSET
        for m in MODELS:
            pooled[m].append(np.asarray(pr[m]).ravel())
        yp.append(y[te])
        order.append(te)
        rd, rp = r_of(pr['DA-STE'], y[te]), r_of(pr['persistence'], y[te])
        print(f"  {j:<6}{len(tr):>7}{len(te):>6}  "
              f"{ymstr(tgt.min()) + ' to ' + ymstr(tgt.max()):<20}"
              f"{rd:>10.4f}{rp:>9.4f}")
        fold_rows.append(dict(scheme=name, fold=j, n_train=len(tr),
                              n_test=len(te), start=ymstr(tgt.min()),
                              end=ymstr(tgt.max()),
                              daste_r=round(rd, 4), pers_r=round(rp, 4)))

    # ── pool, in time order ──────────────────────────────────────────
    idx = np.concatenate(order)
    srt = np.argsort(idx)
    yp = np.concatenate(yp)[srt]
    preds = {m: np.concatenate(pooled[m])[srt] for m in MODELS}

    neff = n_effective(yp, preds['DA-STE'])
    print(f"\n  pooled out-of-fold months: {len(yp)}")
    print(f"  effective sample size: {neff:.1f}   "
          f"(single contiguous Split B gave 3.7)")

    acc, marg = bootstrap_pooled(yp, preds, PRIMARY_BLOCK)
    print(f"\n  pooled skill, 95% moving-block intervals, "
          f"block {PRIMARY_BLOCK}")
    print(f"  {'model':<14}{'r':>8}  {'95% CI':<18}"
          f"{'RMSE':>8}  {'95% CI':<18}")
    for m in MODELS:
        rp_, ep_ = r_of(preds[m], yp), rmse_of(preds[m], yp)
        rlo, rhi = ci(acc[m]['r'])
        elo, ehi = ci(acc[m]['RMSE'])
        print(f"  {m:<14}{rp_:8.4f}  [{rlo:6.3f}, {rhi:6.3f}]    "
              f"{ep_:8.4f}  [{elo:6.3f}, {ehi:6.3f}]")
        pooled_rows.append(dict(scheme=name, model=m, n=len(yp),
                                n_eff=round(neff, 1), r=round(rp_, 4),
                                r_lo=round(rlo, 4), r_hi=round(rhi, 4),
                                RMSE=round(ep_, 4), RMSE_lo=round(elo, 4),
                                RMSE_hi=round(ehi, 4)))

    print("\n  PAIRED differences, same resample for both models")
    e_p = rmse_of(preds['persistence'], yp)
    spec = [
        ('DA-STE r minus persistence r', 'r_vs_pers',
         r_of(preds['DA-STE'], yp) - r_of(preds['persistence'], yp), False),
        ('DA-STE r minus 3D-CNN r', 'r_vs_cnn',
         r_of(preds['DA-STE'], yp) - r_of(preds['3D-CNN'], yp), False),
        ('DA-STE RMSSS against persistence', 'RMSSS_pers',
         1 - rmse_of(preds['DA-STE'], yp) / e_p, False),
        ('DA-STE RMSE minus 3D-CNN RMSE', 'rmse_vs_cnn',
         rmse_of(preds['DA-STE'], yp) - rmse_of(preds['3D-CNN'], yp), True),
    ]
    for label, key, point, lower_better in spec:
        lo, hi = ci(marg[key])
        v, excl, fav = verdict(lo, hi, lower_better)
        print(f"    {label:<36}{point:+8.4f}  "
              f"[{lo:+6.3f}, {hi:+6.3f}]  {v}")
        margin_rows.append(dict(scheme=name, quantity=label,
                                point=round(point, 4), lo=round(lo, 4),
                                hi=round(hi, 4), excludes_zero=bool(excl),
                                favours_daste=bool(fav), verdict=v))

    print("\n  block length sensitivity, margin over persistence")
    for bl in BLOCKS:
        _, mg = bootstrap_pooled(yp, preds, bl)
        lo, hi = ci(mg['r_vs_pers'])
        slo, shi = ci(mg['RMSSS_pers'])
        tag = '  <- primary' if bl == PRIMARY_BLOCK else ''
        print(f"    block {bl:>2}   r margin [{lo:+6.3f}, {hi:+6.3f}]"
              f"   RMSSS [{slo:+6.3f}, {shi:+6.3f}]{tag}")
        sens_rows.append(dict(scheme=name, block=bl,
                              r_margin_lo=round(lo, 4),
                              r_margin_hi=round(hi, 4),
                              RMSSS_lo=round(slo, 4), RMSSS_hi=round(shi, 4)))

# ── save ─────────────────────────────────────────────────────────────
pd.DataFrame(fold_rows).to_csv(OUT / 'blockedcv_folds.csv', index=False)
pd.DataFrame(pooled_rows).to_csv(OUT / 'blockedcv_pooled.csv', index=False)
pd.DataFrame(margin_rows).to_csv(OUT / 'blockedcv_margins.csv', index=False)
pd.DataFrame(sens_rows).to_csv(OUT / 'blockedcv_block_sensitivity.csv',
                               index=False)
print("\n" + "=" * 72)
print("written to Drive")
for f in ('blockedcv_folds.csv', 'blockedcv_pooled.csv',
          'blockedcv_margins.csv', 'blockedcv_block_sensitivity.csv'):
    print("  " + f)
print("=" * 72)
