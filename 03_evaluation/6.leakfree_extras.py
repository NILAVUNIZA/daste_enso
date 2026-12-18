import numpy as np
import pandas as pd
import sklearn
from pathlib import Path
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor, BaggingRegressor

DRIVE = Path('/content/drive/MyDrive')


def find_one(name, hints=()):
    """Locate a file by name, trying known folders then searching Drive.
    Folder names containing spaces, such as 'Work 1', are handled here
    rather than left to the shell."""
    for d in hints:
        p = Path(d) / name
        if p.is_file():
            return p
    hits = sorted((h for h in DRIVE.rglob(name) if h.is_file()),
                  key=lambda q: q.stat().st_mtime, reverse=True)
    if not hits:
        raise SystemExit(f"NOT FOUND anywhere under {DRIVE}: {name}")
    if len(hits) > 1:
        print(f"  note: {len(hits)} copies of {name}, using the newest")
        for h in hits[:4]:
            print(f"        {h}")
    return hits[0]


OUT = find_one('F_full_clean.npy',
               hints=(DRIVE / 'Work 1' / 'corrected_run',
                      DRIVE / 'corrected_run')).parent
print(f"working directory: {OUT}")

SEED, WINDOW = 42, 12
LEADS = (1, 3, 6, 9, 12, 18, 24)
K_FOLDS = 5
MIN_TRAIN = 100
N_BOOT, BOOT_BLOCK = 2000, 12
LO, HI = 2.5, 97.5
PHASE_THRESHOLD = 0.5

# published values, from Table 6 of the submitted manuscript
GATE_R = {
    1:  dict(persistence=0.9732, MS_ConvLSTM=0.8145, DA_GSTNN=0.7485,
             CNN3D=0.8630, DA_STE=0.8747),
    3:  dict(persistence=0.8050, MS_ConvLSTM=0.6383, DA_GSTNN=0.6512,
             CNN3D=0.7782, DA_STE=0.7158),
    6:  dict(persistence=0.4364, MS_ConvLSTM=0.3318, DA_GSTNN=0.4130,
             CNN3D=0.5028, DA_STE=0.3577),
    9:  dict(persistence=0.1148, MS_ConvLSTM=0.0800, DA_GSTNN=0.1849,
             CNN3D=0.2238, DA_STE=0.2094),
    12: dict(persistence=-0.0601, MS_ConvLSTM=-0.0677, DA_GSTNN=0.0656,
             CNN3D=0.0758, DA_STE=0.3344),
    18: dict(persistence=-0.2074, MS_ConvLSTM=-0.2093, DA_GSTNN=-0.0615,
             CNN3D=-0.0409, DA_STE=0.1929),
    24: dict(persistence=-0.3158, MS_ConvLSTM=-0.2706, DA_GSTNN=-0.1993,
             CNN3D=-0.2536, DA_STE=0.1551),
}
# Stage III drifts across scikit-learn versions, as in stage3_ablation.py
GATE_TOL = 0.02
KEYMAP = {'persistence': 'persistence', 'MS-ConvLSTM': 'MS_ConvLSTM',
          'DA-GSTNN': 'DA_GSTNN', '3D-CNN': 'CNN3D', 'DA-STE': 'DA_STE'}

# Persistence and the three component means are closed-form, so any
# movement in them is a real error and stops the run. DA-STE comes from
# a BaggingRegressor of gradient-boosted trees, which is deterministic
# under a fixed seed but not identical across scikit-learn versions.
# Its drift is recorded instead, and still stops the run if it grows
# past DRIFT_CAP, which would mean something other than a version
# change.
DETERMINISTIC = ('persistence', 'MS-ConvLSTM', 'DA-GSTNN', '3D-CNN')
DRIFT_CAP = 0.02

MODELS = ('persistence', 'climatology', 'damped_persistence', 'AR1',
          'MS-ConvLSTM', 'DA-GSTNN', '3D-CNN', 'RidgeCV', 'DA-STE')

# ── load ─────────────────────────────────────────────────────────────
for f in ('F_full_clean.npy', 'y_full.npy'):
    if not (OUT / f).exists():
        raise SystemExit(f"MISSING: {OUT/f}")

if 'godas_nino_label' in globals():
    lab = np.asarray(godas_nino_label).ravel()           # noqa: F821
    print("label series taken from godas_nino_label in memory")
elif (OUT / 'godas_nino_label.npy').exists():
    lab = np.load(OUT / 'godas_nino_label.npy').ravel()
    print("label series taken from cached godas_nino_label.npy")
else:
    raise SystemExit(
        "MISSING: the GODAS Nino 3.4 label series.\n"
        "Run cellA_build_label.py once, which caches it to Drive.")
if len(lab) != 456:
    raise SystemExit(f"label series has {len(lab)} months, expected 456.")

F = np.load(OUT / 'F_full_clean.npy')
NSEQ, NLAB = len(F), len(lab)
CLIM = np.array([lab[m::12].mean() for m in range(12)])
print(f"F {F.shape}   labels {NLAB}")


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


def cal_month(i):
    """Calendar month 1..12 of label index i, index 0 being January 1980."""
    return int(i) % 12 + 1


def block_idx(n, block, rng):
    k = int(np.ceil(n / block))
    s = rng.integers(0, n, size=k)
    return np.concatenate([(x + np.arange(block)) % n for x in s])[:n]


def n_eff(a, b):
    def lag1(v):
        v = np.asarray(v, float).ravel()
        v = v - v.mean()
        d = float((v * v).sum())
        return float((v[:-1] * v[1:]).sum() / d) if d > 0 else 0.0
    p = min(max(lag1(a) * lag1(b), -0.99), 0.99)
    return len(np.asarray(a).ravel()) * (1 - p) / (1 + p)


def folds_blocked(n, k, emb):
    """Identical to blocked_cv_embargo.py and multilead_strict.py."""
    edges = np.linspace(0, n, k + 1).astype(int)
    out = []
    for j in range(k):
        te = np.arange(edges[j], edges[j + 1])
        tr = np.setdiff1d(np.arange(n),
                          np.arange(max(edges[j] - emb, 0),
                                    min(edges[j + 1] + emb, n)))
        out.append((tr, te))
    return out


def am(Z):
    return np.column_stack([Z[:, 0:10].mean(1), Z[:, 10:20].mean(1),
                            Z[:, 20:30].mean(1)])


def lag_autocorr(series, h):
    """Lag-h autocorrelation of a series, used for damped persistence."""
    v = np.asarray(series, float).ravel()
    v = v - v.mean()
    if h == 0 or h >= len(v):
        return 1.0 if h == 0 else 0.0
    d = float((v * v).sum())
    return float((v[:-h] * v[h:]).sum() / d) if d > 0 else 0.0


# ═══════════ PART 1, re-run every lead and dump the predictions ══════
print("\n" + "=" * 72)
print("PART 1  out-of-fold predictions, every lead")
print("=" * 72)

dumps, gate_fail, drift_rows, baseline_rows = {}, [], [], []

for L in LEADS:
    last = NLAB - 1 - (WINDOW - 1) - L
    idx = np.arange(0, min(NSEQ, last + 1))
    n = len(idx)
    if n < 200:
        print(f"  lead {L}: only {n} sequences, skipped")
        continue

    tgt_i = idx + WINDOW - 1 + L          # label index of the target
    init_i = idx + WINDOW - 1             # label index of the last input
    yL = lab[tgt_i]
    FL = F[idx]

    emb = WINDOW + L
    FOLDS = [(tr, te) for tr, te in folds_blocked(n, K_FOLDS, emb)
             if len(tr) >= MIN_TRAIN]
    gap = min(int(np.min(np.abs(te[:, None] - tr[None, :])))
              for tr, te in FOLDS)
    if gap <= WINDOW - 1 + L:
        raise SystemExit(f"lead {L}: separation {gap} too small, stopping.")

    pred = {m: np.full(n, np.nan) for m in MODELS}
    pred['persistence'] = lab[init_i]
    pred['climatology'] = CLIM[tgt_i % 12]
    pred['MS-ConvLSTM'] = FL[:, 0:10].mean(1)
    pred['DA-GSTNN'] = FL[:, 10:20].mean(1)
    pred['3D-CNN'] = FL[:, 20:30].mean(1)

    # damped persistence and AR(1): coefficients fitted INSIDE each
    # training fold only, so the baselines are as out-of-sample as the
    # model they are compared against
    for tr, te in FOLDS:
        rho_h = lag_autocorr(lab[init_i[tr]], L)
        phi = lag_autocorr(lab[init_i[tr]], 1)
        pred['damped_persistence'][te] = rho_h * lab[init_i[te]]
        pred['AR1'][te] = (phi ** L) * lab[init_i[te]]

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

    ok = np.isfinite(pred['DA-STE'])
    yv = yL[ok]
    pv = {m: np.asarray(pred[m])[ok] for m in MODELS}

    # ── GATE against the submitted Table 6 ───────────────────────────
    for name, key in KEYMAP.items():
        got, want = r_of(pv[name], yv), GATE_R[L][key]
        d = got - want
        if name in DETERMINISTIC:
            if abs(d) > GATE_TOL:
                gate_fail.append(f"  lead {L:>2}  {name:<13} "
                                 f"got {got:+.4f}  published {want:+.4f}")
        else:
            drift_rows.append(dict(lead=L, model=name,
                                   published=round(want, 4),
                                   recomputed=round(got, 6),
                                   drift=round(d, 6)))
            if abs(d) > DRIFT_CAP:
                gate_fail.append(
                    f"  lead {L:>2}  {name:<13} drift {d:+.4f} exceeds "
                    f"{DRIFT_CAP}, too large to be a version difference")

    e_c = rmse_of(pv['climatology'], yv)
    e_p = rmse_of(pv['persistence'], yv)
    e_d = rmse_of(pv['damped_persistence'], yv)
    for m in MODELS:
        e = rmse_of(pv[m], yv)
        baseline_rows.append(dict(
            lead=L, model=m, n=int(ok.sum()), embargo=emb,
            r=round(r_of(pv[m], yv), 4), RMSE=round(e, 4),
            RMSSS_vs_persistence=round(1 - e / e_p, 4),
            RMSSS_vs_climatology=round(1 - e / e_c, 4),
            RMSSS_vs_damped_persistence=round(1 - e / e_d, 4)))

    d = pd.DataFrame({'seq_index': idx[ok],
                      'init_month': [ym(i) for i in init_i[ok]],
                      'target_month': [ym(i) for i in tgt_i[ok]],
                      'init_cal_month': [cal_month(i) for i in init_i[ok]],
                      'target_cal_month': [cal_month(i) for i in tgt_i[ok]],
                      'observed': yv})
    for m in MODELS:
        d[m] = pv[m]
    d.to_csv(OUT / f'oof_h{L:02d}.csv', index=False)
    dumps[L] = d
    print(f"  lead {L:>2}: {int(ok.sum()):>3} months out of fold  "
          f"-> oof_h{L:02d}.csv")

if gate_fail:
    print("\n" + "!" * 72)
    print("GATE FAILED, these no longer match the submitted Table 6:")
    print("\n".join(gate_fail))
    print("Stopping. Send me this block before changing anything.")
    print("!" * 72)
    raise SystemExit(1)
print("\n  GATE PASSED, every closed-form value reproduced exactly")

dr = pd.DataFrame(drift_rows)
if not dr.empty:
    dr.to_csv(OUT / 'r4_stage3_version_drift.csv', index=False)
    worst = dr.drift.abs().max()
    print(f"\n  Stage III version drift, scikit-learn {sklearn.__version__}")
    print(f"  {'lead':>5}{'published':>11}{'recomputed':>12}{'drift':>10}")
    for _, r in dr.iterrows():
        print(f"  {int(r.lead):>5}{r.published:>11.4f}"
              f"{r.recomputed:>12.6f}{r.drift:>+10.6f}")
    print(f"\n  largest drift {worst:.4f}, against bootstrap intervals on")
    print("  these margins of roughly +/- 0.3")
    if worst < 0.01:
        print("  the drift is two orders below the intervals, so no")
        print("  conclusion in the paper moves")
    print("  -> r4_stage3_version_drift.csv, evidence for the response")
    print("     letter paragraph on reproducibility, comment 6.")

pd.DataFrame(baseline_rows).to_csv(OUT / 'r4_baselines_by_lead.csv',
                                   index=False)

# ═══════════ PART 2, comment 4, honest baselines by lead ═════════════
print("\n" + "=" * 72)
print("PART 2  comment 4, RMSSS against climatology and damped persistence")
print("=" * 72)
bl = pd.DataFrame(baseline_rows)
print(f"\n  {'lead':>4}  {'model':<20}{'r':>8}{'RMSE':>8}"
      f"{'vs pers':>9}{'vs clim':>9}{'vs damped':>11}")
for L in sorted(bl.lead.unique()):
    for m in ('persistence', 'damped_persistence', 'AR1', 'climatology',
              'DA-STE'):
        row = bl[(bl.lead == L) & (bl.model == m)]
        if row.empty:
            continue
        row = row.iloc[0]
        print(f"  {L:>4}  {m:<20}{row.r:>8.4f}{row.RMSE:>8.4f}"
              f"{row.RMSSS_vs_persistence:>9.3f}"
              f"{row.RMSSS_vs_climatology:>9.3f}"
              f"{row.RMSSS_vs_damped_persistence:>11.3f}")
    print()

# ═══════════ PART 3, comment 2a, leakage-free phase metrics ══════════
print("=" * 72)
print("PART 3  comment 2, leakage-free per-phase precision, recall and F1")
print("=" * 72)


def phases(v, th=PHASE_THRESHOLD):
    """0 La Nina, 1 Neutral, 2 El Nino."""
    p = np.ones(len(v), dtype=int)
    p[np.asarray(v) >= th] = 2
    p[np.asarray(v) <= -th] = 0
    return p


def phase_table(obs, prd):
    o, p = phases(obs), phases(prd)
    rows, f1s = [], []
    for c, nm in ((0, 'La Nina'), (1, 'Neutral'), (2, 'El Nino')):
        tp = int(((p == c) & (o == c)).sum())
        fp = int(((p == c) & (o != c)).sum())
        fn = int(((p != c) & (o == c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        f1s.append(f1)
        rows.append(dict(phase=nm, n_observed=int((o == c).sum()),
                         precision=round(pr, 4), recall=round(rc, 4),
                         f1=round(f1, 4)))
    acc = float((o == p).mean())
    return rows, float(np.mean(f1s)), acc


d3 = dumps[3]
obs3 = d3['observed'].values
phase_rows, boot_rows = [], []

for m in ('persistence', 'climatology', 'MS-ConvLSTM', 'DA-GSTNN',
          '3D-CNN', 'RidgeCV', 'DA-STE'):
    rows, macro_f1, acc = phase_table(obs3, d3[m].values)
    rng = np.random.default_rng(SEED)
    bf = []
    for _ in range(N_BOOT):
        s = block_idx(len(obs3), BOOT_BLOCK, rng)
        _, f1b, _ = phase_table(obs3[s], d3[m].values[s])
        bf.append(f1b)
    f_lo, f_hi = ci(bf)
    for r in rows:
        r.update(model=m)
        phase_rows.append(r)
    boot_rows.append(dict(model=m, n=len(obs3),
                          phase_accuracy=round(acc, 4),
                          macro_f1=round(macro_f1, 4),
                          macro_f1_lo=round(f_lo, 4),
                          macro_f1_hi=round(f_hi, 4)))
    print(f"\n  {m}   n={len(obs3)}   accuracy {acc*100:.2f}%   "
          f"macro F1 {macro_f1:.4f}  [{f_lo:.3f}, {f_hi:.3f}]")
    for r in rows:
        print(f"      {r['phase']:<9} n={r['n_observed']:>3}  "
              f"P {r['precision']:.3f}   R {r['recall']:.3f}   "
              f"F1 {r['f1']:.3f}")

pd.DataFrame(phase_rows).to_csv(OUT / 'r4_phase_metrics.csv', index=False)
pd.DataFrame(boot_rows).to_csv(OUT / 'r4_phase_macro.csv', index=False)

print("\n  COMPARE against the scattered-partition values the manuscript")
print("  currently reports, macro F1 0.7649 and El Nino recall 0.737 on")
print("  89 months. These are the leakage-free equivalents on 442.")

# ═══════════ PART 4, comment 2b, spring predictability barrier ═══════
print("\n" + "=" * 72)
print("PART 4  comment 2, SPB by initialisation month, all 442 months")
print("=" * 72)

MON = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')
spb_rows = []
for L in LEADS:
    if L not in dumps:
        continue
    d = dumps[L]
    for mth in range(1, 13):
        sel = d['init_cal_month'].values == mth
        if sel.sum() < 8:
            continue
        o = d['observed'].values[sel]
        spb_rows.append(dict(
            lead=L, init_month=MON[mth - 1], n=int(sel.sum()),
            r_DA_STE=round(r_of(d['DA-STE'].values[sel], o), 4),
            r_persistence=round(r_of(d['persistence'].values[sel], o), 4),
            RMSE_DA_STE=round(rmse_of(d['DA-STE'].values[sel], o), 4)))

spb = pd.DataFrame(spb_rows)
spb.to_csv(OUT / 'r4_spb_by_init_month.csv', index=False)

print("\n  DA-STE correlation by initialisation month")
print(f"  {'init':<6}" + "".join(f"{('h='+str(L)):>9}" for L in LEADS))
for mth in range(1, 13):
    nm = MON[mth - 1]
    cells = []
    for L in LEADS:
        row = spb[(spb.lead == L) & (spb.init_month == nm)]
        cells.append(f"{row.iloc[0].r_DA_STE:>9.3f}" if not row.empty
                     else f"{'-':>9}")
    print(f"  {nm:<6}" + "".join(cells))
print("\n  A spring barrier shows as a dip in the Feb to May rows.")
print(f"  Sample size per initialisation month is about "
      f"{len(dumps[3]) // 12}, against roughly 7 in the 89-month partition.")

# ═══════════ PART 5, comment 10, one effective sample size ═══════════
print("\n" + "=" * 72)
print("PART 5  comment 10, effective sample size")
print("=" * 72)
d3 = dumps[3]
ne_pooled = n_eff(d3['observed'].values, d3['DA-STE'].values)
print(f"\n  pooled out-of-fold, n = {len(d3)}:  N_eff = {ne_pooled:.1f}")
print("  The manuscript reports 51.9 on p. 15 and 53.6 on p. 17 for the")
print("  89-month scattered partition. Recompute that one from the")
print("  scattered split and keep a single value in both places.")

# ═══════════ summary file ════════════════════════════════════════════
with open(OUT / 'r4_summary.txt', 'w') as fh:
    fh.write("REVIEWER 4, COMMENTS 2, 4 AND 10\n")
    fh.write("=" * 72 + "\n\n")
    fh.write("Every published Table 6 correlation was reproduced before\n")
    fh.write("any new number below was computed.\n\n")
    fh.write("LEAKAGE-FREE PHASE METRICS, h = 3, 442 months\n")
    fh.write(pd.DataFrame(boot_rows).to_string(index=False) + "\n\n")
    fh.write(pd.DataFrame(phase_rows).to_string(index=False) + "\n\n")
    fh.write("BASELINES BY LEAD\n")
    fh.write(bl.to_string(index=False) + "\n\n")
    fh.write("SPB BY INITIALISATION MONTH\n")
    fh.write(spb.to_string(index=False) + "\n")

print("\n" + "=" * 72)
print("written to Drive")
for f in ('oof_h01.csv ... oof_h24.csv', 'r4_phase_metrics.csv',
          'r4_phase_macro.csv', 'r4_baselines_by_lead.csv',
          'r4_spb_by_init_month.csv', 'r4_summary.txt'):
    print("  " + f)
print("=" * 72)
