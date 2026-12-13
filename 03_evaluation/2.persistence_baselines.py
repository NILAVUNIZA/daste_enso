import pathlib
import os
import numpy as np
from pathlib import Path

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    pass

# ── locate the data folder ───────────────────────────────────────────
#  Set DASTE_DATA to the folder holding the arrays and this is used
#  directly. Otherwise the newest folder under Drive that contains all
#  of NEED is taken. Nothing is hard-coded, so the deposited copy
#  carries no author folder names.
NEED = ('y_godas_spatial_reg.npy', 'meta_splits_FIXED.npz')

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

ROOT = find_root()
print("using", ROOT)
LOCAL = Path('/content/ckpt_local')
LEAD, WINDOW = 3, 12
#  published held-out values for DA-STE, Table 2 of the revised
#  manuscript. Used only if the clean prediction array is unavailable.
DASTE_R_PUBLISHED, DASTE_RMSE_PUBLISHED = 0.8995, 0.3652
SEED, N_BOOT, BLOCK = 42, 2000, 6
RECORD_START_YEAR, RECORD_START_MONTH = 1980, 1      # GODAS 1980-2017


def grab(name):
    for d in (LOCAL, ROOT):
        if (d / name).is_file():
            return d / name
    hits = sorted(ROOT.rglob(name), key=lambda q: q.stat().st_mtime,
                  reverse=True)
    if not hits:
        raise SystemExit(f"NOT FOUND: {name}")
    return hits[0]


def r_of(a, b):
    return float(np.corrcoef(np.asarray(a).ravel(),
                             np.asarray(b).ravel())[0, 1])


# ── load ─────────────────────────────────────────────────────────────
try:
    _raw = godas_nino_label                              # noqa: F821
except NameError:
    raise SystemExit(
        "godas_nino_label is not defined. Run the data-preparation cell "
        "(the one that calls calculate_nino34_index) first, then run "
        "this script in the same session.")

lab = np.asarray(_raw).ravel()
print(f"godas_nino_label taken from the notebook, {len(lab)} months")

#  take the real calendar from the time coordinate when there is one,
#  so the month listing cannot be off by a year
MONTHS = None
try:
    import pandas as _pd
    _c = _pd.to_datetime(np.asarray(_raw.time.values))
    #  the span must match the number of samples to within a year,
    #  otherwise the coordinate was read on the wrong units and every
    #  month label would be wrong
    _span = (_c[-1].year - _c[0].year) * 12 + (_c[-1].month - _c[0].month) + 1
    if abs(_span - len(lab)) <= 12:
        MONTHS = _c
        print(f"  calendar read from the time coordinate, "
              f"{_c[0].year}-{_c[0].month:02d} to "
              f"{_c[-1].year}-{_c[-1].month:02d}")
    else:
        print(f"  time coordinate REJECTED: it spans {_span} months for "
              f"{len(lab)} values")
        print(f"     ({_c[0].year}-{_c[0].month:02d} to "
              f"{_c[-1].year}-{_c[-1].month:02d}, so the units are wrong)")
except Exception as _e:
    print(f"  no usable time coordinate ({type(_e).__name__})")

if MONTHS is None:
    _yrs = len(lab) / 12.0
    print(f"  falling back to a monthly calendar starting "
          f"{RECORD_START_YEAR}-{RECORD_START_MONTH:02d}")
    print(f"     {len(lab)} months = {_yrs:.1f} years, so the record runs to "
          f"{RECORD_START_YEAR + int(_yrs) - 1}-12")
    if abs(_yrs - round(_yrs)) > 1e-9:
        print("     WARNING: not a whole number of years, check the start")

y = np.asarray(np.load(grab('y_godas_spatial_reg.npy'))).ravel()
sp = np.load(grab('meta_splits_FIXED.npz'))
tr_idx = np.asarray(sp['train_idx']).ravel()
te_idx = np.asarray(sp['test_idx']).ravel()
try:
    p_daste = np.asarray(np.load(grab('test_predictions_clean.npy'))).ravel()
    HAVE_DASTE = True
except SystemExit:
    HAVE_DASTE = False
    p_daste = None
    print("\n  test_predictions_clean.npy NOT FOUND under")
    print(f"    {ROOT}")
    print("  persistence and the month listing will still be reported.")
    print("  .npy files that ARE present, so we can find the right name:")
    seen = sorted({q.name for q in ROOT.rglob('*.npy')})
    for q in seen[:40]:
        print(f"    {q}")
    if len(seen) > 40:
        print(f"    ... and {len(seen) - 40} more")
    if not seen:
        print("    none at all. Is ROOT the right folder?")
        for q in sorted(Path('/content/drive/MyDrive').glob('*')):
            if q.is_dir():
                print(f"      candidate folder: {q}")
    print("\n  Falling back to the published Table 2 values for DA-STE, "
          f"r = {DASTE_R_PUBLISHED}, RMSE = {DASTE_RMSE_PUBLISHED}.")
    print("  Point comparisons against persistence are therefore exact.")
    print("  Only the bootstrap interval on the margin needs the array.")


print(f"targets {len(y)}, train {len(tr_idx)}, test {len(te_idx)}\n")

# ── GATE 1, solve for the target offset instead of assuming it ───────
#  target of sequence i sits at lab[i + OFF]. For a 12-month window and
#  a 3-month lead the expected OFF is 14, but we verify rather than
#  assume, because a wrong lag would silently change the baseline.
best, err = None, None
for off in range(0, 30):
    if off + len(y) > len(lab):
        break
    d = np.max(np.abs(lab[off:off + len(y)] - y))
    if err is None or d < err:
        best, err = off, d
print(f"GATE 1, target offset")
print(f"  best offset {best}, max abs difference {err:.2e}")
if err > 1e-6:
    raise SystemExit(
        "  no offset reproduces the stored targets from the label "
        "series. The two are on different scales or different bases. "
        "Send me this output.")
OFF = best
print(f"  sequence i has its target at label index i+{OFF}  OK\n")

#  the last observed month of the input window is OFF - LEAD before it
LAST_OBS = OFF - LEAD
print(f"GATE 2, persistence source")
print(f"  last observed month of window i is label index i+{LAST_OBS}")
print(f"  that is {OFF - LAST_OBS} months before the target  "
      f"{'OK' if OFF - LAST_OBS == LEAD else '<-- NOT THE STATED LEAD'}\n")
if OFF - LAST_OBS != LEAD:
    raise SystemExit("  the implied lead is not 3 months. Stopping.")

# ── the months in each partition, concern 2 asks for this ────────────
def ym(label_index):
    i = int(label_index)
    if MONTHS is not None and 0 <= i < len(MONTHS):
        return MONTHS[i].year, MONTHS[i].month
    m = RECORD_START_MONTH - 1 + i
    return RECORD_START_YEAR + m // 12, m % 12 + 1


def describe(idx, name):
    tgt = np.sort(idx + OFF)
    a, b = ym(tgt[0]), ym(tgt[-1])
    gaps = np.diff(tgt)
    runs = 1 + int((gaps > 1).sum())
    print(f"  {name:6} n={len(tgt):3}  "
          f"{a[0]}-{a[1]:02d} to {b[0]}-{b[1]:02d}  "
          f"contiguous runs: {runs}")
    return tgt


print("PARTITION MONTHS, by target month")
tr_t = describe(tr_idx, 'train')
te_t = describe(te_idx, 'test')
adjacent = sum(1 for t in te_t if (t - 1 in set(tr_t)) or (t + 1 in set(tr_t)))
print(f"  test months with a training month immediately beside them: "
      f"{adjacent} of {len(te_t)}")
print(f"  ({100.0 * adjacent / len(te_t):.0f}% of the test set)\n")

np.savetxt(ROOT / 'partition_months_train.csv',
           np.array([ym(t) for t in tr_t]), fmt='%d', delimiter=',',
           header='year,month', comments='')
np.savetxt(ROOT / 'partition_months_test.csv',
           np.array([ym(t) for t in te_t]), fmt='%d', delimiter=',',
           header='year,month', comments='')
print(f"  written partition_months_train.csv and "
      f"partition_months_test.csv\n")

# ── persistence on the held-out months ───────────────────────────────
y_te = y[te_idx]
p_pers = lab[te_idx + LAST_OBS]

rmse = lambda a: float(np.sqrt(np.mean((a - y_te) ** 2)))
r_pers, e_pers = r_of(p_pers, y_te), rmse(p_pers)
if HAVE_DASTE:
    r_daste, e_daste = r_of(p_daste, y_te), rmse(p_daste)
    SRC = 'recomputed'
else:
    r_daste, e_daste = DASTE_R_PUBLISHED, DASTE_RMSE_PUBLISHED
    SRC = 'published'

print("=" * 66)
print("PERSISTENCE BASELINE, 89 held-out months, h = 3")
print("=" * 66)
print(f"{'':16}{'r':>10}{'RMSE':>10}")
print('-' * 36)
print(f"{'persistence':16}{r_pers:10.4f}{e_pers:10.4f}")
print(f"{'DA-STE':16}{r_daste:10.4f}{e_daste:10.4f}   ({SRC})")
print(f"\n  RMSSS against persistence : {1.0 - e_daste / e_pers:+.4f}")
print(f"  correlation margin        : {r_daste - r_pers:+.4f}")
if r_daste - r_pers < 0.05:
    print("  NOTE: the margin over persistence is small.")

# ── the same comparison for every component, for the table ───────────
try:
    try:
        F = np.load(grab('F_test_clean.npy'))
        FSRC = 'F_test_clean.npy'
    except SystemExit:
        F = np.load(grab('F_test.npy'))
        FSRC = 'F_test.npy  <-- PRE-REBUILD, DA-GSTNN column is the 0.5846 one'
    print(f"\n  component source: {FSRC}")
    if F.shape[0] != len(y_te):
        F = F.T
    print(f"\n{'model':14}{'r':>9}{'RMSE':>9}{'RMSSS vs pers':>15}")
    print('-' * 47)
    print(f"{'persistence':14}{r_pers:9.4f}{e_pers:9.4f}{0.0:15.4f}")
    for nm, sl in (('MS-ConvLSTM', slice(0, 10)),
                   ('DA-GSTNN', slice(10, 20)),
                   ('3D-CNN', slice(20, 30))):
        v = F[:, sl].mean(1)
        print(f"{nm:14}{r_of(v, y_te):9.4f}{rmse(v):9.4f}"
              f"{1.0 - rmse(v) / e_pers:15.4f}")
    print(f"{'DA-STE':14}{r_daste:9.4f}{e_daste:9.4f}"
          f"{1.0 - e_daste / e_pers:15.4f}   ({SRC})")
except SystemExit:
    print("\n  F_test_clean.npy not found, component rows skipped")

# ── is the margin over persistence resolved at this sample size? ─────
if not HAVE_DASTE:
    print("\n  margin interval skipped, DA-STE predictions not found")
    print("\nSend me this entire output.")
    raise SystemExit(0)

rng = np.random.default_rng(SEED)
n = len(y_te)
nb = int(np.ceil(n / BLOCK))
diff = []
for _ in range(N_BOOT):
    starts = rng.integers(0, max(1, n - BLOCK), nb)
    i = np.concatenate([np.arange(s, min(s + BLOCK, n))
                        for s in starts])[:n]
    if len(np.unique(y_te[i])) < 2:
        continue
    diff.append(r_of(p_daste[i], y_te[i]) - r_of(p_pers[i], y_te[i]))
lo, hi = np.percentile(diff, [2.5, 97.5])
print(f"\n  95% interval on (DA-STE r minus persistence r): "
      f"[{lo:+.3f}, {hi:+.3f}]")
print(f"  excludes zero: {'yes' if lo > 0 else 'NO'}")
if lo <= 0:
    print("  the margin over persistence is not resolved at n = 89.")

