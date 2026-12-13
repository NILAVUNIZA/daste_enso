try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    pass

import pathlib
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor, BaggingRegressor

# ── locate the data folder ───────────────────────────────────────────
#  DASTE_DATA wins if set. Otherwise the newest folder under Drive
#  holding all of NEED is used. No author folder name is hard-coded.
NEED = ('F_full_clean.npy', 'y_full.npy', 'meta_splits_FIXED.npz')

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
        "Set DASTE_DATA to the folder that holds them.")

ROOT = find_root()
print("using", ROOT)
OUT = ROOT
SEED, N_BOOT, OFFSET = 42, 2000, 14          # label index of sequence 0's target

BLUE = {'MS-ConvLSTM': '#C6DBEF', 'DA-GSTNN': '#6BAED6',
        '3D-CNN': '#2171B5', 'DA-STE': '#08306B'}
RED = '#D62728'
ORDER = ['MS-ConvLSTM', 'DA-GSTNN', '3D-CNN', 'DA-STE']
SEASONS = ['DJF', 'MAM', 'JJA', 'SON']
N_SEASON = {'DJF': 22, 'MAM': 28, 'JJA': 24, 'SON': 15}

# what the revised caption states, gated below
CAPTION_R = {'DJF': 0.9482, 'MAM': 0.9419, 'JJA': 0.8142, 'SON': 0.6720}


def grab(name):
    p = ROOT / name
    if p.is_file():
        return p
    hits = sorted(ROOT.rglob(name), key=lambda q: q.stat().st_mtime,
                  reverse=True)
    if not hits:
        raise SystemExit(f"NOT FOUND on Drive: {name}")
    return hits[0]


def r_of(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


# ── load and rebuild ─────────────────────────────────────────────────
F_full = np.load(grab('F_full_clean.npy'))
y_full = np.load(grab('y_full.npy')).ravel()
sp = np.load(grab('meta_splits_FIXED.npz'))
train_idx = np.asarray(sp['train_idx']).ravel()
test_idx = np.asarray(sp['test_idx']).ravel()
print(f"F_full {F_full.shape}   y {y_full.shape}   "
      f"split {len(train_idx)}/{len(test_idx)}")
if len(np.intersect1d(train_idx, test_idx)):
    raise SystemExit("train and test overlap")

F, y = F_full[test_idx], y_full[test_idx]
PRED = {'MS-ConvLSTM': F[:, 0:10].mean(1),
        'DA-GSTNN':    F[:, 10:20].mean(1),
        '3D-CNN':      F[:, 20:30].mean(1)}

print("refitting Stage III on the 353 training months ...")
base = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                 max_depth=4, subsample=0.8,
                                 random_state=SEED)
meta = BaggingRegressor(estimator=base, n_estimators=10, max_samples=1.0,
                        random_state=SEED, n_jobs=-1)
meta.fit(F_full[train_idx], y_full[train_idx])
PRED['DA-STE'] = meta.predict(F)

# ── GATE 1, the four model correlations must match Table 2 ───────────
WANT = {'MS-ConvLSTM': 0.6234, 'DA-GSTNN': 0.6679,
        '3D-CNN': 0.8130, 'DA-STE': 0.8995}
print(f"\nGATE 1, against Table 2\n{'model':14}{'computed':>10}{'Table 2':>10}")
ok = True
for nm in ORDER:
    got = r_of(PRED[nm], y)
    good = abs(got - WANT[nm]) < 1e-3
    ok &= good
    print(f"  {nm:12}{got:10.4f}{WANT[nm]:10.4f}  "
          f"{'OK' if good else '<-- MISMATCH'}")
if not ok:
    raise SystemExit("\nSTOPPED, nothing drawn. Send me this output.")

# ── GATE 2, the season alignment is derived, then checked ────────────
months = ((test_idx + OFFSET) % 12) + 1
lab = np.array([SEASONS[(m % 12) // 3] for m in months])
got_bins = {s: int((lab == s).sum()) for s in SEASONS}
print(f"\nGATE 2, seasonal bin sizes\n  derived {got_bins}\n"
      f"  caption {N_SEASON}")
if got_bins != N_SEASON:
    raise SystemExit("  bin sizes disagree with the caption. Stopping.")
BIN = {s: np.where(lab == s)[0] for s in SEASONS}
tgt = test_idx + OFFSET
print(f"  target span {1980 + tgt.min()//12}-{tgt.min()%12+1:02d} to "
      f"{1980 + tgt.max()//12}-{tgt.max()%12+1:02d}   (caption says "
      f"1981-03 to 2017-12)")

# ── per-season correlations and the DA-STE intervals ─────────────────
RS = {nm: [r_of(PRED[nm][BIN[s]], y[BIN[s]]) for s in SEASONS]
      for nm in ORDER}
rng = np.random.default_rng(SEED)
p = PRED['DA-STE']
CI = {}
for s in SEASONS:
    idx = BIN[s]
    d = [r_of(p[idx][k], y[idx][k])
         for k in (rng.integers(0, len(idx), len(idx))
                   for _ in range(N_BOOT))]
    CI[s] = (float(np.nanpercentile(d, 2.5)),
             float(np.nanpercentile(d, 97.5)))

print(f"\nGATE 3, DA-STE per season against the caption")
ok = True
for i, s in enumerate(SEASONS):
    got = RS['DA-STE'][i]
    good = abs(got - CAPTION_R[s]) < 1e-3
    ok &= good
    print(f"  {s}  n={N_SEASON[s]:3}  r={got:.4f}  caption {CAPTION_R[s]:.4f}  "
          f"CI [{CI[s][0]:.3f}, {CI[s][1]:.3f}]  "
          f"{'OK' if good else '<-- MISMATCH'}")
if not ok:
    raise SystemExit("\n  the caption and the figure would disagree. "
                     "Send me this output before changing either.")

# ── draw ─────────────────────────────────────────────────────────────
plt.rcParams.update({'font.family': 'DejaVu Sans'})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
LABS = ['DJF\n(winter)', 'MAM\n(spring)', 'JJA\n(summer)', 'SON\n(autumn)']
xs = np.arange(4)

for k, nm in enumerate(ORDER):
    a1.bar(xs + (k - 1.5) * 0.20, RS[nm], 0.20, label=nm, color=BLUE[nm],
           edgecolor='black', linewidth=0.9, zorder=3)
a1.axhline(0.5, color=RED, ls='--', lw=1.4, label='$r=0.5$', zorder=4)
a1.axhline(0.0, color='black', lw=1.0, zorder=4)
a1.set_xticks(xs); a1.set_xticklabels(LABS, fontsize=12)
a1.set_ylabel('Pearson $r$', fontsize=14, fontweight='bold')
a1.set_ylim(0, 1.30); a1.set_yticks(np.arange(0, 1.01, 0.2))
a1.set_title('(a) Seasonal skill, all models ($h=3$)', fontsize=14, pad=12)
a1.grid(axis='y', alpha=0.3); a1.set_axisbelow(True)
h, l = a1.get_legend_handles_labels()
o = [l.index('$r=0.5$')] + [i for i, t in enumerate(l) if t != '$r=0.5$']
a1.legend([h[i] for i in o], [l[i] for i in o], fontsize=10, ncol=5,
          loc='upper center', columnspacing=1.0, handlelength=1.6)

vals = np.array(RS['DA-STE'])
lo = vals - np.array([CI[s][0] for s in SEASONS])
hi = np.array([CI[s][1] for s in SEASONS]) - vals
a2.bar(xs, vals, 0.58, color=BLUE['DA-STE'], edgecolor='black',
       linewidth=0.9, zorder=3, yerr=[lo, hi], capsize=6,
       error_kw=dict(ecolor='black', elinewidth=1.4, capthick=1.4, zorder=5))
for xi, s in zip(xs, SEASONS):
    a2.text(xi, CI[s][1] + 0.022, f'{dict(zip(SEASONS, vals))[s]:.3f}',
            ha='center', va='bottom', fontsize=12, zorder=6)
    a2.text(xi, 0.035, f'n={N_SEASON[s]}', ha='center', va='bottom',
            fontsize=11, color='white', fontweight='bold', zorder=6)
a2.axhline(0.5, color=RED, ls='--', lw=1.4, zorder=4)
a2.set_xticks(xs); a2.set_xticklabels(LABS, fontsize=12)
a2.set_ylabel('Pearson $r$', fontsize=14, fontweight='bold')
a2.set_ylim(0, 1.30); a2.set_yticks(np.arange(0, 1.01, 0.2))
a2.set_title('(b) DA-STE with 95% bootstrap CI', fontsize=14, pad=12)
a2.grid(axis='y', alpha=0.3); a2.set_axisbelow(True)

# ── THE CORRECTION: 1997 was wrong, the targets start in 1981 ────────
fig.suptitle('Seasonal forecast skill on 89 held-out GODAS months '
             '(1981$-$2017, $h=3$)', fontsize=15.5, fontweight='bold',
             y=0.99)

fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUT / 'Figure12.png', dpi=300, bbox_inches='tight',
            facecolor='white')
plt.close(fig)

from PIL import Image
im = Image.open(OUT / 'Figure12.png').convert('RGB')
im.save(OUT / 'Figure12.jpg', 'JPEG', dpi=(300, 300), quality=95,
        subsampling=0, optimize=True)
w, hgt = im.size
print(f"\nwritten {OUT/'Figure12.jpg'}   {w}x{hgt} px, "
      f"{w/300*25.4:.0f} mm at 300 dpi")
