
try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    pass

import pathlib
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score

# ── locate the data folder ───────────────────────────────────────────
#  DASTE_DATA wins if set. Otherwise the newest folder under Drive
#  holding all of NEED is used. No author folder name is hard-coded.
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
        "Set DASTE_DATA to the folder that holds them.")

ROOT = find_root()
print("using", ROOT)
LOCAL = Path('/content/ckpt_local')
OUT = ROOT
THRESH, SEED, N_BOOT = 0.5, 42, 2000

BLUE = {'MS-ConvLSTM': '#C6DBEF', 'DA-GSTNN': '#6BAED6',
        '3D-CNN': '#2171B5', 'DA-STE': '#08306B'}
RED = '#D62728'
ORDER = ['MS-ConvLSTM', 'DA-GSTNN', '3D-CNN', 'DA-STE']

# Table 2 of the revised manuscript. Every panel is checked against this.
T2 = {
    'MS-ConvLSTM': dict(r=0.6234, accs=0.6242, rmsss=0.1754, rmse=0.6609,
                        phase=59.55, f1=0.4263),
    'DA-GSTNN':    dict(r=0.6679, accs=0.6692, rmsss=0.2276, rmse=0.6191,
                        phase=58.43, f1=0.5023),
    '3D-CNN':      dict(r=0.8130, accs=0.8135, rmsss=0.3343, rmse=0.5335,
                        phase=68.54, f1=0.5810),
    'DA-STE':      dict(r=0.8995, accs=0.8998, rmsss=0.5443, rmse=0.3652,
                        phase=78.65, f1=0.7649),
}
CLIM_RMS = 0.360665 / (1.0 - 0.550006)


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


def phases(v):
    o = np.ones_like(np.asarray(v), dtype=int)
    o[np.asarray(v) >= THRESH] = 2
    o[np.asarray(v) <= -THRESH] = 0
    return o


# ── load ─────────────────────────────────────────────────────────────
sp = np.load(grab('meta_splits_FIXED.npz'))
test_idx = np.asarray(sp['test_idx']).ravel()
y = np.asarray(np.load(grab('y_godas_spatial_reg.npy'))).ravel()[test_idx]
p = np.asarray(np.load(grab('test_predictions_clean.npy'))).ravel()
F = np.load(grab('F_test_clean.npy'))
if F.shape[0] != len(y):
    F = F.T
clim = np.asarray(np.load(grab('aligned_climatology.npy'))).ravel()
print(f"loaded {len(y)} held-out months\n")

PRED = {'MS-ConvLSTM': F[:, 0:10].mean(1),
        'DA-GSTNN': F[:, 10:20].mean(1),
        '3D-CNN': F[:, 20:30].mean(1),
        'DA-STE': p}


def metrics(v):
    rmse = float(np.sqrt(np.mean((v - y) ** 2)))
    return dict(r=r_of(v, y), accs=r_of(v - clim, y - clim),
                rmsss=1.0 - rmse / CLIM_RMS, rmse=rmse,
                mae=float(np.mean(np.abs(v - y))),
                phase=float(np.mean(phases(v) == phases(y))) * 100.0,
                f1=float(f1_score(phases(y), phases(v), average='macro',
                                  zero_division=0)))


# ── gate everything against Table 2 ──────────────────────────────────
print(f"{'model':13}{'quantity':10}{'computed':>11}{'Table 2':>10}")
print('-' * 46)
M, ok = {}, True
for nm in ORDER:
    M[nm] = metrics(PRED[nm])
    for k in ('r', 'accs', 'rmsss', 'rmse', 'phase', 'f1'):
        tol = 5e-3 if k == 'phase' else 5e-4
        good = abs(M[nm][k] - T2[nm][k]) < tol
        ok &= good
        if not good:
            print(f"{nm:13}{k:10}{M[nm][k]:11.4f}{T2[nm][k]:10.4f}  <-- MISMATCH")
if not ok:
    raise SystemExit("\nSTOPPED, nothing drawn. Send me this output.")
print("All 24 values match Table 2. Drawing.\n")

plt.rcParams.update({'font.family': 'DejaVu Sans'})

# ═══════════════════ FIGURE 6, six-metric comparison ═════════════════
PANELS = [('r', 'Pearson $r$', (0, 1.05)), ('accs', 'ACCS', (0, 1.05)),
          ('rmsss', 'RMSSS', (0, 0.70)), ('rmse', 'RMSE ($^{\\circ}$C)', (0, 0.80)),
          ('phase', 'Phase accuracy (%)', (0, 100)), ('f1', 'Macro F1', (0, 1.05))]
fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
for ax, (key, lab, ylim), tag in zip(axes.ravel(), PANELS, 'abcdef'):
    vals = [M[n][key] for n in ORDER]
    bars = ax.bar(range(4), vals, 0.66,
                  color=[BLUE[n] for n in ORDER],
                  edgecolor='black', linewidth=1.0, zorder=3)
    for b, v in zip(bars, vals):
        txt = f'{v:.2f}' if key == 'phase' else f'{v:.4f}'
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + ylim[1] * 0.018,
                txt, ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_xticks(range(4))
    ax.set_xticklabels(ORDER, fontsize=9.5, rotation=18, ha='right')
    ax.set_ylabel(lab, fontsize=12, fontweight='bold')
    ax.set_ylim(*ylim)
    ax.set_title(f'({tag}) {lab}', fontsize=13, pad=10)
    ax.grid(axis='y', alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
fig.suptitle('Six-metric skill comparison, 89 held-out GODAS months '
             '($h=3$)', fontsize=16, fontweight='bold', y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / 'Figure6.png', dpi=300, bbox_inches='tight',
            facecolor='white')
plt.close(fig)
print("Figure6 drawn")

# ═══════════════════ FIGURE 8, DA-STE diagnostic suite ═══════════════
ds = M['DA-STE']
SEVEN = [('Correlation (r)', ds['r']), ('ACCS', ds['accs']),
         ('RMSSS', ds['rmsss']), ('RMSE', ds['rmse']), ('MAE', ds['mae']),
         ('Phase Accuracy', ds['phase']), ('Macro F1-Score', ds['f1'])]
ty, tp = phases(y), phases(p)
P_ = precision_score(ty, tp, average=None, labels=[0, 1, 2], zero_division=0)
R_ = recall_score(ty, tp, average=None, labels=[0, 1, 2], zero_division=0)

fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 11))
heights = [v / 100 if k == 'Phase Accuracy' else v for k, v in SEVEN]
grad = plt.cm.Blues(np.linspace(0.35, 0.95, 7))
bars = a1.bar(range(7), heights, 0.72, color=grad, edgecolor='black',
              linewidth=1.1)
for b, (k, v) in zip(bars, SEVEN):
    lab = f'{v:.2f}%' if k == 'Phase Accuracy' else f'{v:.4f}'
    a1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, lab,
            ha='center', va='bottom', fontsize=11, fontweight='bold')
a1.set_xticks(range(7))
a1.set_xticklabels([k for k, _ in SEVEN], fontsize=10.5)
a1.set_ylabel('Score / Value', fontsize=13, fontweight='bold')
a1.set_ylim(0, 1.12)
a1.set_title('(a) DA-STE Meta-Ensemble: Integrated Skill Diagnostic Suite',
             fontsize=14.5, fontweight='bold', pad=14)
a1.grid(alpha=0.35, linewidth=0.7)
a1.set_axisbelow(True)

x = np.arange(3)
b1 = a2.bar(x - 0.18, P_, 0.36, label='Precision', color='#2171B5',
            edgecolor='black', linewidth=1.1)
b2 = a2.bar(x + 0.18, R_, 0.36, label='Recall', color='#C6DBEF',
            edgecolor='black', linewidth=1.1)
for bs in (b1, b2):
    for b in bs:
        a2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                f'{b.get_height():.4f}', ha='center', va='bottom',
                fontsize=11, fontweight='bold')
a2.set_xticks(x)
a2.set_xticklabels(['La Niña', 'Neutral', 'El Niño'], fontsize=13,
                   fontweight='bold')
a2.set_ylabel('Score [0, 1]', fontsize=13, fontweight='bold')
a2.set_ylim(0, 1.12)
a2.set_title('(b) Categorical Skill: Phase-Specific Precision vs. Recall',
             fontsize=14.5, fontweight='bold', pad=14)
a2.legend(fontsize=12, loc='upper right', framealpha=0.95)
a2.grid(alpha=0.35, linewidth=0.7)
a2.set_axisbelow(True)
fig.tight_layout(pad=2.0)
fig.savefig(OUT / 'Figure8.png', dpi=300, bbox_inches='tight',
            facecolor='white')
plt.close(fig)
print("Figure8 drawn")

# ═══════════════════ FIGURE 10, DA-STE lead time ═════════════════════
import joblib
lt = joblib.load(grab('leadtime_all_models_heldout.joblib'))
if not isinstance(lt, pd.DataFrame):
    lt = pd.DataFrame(lt)
rc = [c for c in lt.columns if 'DASTE' in c and c.endswith('_r')][0]
ec = [c for c in lt.columns if 'DASTE' in c and 'RMSE' in c][0]
lc = [c for c in lt.columns if c.lower() in ('lead', 'h', 'lead_h')][0]
leads = lt[lc].values
r_v, e_v = lt[rc].values, lt[ec].values
i3 = int(np.where(leads == 3)[0][0])
print(f"  Group B h=3 check: r {r_v[i3]:.4f} (expect 0.8972), "
      f"RMSE {e_v[i3]:.4f} (expect 0.3693)")
if abs(r_v[i3] - 0.8972) > 5e-4:
    raise SystemExit("  Group B table does not match. Stopping.")

fig, ax1 = plt.subplots(figsize=(11, 5.4))
ax1b = ax1.twinx()
ax1.plot(leads, e_v, 'o-', color=RED, lw=2.2, ms=7, label='RMSE')
ax1b.plot(leads, r_v, 's-', color='#2171B5', lw=2.2, ms=7, label='$r$')
ax1b.axhline(0.5, ls=':', color='black', lw=1.6)
ax1b.axhline(0.0, ls='-', color='black', lw=1.2)
ax1.set_xlabel('Lead $h$ (months)', fontsize=13, fontweight='bold')
ax1.set_ylabel('RMSE ($^{\\circ}$C)', fontsize=13, fontweight='bold',
               color=RED)
ax1b.set_ylabel('Pearson $r$', fontsize=13, fontweight='bold',
                color='#2171B5')
ax1.tick_params(axis='y', colors=RED)
ax1b.tick_params(axis='y', colors='#2171B5')
ax1.set_xticks(leads)
ax1.grid(alpha=0.3)
ax1.set_axisbelow(True)
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1b.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, fontsize=11, loc='center right')
ax1.set_title('DA-STE lead-time skill, 89 held-out GODAS months',
              fontsize=14, fontweight='bold', pad=12)
fig.tight_layout()
fig.savefig(OUT / 'Figure10.png', dpi=300, bbox_inches='tight',
            facecolor='white')
plt.close(fig)
print("Figure10 drawn")

# ═══════════════════ FIGURE 11, seasonal skill ═══════════════════════
SEASONS = ['DJF', 'MAM', 'JJA', 'SON']
N_SEASON = {'DJF': 22, 'MAM': 28, 'JJA': 24, 'SON': 15}


def season_of(m):
    return SEASONS[((m % 12) // 3)]


hits = []
for off in range(12):
    months = [((int(i) + off) % 12) + 1 for i in test_idx]
    lab = np.array([season_of(m) for m in months])
    if {s: int((lab == s).sum()) for s in SEASONS} == N_SEASON:
        hits.append((off, lab))
if len(hits) != 1:
    raise SystemExit(f"{len(hits)} month alignments fit the bin sizes "
                     "22/28/24/15. Send me this.")
off, lab = hits[0]
BIN = {s: np.where(lab == s)[0] for s in SEASONS}
print(f"  season alignment recovered, offset {off}")

RS = {nm: [r_of(PRED[nm][BIN[s]], y[BIN[s]]) for s in SEASONS]
      for nm in ORDER}
rng = np.random.default_rng(SEED)
CI = {}
for s in SEASONS:
    idx = BIN[s]
    d = [r_of(p[idx][k], y[idx][k])
         for k in (rng.integers(0, len(idx), len(idx)) for _ in range(N_BOOT))]
    CI[s] = (float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5)))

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
fig.suptitle('Seasonal forecast skill on 89 held-out GODAS months '
             '(1997$-$2017, $h=3$)', fontsize=15.5, fontweight='bold', y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUT / 'Figure11.png', dpi=300, bbox_inches='tight',
            facecolor='white')
plt.close(fig)
print("Figure11 drawn\n")

# ── JPEG at 300 dpi, no alpha ────────────────────────────────────────
from PIL import Image
for n in (6, 8, 10, 11):
    src = OUT / f'Figure{n}.png'
    im = Image.open(src).convert('RGB')
    im.save(OUT / f'Figure{n}.jpg', 'JPEG', dpi=(300, 300), quality=95,
            subsampling=0, optimize=True)
    w, h = im.size
    print(f"  Figure{n}.jpg  {w}x{h} px, {w/300*25.4:.0f} mm at 300 dpi")

print("\n" + "=" * 62)
print("VALUES I NEED, to put into the manuscript")
print("=" * 62)
print("Figure 11 seasonal, DA-STE:")
for s in SEASONS:
    print(f"   {s}  n={N_SEASON[s]:3}  r={dict(zip(SEASONS, vals))[s]:.4f}  "
          f"CI [{CI[s][0]:.3f}, {CI[s][1]:.3f}]")
print("\n(the manuscript currently says 0.942 / 0.946 / 0.797 / 0.768)")
