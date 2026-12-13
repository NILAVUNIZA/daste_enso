import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path
from PIL import Image

DRIVE = Path('/content/drive/MyDrive')
LEADS = [1, 3, 6, 9, 12, 18, 24]

# Okabe-Ito, safe under all common colour vision deficiencies
C_DASTE = '#D55E00'   # vermillion
C_PERS = '#999999'    # grey
C_DAMP = '#0072B2'    # blue
C_COMP = '#009E73'    # bluish green
C_CLIM = '#000000'    # black, thin dashed
RED = '#CC2222'


def find_one(name, hints=()):
    for d in hints:
        p = Path(d) / name
        if p.is_file():
            return p
    hits = sorted((h for h in DRIVE.rglob(name) if h.is_file()),
                  key=lambda q: q.stat().st_mtime, reverse=True)
    if not hits:
        raise SystemExit(f"NOT FOUND under {DRIVE}: {name}\n"
                         f"Run leakfree_extras.py and r4_margin_intervals.py "
                         f"first.")
    return hits[0]


OUT = find_one('r4_baselines_by_lead.csv',
               hints=(DRIVE / 'Work 1' / 'corrected_run',
                      DRIVE / 'corrected_run')).parent
print(f"working directory: {OUT}")

bl = pd.read_csv(OUT / 'r4_baselines_by_lead.csv')
mi = pd.read_csv(OUT / 'r4_margin_intervals.csv')
spb = pd.read_csv(OUT / 'r4_spb_by_init_month.csv')
plt.rcParams.update({'font.family': 'DejaVu Sans'})


def series(model):
    return [float(bl[(bl.lead == L) & (bl.model == model)].r.iloc[0])
            for L in LEADS]


def best_component():
    out = []
    for L in LEADS:
        sub = bl[(bl.lead == L) &
                 (bl.model.isin(['MS-ConvLSTM', 'DA-GSTNN', '3D-CNN']))]
        out.append(float(sub.r.max()))
    return out


# ═══════════ FIGURE A ════════════════════════════════════════════════
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
x = np.arange(len(LEADS))

tracks = [('Persistence', series('persistence'), C_PERS, '-', 2.0, 'o'),
          ('Damped persistence', series('damped_persistence'), C_DAMP,
           '-', 2.0, 's'),
          ('Climatology', series('climatology'), C_CLIM, ':', 1.4, None),
          ('Best component', best_component(), C_COMP, '-', 2.0, '^'),
          ('DA-STE', series('DA-STE'), C_DASTE, '-', 3.2, 'o')]

for nm, ys, c, ls, lw, mk in tracks:
    a1.plot(x, ys, ls, color=c, lw=lw, marker=mk, markersize=7,
            markeredgecolor='white', markeredgewidth=1.0,
            label=nm, zorder=4 if nm == 'DA-STE' else 3)

a1.axhline(0.0, color='black', lw=1.0, zorder=2)
i12 = LEADS.index(12)
a1.axvspan(i12 - 0.32, i12 + 0.32, color=C_DASTE, alpha=0.10, zorder=1)
a1.annotate('$h=12$', xy=(i12, 0.62), ha='center', fontsize=12,
            color=C_DASTE, fontweight='bold')
a1.set_xticks(x)
a1.set_xticklabels([str(L) for L in LEADS], fontsize=12)
a1.set_xlabel('Lead $h$ (months)', fontsize=14, fontweight='bold')
a1.set_ylabel('Pearson $r$', fontsize=14, fontweight='bold')
a1.set_title('(a) Skill against lead, leakage-free', fontsize=14, pad=12)
a1.grid(axis='y', color='0.88', lw=0.8, zorder=0)
a1.set_axisbelow(True)
a1.legend(fontsize=10, ncol=2, frameon=False, loc='upper right')
for s in ('top', 'right'):
    a1.spines[s].set_visible(False)

# panel b, paired margin against damped persistence
sub = mi[mi.reference == 'damped persistence'].set_index('lead')
m = [float(sub.loc[L, 'r_margin']) for L in LEADS]
lo = [float(sub.loc[L, 'r_margin_lo']) for L in LEADS]
hi = [float(sub.loc[L, 'r_margin_hi']) for L in LEADS]
sig = [l > 0 or h < 0 for l, h in zip(lo, hi)]

a2.fill_between(x, lo, hi, color=C_DASTE, alpha=0.18, zorder=2,
                label='95% CI')
a2.plot(x, m, '-', color=C_DASTE, lw=3.0, zorder=4)
a2.scatter([x[i] for i in range(len(x)) if sig[i]],
           [m[i] for i in range(len(x)) if sig[i]],
           s=110, color=C_DASTE, edgecolor='white', linewidth=1.5,
           zorder=5, label='interval excludes zero')
a2.scatter([x[i] for i in range(len(x)) if not sig[i]],
           [m[i] for i in range(len(x)) if not sig[i]],
           s=90, facecolor='white', edgecolor=C_DASTE, linewidth=2.0,
           zorder=5, label='not separable')
a2.axhline(0.0, color='black', lw=1.2, zorder=3)
a2.set_xticks(x)
a2.set_xticklabels([str(L) for L in LEADS], fontsize=12)
a2.set_xlabel('Lead $h$ (months)', fontsize=14, fontweight='bold')
a2.set_ylabel('$\\Delta r$, DA-STE $-$ damped persistence',
              fontsize=13, fontweight='bold')
a2.set_title('(b) Paired margin against damped persistence',
             fontsize=14, pad=12)
a2.grid(axis='y', color='0.88', lw=0.8, zorder=0)
a2.set_axisbelow(True)
a2.legend(fontsize=10, frameon=False, loc='upper left')
for s in ('top', 'right'):
    a2.spines[s].set_visible(False)

fig.suptitle('Leakage-free forecast skill against honest baselines '
             '(1981$-$2017)', fontsize=15.5, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig(OUT / 'Figure_leadtime_baselines.png', dpi=300,
            bbox_inches='tight', facecolor='white')
plt.close(fig)

# ═══════════ FIGURE B ════════════════════════════════════════════════
MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
G = np.full((12, len(LEADS)), np.nan)
for i, mn in enumerate(MON):
    for j, L in enumerate(LEADS):
        row = spb[(spb.lead == L) & (spb.init_month == mn)]
        if not row.empty:
            G[i, j] = float(row.r_DA_STE.iloc[0])

fig, ax = plt.subplots(figsize=(8.6, 7.4))
vmax = float(np.nanmax(np.abs(G)))
im = ax.imshow(G, cmap='RdBu_r', norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0,
                                                   vmax=vmax),
               aspect='auto')
for i in range(12):
    for j in range(len(LEADS)):
        if np.isnan(G[i, j]):
            continue
        shade = 'white' if abs(G[i, j]) > 0.55 * vmax else 'black'
        ax.text(j, i, f"{G[i, j]:.2f}", ha='center', va='center',
                fontsize=11, color=shade)

ax.set_xticks(range(len(LEADS)))
ax.set_xticklabels([f"$h$={L}" for L in LEADS], fontsize=12)
ax.set_yticks(range(12))
ax.set_yticklabels(MON, fontsize=12)
ax.set_xlabel('Forecast lead (months)', fontsize=14, fontweight='bold')
ax.set_ylabel('Initialisation month', fontsize=14, fontweight='bold')
ax.set_title('DA-STE correlation by initialisation month\n'
             'pooled out of fold, 1981$-$2017',
             fontsize=14.5, fontweight='bold', pad=14)

# mark the April to June band, which is the barrier. The label goes
# below the axes rather than beside them, because an annotation placed
# to the right is clipped behind the colour bar.
ax.add_patch(plt.Rectangle((-0.5, 2.5), len(LEADS), 3.0, fill=False,
                           edgecolor='black', lw=2.4, zorder=5))
ax.set_xticks(np.arange(-0.5, len(LEADS), 1), minor=True)
ax.set_yticks(np.arange(-0.5, 12, 1), minor=True)
ax.grid(which='minor', color='white', lw=2.0)
ax.tick_params(which='minor', length=0)

cb = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.04)
cb.set_label('Pearson $r$', fontsize=13, fontweight='bold')
ax.text(0.5, -0.14, 'Boxed rows are the April to June initialisations. '
        'Skill there collapses from $h=6$ onward\nwhile December and '
        'January hold above 0.60, which is the spring predictability '
        'barrier.',
        transform=ax.transAxes, ha='center', va='top', fontsize=11.5)
fig.savefig(OUT / 'Figure_spb_heatmap.png', dpi=300, bbox_inches='tight',
            facecolor='white')
plt.close(fig)

# ═══════════ convert and gate ════════════════════════════════════════
MIN_W = 2000
print()
for stem in ('Figure_leadtime_baselines', 'Figure_spb_heatmap'):
    png = OUT / f'{stem}.png'
    im = Image.open(png).convert('RGB')
    im.save(OUT / f'{stem}.jpg', 'JPEG', dpi=(300, 300), quality=95,
            optimize=True)
    w, h = im.size
    status = 'OK' if w >= MIN_W else f'TOO NARROW, needs >= {MIN_W}'
    print(f"  {stem}.jpg   {w} x {h} px   "
          f"{w/300*25.4:.0f} mm at 300 dpi   {status}")

print("\nBoth written to Drive as .png and .jpg.")
