import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

OUT = 'Figure9.jpg'

# The DA-STE row and the three margin arrays below are the recomputed
# Stage III values, which are the ones in Tables 5 and 6 of the paper.
# They supersede an earlier set taken from multilead_strict.csv and
# multilead_margins.csv, written before Stage III was refitted under
# scikit-learn 1.6.1; the largest difference between the two sets is
# 0.005174 at h = 18. The other four series and PERS are unaffected.

LEADS = np.array([1, 3, 6, 9, 12, 18, 24])

SERIES = [
    # label,        values,                                      colour,    marker, lw, z
    ('MS-ConvLSTM', [0.8145, 0.6383, 0.3318, 0.0800, -0.0677, -0.2093, -0.2706], '#0072B2', 'o', 1.4, 2),
    ('DA-GSTNN',    [0.7485, 0.6512, 0.4130, 0.1849,  0.0656, -0.0615, -0.1993], '#1B8F6B', 's', 1.4, 2),
    ('3D-CNN',      [0.8630, 0.7782, 0.5028, 0.2238,  0.0758, -0.0409, -0.2536], '#B5730B', '^', 1.4, 2),
    ('DA-STE',      [0.8747, 0.7158, 0.3577, 0.2094,  0.3344,  0.1929,  0.1551], '#B5577F', 'D', 2.6, 5),
]
PERS = np.array([0.9732, 0.8050, 0.4364, 0.1148, -0.0601, -0.2074, -0.3158])

MARGIN = np.array([-0.0984, -0.0892, -0.0787, 0.0947, 0.3945, 0.4003, 0.4709])
MLO = np.array([-0.156, -0.180, -0.234, -0.127, 0.109, 0.128, 0.165])
MHI = np.array([-0.060, -0.016, 0.077, 0.326, 0.677, 0.633, 0.759])

INK, MUTED, GRID = '#1a1a1a', '#5a5a5a', '#d8d8d8'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.5,
    'axes.edgecolor': MUTED, 'axes.linewidth': 0.7,
    'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 300, 'savefig.dpi': 300,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5))

# ── panel (a), correlation against lead ──────────────────────────────
ax1.axhline(0, color=MUTED, lw=0.8, zorder=1)
ax1.plot(LEADS, PERS, color=INK, lw=2.0, ls='--', marker='x', ms=5.5,
         mew=1.4, label='Persistence', zorder=4)
for lab, v, c, m, lw, z in SERIES:
    ax1.plot(LEADS, v, color=c, lw=lw, marker=m, ms=4.6,
             mec='white', mew=0.6, label=lab, zorder=z)

ax1.set_xlabel('Forecast lead $h$ (months)')
ax1.set_ylabel('Pearson $r$')
ax1.set_xticks(LEADS)
ax1.set_xlim(0, 25)
ax1.set_ylim(-0.42, 1.04)
ax1.yaxis.set_major_locator(MultipleLocator(0.2))
ax1.grid(axis='y', color=GRID, lw=0.6, zorder=0)
ax1.set_axisbelow(True)
ax1.set_title('(a) Skill against lead time', loc='left',
              fontsize=9, fontweight='bold', pad=8)

# direct labels, so the two lines that carry the argument need no legend lookup
ax1.annotate('DA-STE', xy=(24, 0.1551), xytext=(21.3, 0.33),
             color='#8E3F62', fontsize=8.5, fontweight='bold', ha='center')
ax1.annotate('Persistence', xy=(24, -0.3158), xytext=(20.6, -0.40),
             color=INK, fontsize=8.5, fontweight='bold', ha='center')

ax1.legend(frameon=False, fontsize=7.6, loc='upper right',
           handlelength=2.0, borderaxespad=0.2, labelspacing=0.32)

# ── panel (b), the paired margin over persistence ────────────────────
ax2.axhline(0, color=INK, lw=1.0, zorder=3)
ax2.fill_between(LEADS, MLO, MHI, color='#B5577F', alpha=0.20,
                 lw=0, zorder=1, label='95% CI')
ax2.plot(LEADS, MARGIN, color='#B5577F', lw=2.4, marker='D', ms=5,
         mec='white', mew=0.7, zorder=4, label='DA-STE $-$ persistence')

# shade where the interval clears zero, which is the claim
for x0, x1 in [(10.5, 25)]:
    ax2.axvspan(x0, x1, color='#1B8F6B', alpha=0.055, lw=0, zorder=0)
ax2.text(17.8, -0.26, 'interval clears zero', fontsize=7.6,
         color='#1F7A5C', ha='center', style='italic')

ax2.set_xlabel('Forecast lead $h$ (months)')
ax2.set_ylabel('Correlation margin over persistence')
ax2.set_xticks(LEADS)
ax2.set_xlim(0, 25)
ax2.set_ylim(-0.33, 0.85)
ax2.yaxis.set_major_locator(MultipleLocator(0.2))
ax2.grid(axis='y', color=GRID, lw=0.6, zorder=0)
ax2.set_axisbelow(True)
ax2.set_title('(b) Paired margin, DA-STE minus persistence', loc='left',
              fontsize=9, fontweight='bold', pad=8)
ax2.legend(frameon=False, fontsize=7.6, loc='upper left',
           handlelength=2.0, borderaxespad=0.2, labelspacing=0.32)

fig.tight_layout(pad=1.1, w_pad=2.4)
fig.savefig(OUT, bbox_inches='tight', facecolor='white', pil_kwargs={'quality': 95})
print(f"written {OUT}")
