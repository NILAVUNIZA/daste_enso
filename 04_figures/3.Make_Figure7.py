try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    pass

import pickle
import types
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# The checkpoint folder has moved more than once. Take whichever of
# these exists and holds dagstnn_noDA.pt, rather than one hardcoded path.
_CANDIDATES = [
    Path('/content/drive/MyDrive/Work 1/'
         'corrected_run-20261208T072541Z-1-001-20261209T094725Z-1-001/'
         'corrected_run-20261208T072541Z-1-001/corrected_run'),
    Path('/content/drive/MyDrive/corrected_run'),
    Path('/content/drive/MyDrive/Work 1/corrected_run'),
]
ROOT = next((p for p in _CANDIDATES if (p / 'dagstnn_noDA.pt').exists()), None)
if ROOT is None:
    found = sorted(Path('/content/drive/MyDrive').rglob('dagstnn_noDA.pt'))
    if not found:
        raise SystemExit(
            "dagstnn_noDA.pt is nowhere under MyDrive. Set ROOT by hand.")
    ROOT = found[0].parent
    print(f"found the checkpoint folder by search: {ROOT}")
print(f"ROOT = {ROOT}")

OUT = ROOT / 'figures_final'
OUT.mkdir(parents=True, exist_ok=True)
SEED, MAX_PER_DOMAIN = 42, 1500
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

COL = {'CMIP5': '#1f77b4', 'GODAS': '#d62728', 'SODA': '#2ca02c'}

for nm in ('X_cmip5_graph_nodes_n', 'X_godas_graph_nodes_n',
           'X_soda_graph_nodes_n', 'dagstnn_ensemble'):
    if nm not in globals():
        raise SystemExit(f"MISSING: {nm}\nRun Cell 42 and the restore cell.")

# ── the two arms: one adapted member, one unadapted model ────────────
class _Shim:
    pass


class _Tolerant(pickle.Unpickler):
    def find_class(self, mod, name):
        try:
            return super().find_class(mod, name)
        except (AttributeError, ModuleNotFoundError):
            return type(name, (_Shim,), {})


_tol = types.ModuleType('tolerant_pickle')
_tol.Unpickler, _tol.load = _Tolerant, pickle.load
_tol.Pickler, _tol.dump = pickle.Pickler, pickle.dump
_tol.HIGHEST_PROTOCOL = pickle.HIGHEST_PROTOCOL


def members_of(obj):
    for k in ('models', 'ensemble_models', 'nets'):
        v = getattr(obj, k, None)
        if isinstance(v, (list, tuple, nn.ModuleList)) and len(v):
            return list(v)
    reg = getattr(obj, '_modules', None)
    if isinstance(reg, dict):
        for k in ('models', 'ensemble_models', 'nets'):
            v = reg.get(k)
            if isinstance(v, (list, tuple, nn.ModuleList)) and len(v):
                return list(v)
    raise SystemExit("cannot find members inside dagstnn_ensemble")


net_da = members_of(dagstnn_ensemble)[0]                     # noqa: F821
obj = torch.load(ROOT / 'dagstnn_noDA.pt', map_location=device,
                 pickle_module=_tol, weights_only=False)
net_no = obj if isinstance(obj, nn.Module) else None
if net_no is None:
    raise SystemExit("dagstnn_noDA.pt did not load as an nn.Module")
print(f"adapted member : {type(net_da).__name__}, "
      f"use_domain_classifier={getattr(net_da,'use_domain_classifier','?')}")
print(f"unadapted model: {type(net_no).__name__}, "
      f"use_domain_classifier={getattr(net_no,'use_domain_classifier','?')}")
if getattr(net_no, 'use_domain_classifier', True):
    raise SystemExit("the no-DA model reports use_domain_classifier True")


def features(net, X, batch=64):
    """Penultimate-layer features, the second return of forward()."""
    net = net.eval().to(device)
    outs = []
    with torch.no_grad():
        Xt = torch.FloatTensor(X).to(device)
        for i in range(0, len(Xt), batch):
            r = net(Xt[i:i + batch], return_features=True)
            if not (isinstance(r, tuple) and len(r) == 2):
                raise SystemExit("forward(return_features=True) did not "
                                 "return (pred, features)")
            outs.append(r[1].cpu().numpy())
    return np.concatenate(outs, 0)


rng = np.random.default_rng(SEED)
DOM = {}
for nm, arr in (('CMIP5', X_cmip5_graph_nodes_n),        # noqa: F821
                ('GODAS', X_godas_graph_nodes_n),        # noqa: F821
                ('SODA',  X_soda_graph_nodes_n)):        # noqa: F821
    a = np.asarray(arr)
    if len(a) > MAX_PER_DOMAIN:
        a = a[rng.choice(len(a), MAX_PER_DOMAIN, replace=False)]
    DOM[nm] = a
    print(f"  {nm:6} {a.shape}")

EMB = {}
for tag, net in (('without DA', net_no), ('with DA', net_da)):
    print(f"\nextracting features, {tag} ...")
    # Not named F: cell 22 binds F to torch.nn.functional, and this
    # script runs at Colab's global scope, so F here would shadow it and
    # break any later re-run of the training cells.
    FEATS = {k: features(net, v) for k, v in DOM.items()}
    X = np.concatenate([FEATS[k] for k in ('CMIP5', 'GODAS', 'SODA')], 0)
    lab = np.concatenate([[k] * len(FEATS[k]) for k in
                          ('CMIP5', 'GODAS', 'SODA')])
    print(f"  stacked {X.shape}, reducing then t-SNE ...")
    Xp = PCA(n_components=min(50, X.shape[1]),
             random_state=SEED).fit_transform(X)
    EMB[tag] = (TSNE(n_components=2, perplexity=30, init='pca',
                     learning_rate='auto', random_state=SEED).fit_transform(Xp),
                lab)
    print("  done")

# ── draw ─────────────────────────────────────────────────────────────
# Methods:
# 1. Penultimate-layer features of one DA-GSTNN member trained with the
#    adaptation objective and one of identical architecture trained with
#    it disabled.
# 2. Up to 1500 samples per domain, drawn at seed 42, for CMIP5, GODAS
#    and SODA.
# 3. PCA to 50 components, then t-SNE at perplexity 30, PCA
#    initialisation, seed 42.
# 4. Top panel without the adaptation objective, bottom panel with it.
# 5. Axis numbers are omitted because t-SNE coordinates have no units
#    and no canonical orientation.

# Set the style out in full rather than through a helper, so the script
# runs unchanged in the Zenodo deposit.
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'legend.fontsize': 8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'savefig.dpi': 400,
    'savefig.bbox': 'tight',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

FINAL_W_IN = 7.2          # full page width, 183 mm
fig, axes = plt.subplots(2, 1, figsize=(FINAL_W_IN, 7.0))

for ax, letter, tag in zip(axes, ('a', 'b'),
                           ('without DA', 'with DA')):
    xy, lab = EMB[tag]
    for k in ('CMIP5', 'SODA', 'GODAS'):
        m = lab == k
        ax.scatter(xy[m, 0], xy[m, 1], s=4.0, c=COL[k], label=k,
                   alpha=0.75, linewidths=0)
    ax.set_xlabel('t-SNE dimension 1')
    ax.set_ylabel('t-SNE dimension 2')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.margins(0.05)
    ax.legend(markerscale=3.5, loc='upper right', frameon=False,
              handletextpad=0.3, borderaxespad=0.4)
    ax.set_title(tag, loc='left', pad=5)
    ax.text(-0.04, 1.03, letter, transform=ax.transAxes,
            fontsize=10, fontweight='bold', va='bottom', ha='right')

fig.tight_layout(h_pad=2.2)
out = OUT / 'Figure7.png'
fig.savefig(out, facecolor='white')
plt.close(fig)

