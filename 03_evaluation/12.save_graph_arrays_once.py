
import numpy as np
from pathlib import Path

_CANDIDATES = [
    Path('/content/drive/MyDrive/Work 1/'
         'corrected_run-20261208T072541Z-1-001-20261209T094725Z-1-001/'
         'corrected_run-20261208T072541Z-1-001/corrected_run'),
    Path('/content/drive/MyDrive/corrected_run'),
    Path('/content/drive/MyDrive/Work 1/corrected_run'),
]
import os
_env = os.environ.get('DASTE_DATA')
if _env:
    _CANDIDATES.insert(0, Path(_env))
ROOT = next((p for p in _CANDIDATES if p.exists()), None)
if ROOT is None:
    raise SystemExit("no checkpoint folder found, set ROOT by hand")
print(f"ROOT = {ROOT}")

WANT = {
    'X_cmip5_graph_nodes_n.npy': 'X_cmip5_graph_nodes_n',
    'X_godas_graph_nodes_n.npy': 'X_godas_graph_nodes_n',
    'X_soda_graph_nodes_n.npy':  'X_soda_graph_nodes_n',
}

for fname, vname in WANT.items():
    if vname not in globals():
        raise SystemExit(f"MISSING: {vname}. Run Cell 42 first.")

for fname, vname in WANT.items():
    a = np.asarray(globals()[vname])
    if a.ndim != 4 or a.shape[1:] != (12, 33, 2):
        raise SystemExit(f"{vname} has shape {a.shape}, expected (n, 12, 33, 2)")
    if not np.isfinite(a).all():
        raise SystemExit(f"{vname} holds non-finite values, do not save it")

    # X_godas_graph_nodes_n.npy is already on Drive and is the array every
    # published DA-GSTNN number was computed from. Never overwrite it with
    # a rebuild that differs. If the rebuild matches, Cell 42 reproduced
    # the original preprocessing exactly, which is worth knowing.
    if (ROOT / fname).exists():
        old = np.load(ROOT / fname)
        if old.shape != a.shape:
            raise SystemExit(
                f"{fname} on Drive is {old.shape}, the rebuild is {a.shape}. "
                "Not overwriting. Cell 42 is not reproducing the original.")
        d = float(np.abs(old - a).max())
        if d > 1e-10:
            raise SystemExit(
                f"{fname} on Drive differs from the rebuild, max |diff| "
                f"= {d:.3e}. Not overwriting. Work out why before going on.")
        print(f"  {fname} already on Drive and the rebuild matches "
              f"exactly (max |diff| = {d:.1e}), left as it is")
        continue

    np.save(ROOT / fname, a)
    back = np.load(ROOT / fname)
    assert back.shape == a.shape and np.array_equal(back, a), f"{fname} did not round-trip"
    print(f"  saved and verified {fname}  {a.shape}  "
          f"{(ROOT / fname).stat().st_size / 1e6:.1f} MB")

