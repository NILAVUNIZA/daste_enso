from pathlib import Path
import numpy as np

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    pass

import os
ROOT = Path(os.environ.get('DASTE_DATA',
                           '/content/drive/MyDrive/Dataset/CMIP5'))
NAME = 'CMIP5.input.36mn.1861_2001.nc'
path = ROOT / NAME
if not path.exists():
    hits = sorted(Path('/content/drive/MyDrive').rglob(NAME))
    if not hits:
        raise SystemExit(f"{NAME} not found under MyDrive. Set ROOT by hand.")
    path = hits[0]
print(f"reading {path}\n")

import xarray as xr
ds = xr.open_dataset(path, decode_times=False)

print("DIMENSIONS")
for k, v in ds.sizes.items():
    print(f"   {k:8} = {v}")
print("\nVARIABLES")
for k, v in ds.variables.items():
    print(f"   {k:8} {v.dims}  {v.shape}")

print("\nGLOBAL ATTRIBUTES")
for k, v in ds.attrs.items():
    print(f"   {k}: {str(v)[:160]}")

# ── the time coordinate is what decides it ──────────────────────────
tname = 'time' if 'time' in ds.variables else list(ds.sizes)[0]
t = np.asarray(ds[tname].values) if tname in ds.variables else None
n = ds.sizes.get('time', None)
print(f"\ntime axis: name={tname}  length={n}")
if t is not None and t.size > 3:
    d = np.diff(t.astype(float))
    print(f"   first five values : {t[:5]}")
    print(f"   step: min {d.min():.4f}  max {d.max():.4f}  "
          f"distinct {len(np.unique(np.round(d, 6)))}")
    tu = ds[tname].attrs.get('units', '(no units attribute)')
    print(f"   units attribute   : {tu}")

print("\n" + "=" * 68)
print("WHAT THIS MEANS")
print("=" * 68)
lev = ds.sizes.get('lev', None)
if n == 2961 and lev == 36:
    print("""
  CASE A.  time = 2961 and lev = 36.

  2961 = 21 models x 141 years (1861 to 2001). Each entry on the time
  axis is one model-year, and the 36 lev entries are the 36 months of
  input that Ham et al. store per sample.

  The axis is therefore NOT a monthly series, and it is NOT continuous
  across models. A 12-month sliding window taken along it does not
  move through time at all, and every 141 steps it straddles the join
  between one model and the next.

  If your Cell 42 slid a window along this axis, Stage I was pretrained
  on sequences that are not time sequences. The GODAS evaluation is
  unaffected as an evaluation, since it is computed on the GODAS axis,
  which I verified is genuinely monthly. What changes is the
  description of the Stage I input in Section 2.1 and Table 1, and
  possibly the quality of the pretraining itself.

  Before writing anything, read your Cell 42 and check which axis it
  slides along and whether it uses the lev dimension.
""")
elif n == 2961 and lev == 3:
    print("""
  CASE B.  time = 2961 and lev = 3, the same layout as GODAS.

  Then the axis is a concatenated monthly series and 2961 months is
  246.75 years, which cannot be 1861 to 2001 for one model. It is
  several model records laid end to end. Sliding a 12-month window
  along it crosses the joins, and you lose 14 sequences per join, not
  14 in total.

  Section 2.1 then needs a sentence saying how many records were
  concatenated and whether windows spanning a join were removed.
""")
else:
    print(f"""
  NEITHER CASE.  time = {n}, lev = {lev}.

 
