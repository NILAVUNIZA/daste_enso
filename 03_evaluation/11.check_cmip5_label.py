
from pathlib import Path
import numpy as np
import xarray as xr

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    pass

NAME = 'cmip5_tr.label.1861_2001.nc'
import os
_base = Path(os.environ.get('DASTE_DATA',
                            '/content/drive/MyDrive/Dataset/CMIP5'))
path = _base / NAME
if not path.exists():
    hits = sorted(Path('/content/drive/MyDrive').rglob(NAME))
    if not hits:
        raise SystemExit(f"{NAME} not found under MyDrive.")
    path = hits[0]
print(f"reading {path}\n")

ds = xr.open_dataset(path, decode_times=False)

print("DIMENSIONS")
for k, v in ds.sizes.items():
    print(f"   {k:8} = {v}")

print("\nVARIABLES")
for k, v in ds.variables.items():
    print(f"   {k:8} {v.dims}  {v.shape}")

print("\nGLOBAL ATTRIBUTES")
for k, v in ds.attrs.items():
    print(f"   {k}: {str(v)[:150]}")

tname = 'time' if 'time' in ds.variables else None
if tname:
    t = np.asarray(ds[tname].values, dtype=float)
    d = np.diff(t)
    print(f"\ntime: length {t.size}")
    print(f"   first five    : {t[:5]}")
    print(f"   last  two     : {t[-2:]}")
    print(f"   step min/max  : {d.min():.1f} / {d.max():.1f}")
    print(f"   units         : {ds[tname].attrs.get('units', '(none)')}")

print("\n" + "=" * 66)
n    = ds.sizes.get('time')
lead = next((v for k, v in ds.sizes.items()
             if k not in ('time', 'lat', 'lon')), None)
if n == 2961 and lead and 20 <= lead <= 26:
    print(f"""
  CONFIRMED.  {n} records with a lead axis of {lead}.

  One row per sample, with every forecast lead stored against it. The
  targets therefore reach about {lead} months past each input year, and
  Ham et al.'s 1861-2004 is the input span plus that reach. The
  footnote in Section 2.1 is right as written. Nothing to change.
""")
elif n == 2961:
   
