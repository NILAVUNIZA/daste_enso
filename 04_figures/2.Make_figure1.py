#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════
#  FIGURE 1, domain-mean SST anomaly densities, CMIP5 against GODAS
═══════════════════════════════════════════════════════════════════════

from pathlib import Path
import pathlib
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# ── paths, edit these two ────────────────────────────────────────────
# ── locate the data folder ───────────────────────────────────────────
#  DASTE_DATA wins if set. Otherwise the newest folder under Drive
#  holding all of NEED is used. No author folder name is hard-coded.
NEED = ('CMIP5.input.36mn.1861_2001.nc', 'godas.input.1980_2017.nc')

def find_root():
    env = os.environ.get('DASTE_DATA')
    if env and all((pathlib.Path(env) / n).is_file() for n in NEED):
        return pathlib.Path(env)
    for base in (pathlib.Path('/content/drive/MyDrive/Dataset'),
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
OUT = Path("Figure1_sst_density.png")

FILES = {
    "cmip5": ("CMIP5.input.36mn.1861_2001.nc", ("sst1", "sst"), 2961),
    "godas": ("godas.input.1980_2017.nc", ("sst", "sst1"), 456),
}
LON0, LON1, LAT0, LAT1 = 120.0, 280.0, -30.0, 30.0   # the model window
FILL = -4.99e8
LEV = 0                      # one distinct monthly field per record

# colours sampled from the originally submitted figure
BLUE, RED, GREY, INK = "#3C4EBC", "#E15545", "#666666", "#1a1a1a"
ALPHA = 0.40


# ── style, equivalent to the house settings, written out in full ─────
def apply_style():
    plt.rcParams.update({
        "font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11,
        "legend.fontsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.9, "axes.titlelocation": "left",
        "axes.titleweight": "normal", "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.9, "ytick.major.width": 0.9,
        "figure.dpi": 150, "savefig.dpi": 400, "savefig.bbox": "standard",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


# ── read one file and return its level-0 field ───────────────────────
def load(path, candidates):
    try:
        import xarray as xr
        ds = xr.open_dataset(path, decode_times=False)
        var = next((c for c in candidates if c in ds.data_vars), None)
        if var is None:
            raise SystemExit(f"none of {candidates} in {path.name}, "
                             f"found {list(ds.data_vars)}")
        lon = np.asarray(ds["lon"].values, "f8")
        lat = np.asarray(ds["lat"].values, "f8")
        fld = np.asarray(ds[var].isel(lev=LEV).values, "f8")
    except ImportError:
        from scipy.io import netcdf_file
        f = netcdf_file(str(path), "r", mmap=False)
        var = next((c for c in candidates if c in f.variables), None)
        if var is None:
            raise SystemExit(f"none of {candidates} in {path.name}, "
                             f"found {list(f.variables)}")
        lon = np.array(f.variables["lon"][:], "f8")
        lat = np.array(f.variables["lat"][:], "f8")
        fld = np.array(f.variables[var][:, LEV], "f8")
    fld[fld <= FILL] = np.nan
    return lon, lat, fld, var


# ── reduce each monthly field to one area-weighted number ────────────
def domain_mean(path, candidates, n_expect):
    lon, lat, fld, var = load(path, candidates)
    mlat = (lat >= LAT0) & (lat <= LAT1)
    mlon = (lon >= LON0) & (lon <= LON1)
    if (mlat.sum(), mlon.sum()) != (13, 33):
        raise SystemExit(f"{path.name}: window selects "
                         f"{mlat.sum()} x {mlon.sum()}, expected 13 x 33")
    if fld.shape[0] != n_expect:
        raise SystemExit(f"{path.name}: {fld.shape[0]} months, "
                         f"expected {n_expect}")
    sub = fld[:, mlat][:, :, mlon]
    w = np.broadcast_to(np.cos(np.deg2rad(lat[mlat]))[:, None], sub.shape[1:])
    w = np.where(np.isfinite(sub), w, np.nan)
    series = np.nansum(sub * w, axis=(1, 2)) / np.nansum(w, axis=(1, 2))
    if not np.isfinite(series).all():
        raise SystemExit(f"{path.name}: non-finite values in the series")
    print(f"  {path.name}  var {var}  n {series.size}  "
          f"mean {series.mean():+.5f}  sd {series.std():.5f}")
    return series


def main():
    print("extracting")
    series = {}
    for tag, (name, cands, n) in FILES.items():
        p = ROOT / name
        if not p.is_file():
            raise SystemExit(f"not found: {p}")
        series[tag] = domain_mean(p, cands, n)
    c, g = series["cmip5"], series["godas"]
    ratio = (c.std() / g.std()) ** 2
    print(f"  variance ratio CMIP5/GODAS {ratio:.3f}   "
          f"difference of means {c.mean()-g.mean():+.5f}")

    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.linspace(-1.05, 1.05, 800)

    # Methods:
    # 1. Each value is one monthly SST anomaly field reduced to a single
    #    number by an area-weighted mean over 120E-280E and 30S-30N,
    #    the 13 x 33 grid the networks receive.
    # 2. CMIP5 is 2,961 monthly fields, GODAS is 456, level index 0.
    # 3. Curves are Gaussian kernel density estimates at Scott's
    #    bandwidth. Dashed lines mark the two sample means.
    # 4. The quoted spread is the sample standard deviation.
    for v, col, lab in (
            (c, BLUE, f"CMIP5 simulation,  $n$ = 2,961,  sd {c.std():.3f}"),
            (g, RED, f"GODAS reanalysis,  $n$ = 456,  sd {g.std():.3f}")):
        d = stats.gaussian_kde(v)(x)
        ax.plot(x, d, color=col, lw=2, label=lab, zorder=3)
        ax.fill_between(x, d, color=col, alpha=ALPHA, zorder=2)
        ax.axvline(v.mean(), color=col, lw=1.2, ls=(0, (4, 3)), zorder=4)

    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(0, None)
    ax.margins(y=0.08)
    ax.set_xlabel("Domain-mean SST anomaly ($^{\\circ}$C)")
    ax.set_ylabel("Probability density")
    ax.legend(loc="upper left", handlelength=1.6, borderpad=0.2)

    top = ax.get_ylim()[1]
    ax.annotate("means coincide\nto $0.003\\,^{\\circ}$C",
                xy=(c.mean(), top * 0.52), xytext=(0.30, top * 0.60),
                fontsize=9, color=GREY, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.9,
                                shrinkA=0, shrinkB=2))
    ax.text(0.985, 0.93, f"CMIP5 variance {ratio:.2f}$\\times$ GODAS",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=10, color=INK, fontweight="bold")

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT)
    plt.close(fig)
    print(f"written {OUT.resolve()}")


if __name__ == "__main__":
    main()
