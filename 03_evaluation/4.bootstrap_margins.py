import numpy as np
import pandas as pd
from pathlib import Path

DRIVE = Path('/content/drive/MyDrive')
SEED, N_BOOT, BOOT_BLOCK = 42, 2000, 12
LO, HI = 2.5, 97.5
LEADS = (1, 3, 6, 9, 12, 18, 24)
COMPONENTS = ('MS-ConvLSTM', 'DA-GSTNN', '3D-CNN')

# the one interval the submitted manuscript reports at h = 12, kept for
# side-by-side comparison. It was computed on the previous
# scikit-learn, so it is printed rather than asserted.
PUBLISHED_H12_VS_PERS = (0.389, 0.107, 0.671)


def find_one(name, hints=()):
    for d in hints:
        p = Path(d) / name
        if p.is_file():
            return p
    hits = sorted((h for h in DRIVE.rglob(name) if h.is_file()),
                  key=lambda q: q.stat().st_mtime, reverse=True)
    if not hits:
        raise SystemExit(
            f"NOT FOUND under {DRIVE}: {name}\n"
            f"Run leakfree_extras.py first, it writes the oof_h*.csv files.")
    return hits[0]


OUT = find_one('oof_h12.csv',
               hints=(DRIVE / 'Work 1' / 'corrected_run',
                      DRIVE / 'corrected_run')).parent
print(f"working directory: {OUT}\n")


def r_of(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def rmse_of(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float).ravel()
                                  - np.asarray(b, float).ravel()) ** 2)))


def block_idx(n, block, rng):
    k = int(np.ceil(n / block))
    s = rng.integers(0, n, size=k)
    return np.concatenate([(x + np.arange(block)) % n for x in s])[:n]


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (np.nan, np.nan) if v.size == 0 else (
        float(np.percentile(v, LO)), float(np.percentile(v, HI)))


def verdict(lo, hi):
    if lo > 0:
        return 'excludes zero, DA-STE ahead'
    if hi < 0:
        return 'excludes zero, DA-STE BEHIND'
    return 'includes zero, not separable'


rows, t6 = [], []

for L in LEADS:
    f = OUT / f'oof_h{L:02d}.csv'
    if not f.is_file():
        print(f"  lead {L}: {f.name} not found, skipped")
        continue
    d = pd.read_csv(f)
    y = d['observed'].values
    n = len(y)

    # strongest single component at this lead, fixed by the full-sample
    # estimate rather than re-chosen inside each resample, which would
    # bias the comparison by taking a maximum over noisy values
    best_comp = max(COMPONENTS, key=lambda m: r_of(d[m].values, y))

    refs = [('persistence', 'persistence'),
            ('damped_persistence', 'damped persistence'),
            ('climatology', 'climatology'),
            (best_comp, f'best component ({best_comp})')]

    rng = np.random.default_rng(SEED)
    acc = {k: {'dr': [], 'rmsss': []} for k, _ in refs}
    for _ in range(N_BOOT):
        s = block_idx(n, BOOT_BLOCK, rng)
        ys = y[s]
        r_daste = r_of(d['DA-STE'].values[s], ys)
        e_daste = rmse_of(d['DA-STE'].values[s], ys)
        for key, _lbl in refs:
            acc[key]['dr'].append(r_daste - r_of(d[key].values[s], ys))
            e_ref = rmse_of(d[key].values[s], ys)
            acc[key]['rmsss'].append(1 - e_daste / e_ref
                                     if e_ref > 0 else np.nan)

    r_d, e_d = r_of(d['DA-STE'].values, y), rmse_of(d['DA-STE'].values, y)
    print("=" * 74)
    print(f"LEAD {L}    n = {n}    DA-STE  r {r_d:+.4f}   RMSE {e_d:.4f}")
    print("=" * 74)
    print(f"  {'reference':<26}{'ref r':>8}{'margin':>9}  {'95% CI':<20}"
          f"{'RMSSS':>8}  {'95% CI':<20}")
    for key, lbl in refs:
        r_ref = r_of(d[key].values, y)
        e_ref = rmse_of(d[key].values, y)
        dr = r_d - r_ref
        rs = 1 - e_d / e_ref
        dlo, dhi = ci(acc[key]['dr'])
        slo, shi = ci(acc[key]['rmsss'])
        v = verdict(dlo, dhi)
        print(f"  {lbl:<26}{r_ref:>8.4f}{dr:>+9.4f}  "
              f"[{dlo:+6.3f}, {dhi:+6.3f}]  {rs:>+8.3f}  "
              f"[{slo:+6.3f}, {shi:+6.3f}]")
        print(f"  {'':<26}{'':>8}{'':>9}  {v}")
        rows.append(dict(lead=L, reference=lbl, n=n,
                         r_DA_STE=round(r_d, 4), r_reference=round(r_ref, 4),
                         r_margin=round(dr, 4), r_margin_lo=round(dlo, 4),
                         r_margin_hi=round(dhi, 4),
                         RMSE_DA_STE=round(e_d, 4),
                         RMSE_reference=round(e_ref, 4),
                         RMSSS=round(rs, 4), RMSSS_lo=round(slo, 4),
                         RMSSS_hi=round(shi, 4),
                         margin_excludes_zero=bool(dlo > 0 or dhi < 0),
                         verdict=v))

    clim_lo, clim_hi = ci(acc['climatology']['rmsss'])
    damp = [r for r in rows if r['lead'] == L
            and r['reference'] == 'damped persistence'][0]
    t6.append(dict(
        lead=L, n=n, r_DA_STE=round(r_d, 4), RMSE_DA_STE=round(e_d, 4),
        r_persistence=round(r_of(d['persistence'].values, y), 4),
        r_damped=round(r_of(d['damped_persistence'].values, y), 4),
        r_climatology=round(r_of(d['climatology'].values, y), 4),
        r_best_component=round(r_of(d[best_comp].values, y), 4),
        best_component=best_comp,
        RMSSS_vs_climatology=round(1 - e_d / rmse_of(
            d['climatology'].values, y), 4),
        RMSSS_clim_lo=round(clim_lo, 4), RMSSS_clim_hi=round(clim_hi, 4),
        margin_vs_damped=damp['r_margin'],
        margin_damped_lo=damp['r_margin_lo'],
        margin_damped_hi=damp['r_margin_hi'],
        verdict_vs_damped=damp['verdict']))
    print()

pd.DataFrame(rows).to_csv(OUT / 'r4_margin_intervals.csv', index=False)
pd.DataFrame(t6).to_csv(OUT / 'r4_table6_revised.csv', index=False)

# ── the headline, stated once ────────────────────────────────────────
h12 = [r for r in rows if r['lead'] == 12]
if h12:
    print("=" * 74)
    print("THE h = 12 CLAIM, AGAINST EVERY REFERENCE")
    print("=" * 74)
    clean = all(r['r_margin_lo'] > 0 for r in h12)
    for r in h12:
        mark = 'OK ' if r['r_margin_lo'] > 0 else '** '
        print(f"  {mark}vs {r['reference']:<28}margin {r['r_margin']:+.4f}  "
              f"[{r['r_margin_lo']:+.3f}, {r['r_margin_hi']:+.3f}]")
    print(f"\n  submitted interval vs raw persistence was "
          f"{PUBLISHED_H12_VS_PERS[0]:+.3f} "
          f"[{PUBLISHED_H12_VS_PERS[1]:+.3f}, "
          f"{PUBLISHED_H12_VS_PERS[2]:+.3f}]")
    print()
    if clean:
        print("  Every margin excludes zero. The twelve-month claim stands")
        print("  against persistence, damped persistence, climatology and")
        print("  the strongest single component. This is the sentence the")
        print("  abstract should carry.")
    else:
        print("  At least one margin includes zero, marked ** above. The")
        print("  claim has to be written around whichever references")
        print("  survive, and the others reported as not separable.")
    print("=" * 74)

print("\nwritten to Drive")
print("  r4_margin_intervals.csv")
print("  r4_table6_revised.csv")
