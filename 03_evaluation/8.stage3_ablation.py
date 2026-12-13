═══════════════════════════════════════════════════════════════════════
#  STAGE III UNDER THE LEAKAGE-FREE PROTOCOL, FOR THE FOUR ABLATION ARMS
#
#  Per-member correlation on GODAS is a diagnostic. The paper's claim is
#  the stacked ensemble under blocked cross-validation with an embargo.
═══════════════════════════════════════════════════════════════════════

from pathlib import Path
import pathlib
import os
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor, BaggingRegressor

# ── locate the data folder ───────────────────────────────────────────
#  Set DASTE_DATA to the folder holding the arrays and this is used
#  directly. Otherwise the newest folder under Drive that contains all
#  of NEED is taken. Nothing is hard-coded, so the deposited copy
#  carries no author folder names.
NEED = ('F_full_clean.npy', 'godas_nino_label.npy')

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
        "Set DASTE_DATA to the folder that holds them, for example\n"
        "    import os; os.environ['DASTE_DATA'] = '/content/drive/MyDrive/...'")

CKPT = find_root()
print("using", CKPT)

SEED, WINDOW = 42, 12
LEADS = (1, 3, 6, 9, 12, 18, 24)
K_FOLDS, MIN_TRAIN = 5, 100
N_BOOT, BOOT_BLOCK = 2000, 12
LO, HI = 2.5, 97.5

ARMS = [('full',   'Full DA-GSTNN,  GRL on'),
        ('no_mmd', 'GRL only,       GRL on'),
        ('no_grl', 'MMD only,       GRL off'),
        ('no_da',  'Control,        GRL off')]

ADAPTED = {'full': True, 'no_mmd': True, 'no_grl': False, 'no_da': False}

# published Table 6 DA-STE correlations, for the harness gate
GATE_DASTE = {1: 0.8749, 3: 0.7168, 6: 0.3553, 9: 0.2101,
              12: 0.3293, 18: 0.1981, 24: 0.1575}
GATE_TOL = 0.02          # Stage III drifts across scikit-learn versions


# ── helpers, identical to leakfree_extras.py ─────────────────────────
def r_of(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def rmse_of(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float).ravel()
                                  - np.asarray(b, float).ravel()) ** 2)))


def folds_blocked(n, k, emb):
    edges = np.linspace(0, n, k + 1).astype(int)
    out = []
    for j in range(k):
        te = np.arange(edges[j], edges[j + 1])
        tr = np.setdiff1d(np.arange(n),
                          np.arange(max(edges[j] - emb, 0),
                                    min(edges[j + 1] + emb, n)))
        out.append((tr, te))
    return out


def am(Z):
    return np.column_stack([Z[:, 0:10].mean(1), Z[:, 10:20].mean(1),
                            Z[:, 20:30].mean(1)])


def block_boot_paired(d, rng, nboot=N_BOOT, block=BOOT_BLOCK):
    """Moving-block bootstrap on a paired difference series."""
    d = np.asarray(d, float).ravel()
    n = len(d)
    nb = int(np.ceil(n / block))
    starts_pool = np.arange(0, n - block + 1)
    out = np.empty(nboot)
    for b in range(nboot):
        s = rng.choice(starts_pool, size=nb, replace=True)
        idx = np.concatenate([np.arange(x, x + block) for x in s])[:n]
        out[b] = d[idx].mean()
    return out


# ── load ─────────────────────────────────────────────────────────────
print("=" * 72)
print("LOADING")
print("=" * 72)
print("CKPT", CKPT)

F = np.load(CKPT / 'F_full_clean.npy')
if (CKPT / 'godas_nino_label.npy').exists():
    lab = np.load(CKPT / 'godas_nino_label.npy').ravel()
elif 'godas_nino_label' in globals():
    lab = np.asarray(godas_nino_label).ravel()          # noqa: F821
else:
    raise SystemExit("MISSING godas_nino_label.npy. Run cellA_build_label.py.")

if len(lab) != 456:
    raise SystemExit(f"label series has {len(lab)} months, expected 456.")
if F.ndim != 2 or F.shape[1] != 30:
    raise SystemExit(f"F is {F.shape}, expected (N, 30).")

NSEQ, NLAB = len(F), len(lab)
CLIM = np.array([lab[m::12].mean() for m in range(12)])
print(f"F {F.shape}   labels {NLAB}")

members = {}
for tag, _ in ARMS:
    p = CKPT / f'ablation_members_{tag}.npy'
    if not p.is_file():
        raise SystemExit(f"MISSING {p.name}. Run the four arms first.")
    M = np.load(p)
    if M.shape[0] != 10:
        raise SystemExit(f"{p.name} is {M.shape}, expected (10, N).")
    members[tag] = M.T                                   # -> (N, 10)
    print(f"  {tag:8s} {M.shape}")

# ── SCALE GATE ───────────────────────────────────────────────────────
# The retrained 'full' arm is the same configuration as the DA-GSTNN
# block already in F. If the two are on different scales, the swap is
# meaningless and every number below would be quietly wrong.
print("\n" + "=" * 72)
print("SCALE GATE, retrained 'full' against the DA-GSTNN block in F")
print("=" * 72)
ref = F[:, 10:20]
for tag, _ in ARMS:
    A = members[tag]
    if len(A) != NSEQ:
        raise SystemExit(f"{tag}: {len(A)} rows, F has {NSEQ}. Not aligned.")
print(f"  F[:,10:20]  mean {ref.mean():+.4f}  sd {ref.std():.4f}"
      f"  min {ref.min():+.3f}  max {ref.max():+.3f}")
A = members['full']
print(f"  full        mean {A.mean():+.4f}  sd {A.std():.4f}"
      f"  min {A.min():+.3f}  max {A.max():+.3f}")
sd_ratio = A.std() / ref.std() if ref.std() > 0 else np.inf
print(f"  sd ratio    {sd_ratio:.3f}")
if not (0.7 < sd_ratio < 1.4):
    raise SystemExit(
        "STOPPING. The ablation members are not on the same scale as the\n"
        "DA-GSTNN block in F, so swapping them is not a valid comparison.\n"
        "Send me this block and I will find where the scaling diverges.")
print("  scale consistent, continuing")


# ── Stage III under the blocked protocol, for one F matrix ───────────
def stage3(Fmat, L):
    last = NLAB - 1 - (WINDOW - 1) - L
    idx = np.arange(0, min(NSEQ, last + 1))
    n = len(idx)
    if n < 200:
        return None
    tgt_i = idx + WINDOW - 1 + L
    yL = lab[tgt_i]
    FL = Fmat[idx]
    emb = WINDOW + L
    FOLDS = [(tr, te) for tr, te in folds_blocked(n, K_FOLDS, emb)
             if len(tr) >= MIN_TRAIN]
    gap = min(int(np.min(np.abs(te[:, None] - tr[None, :])))
              for tr, te in FOLDS)
    if gap <= WINDOW - 1 + L:
        raise SystemExit(f"lead {L}: separation {gap} too small.")

    daste = np.full(n, np.nan)
    ridge_p = np.full(n, np.nan)
    for tr, te in FOLDS:
        rg = RidgeCV(alphas=[1e-3, 1e-2, 1e-1, 1, 10.0]).fit(am(FL[tr]), yL[tr])
        ridge_p[te] = rg.predict(am(FL[te]))
        base = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                         max_depth=4, subsample=0.8,
                                         random_state=SEED)
        meta = BaggingRegressor(estimator=base, n_estimators=10,
                                max_samples=1.0, random_state=SEED,
                                n_jobs=-1).fit(FL[tr], yL[tr])
        daste[te] = meta.predict(FL[te])

    ok = np.isfinite(daste)
    clim = CLIM[tgt_i % 12]
    return dict(y=yL[ok], daste=daste[ok], ridge=ridge_p[ok],
                gstnn=FL[ok, 10:20].mean(1), clim=clim[ok], n=int(ok.sum()))


# ── PART 1, harness gate on the unmodified F ─────────────────────────
print("\n" + "=" * 72)
print("PART 1  harness gate, unmodified F against published Table 6")
print("=" * 72)
print(f"  {'lead':>5s} {'published':>10s} {'now':>10s} {'drift':>8s}")
bad = []
for L in LEADS:
    o = stage3(F, L)
    if o is None:
        continue
    got = r_of(o['daste'], o['y'])
    want = GATE_DASTE[L]
    d = got - want
    flag = "" if abs(d) <= GATE_TOL else "   <-- OUT OF TOLERANCE"
    if abs(d) > GATE_TOL:
        bad.append(L)
    print(f"  {L:5d} {want:10.4f} {got:10.4f} {d:+8.4f}{flag}")
if bad:
    raise SystemExit(
        f"\nSTOPPING. Leads {bad} do not reproduce the published values.\n"
        "The arm results below would not be trustworthy. Send me this table.")
print("  gate passed, the harness reproduces the submitted protocol")

# ── PART 2, each arm through the same protocol ───────────────────────
print("\n" + "=" * 72)
print("PART 2  each arm through Stage III, leakage-free")
print("=" * 72)
res = {}
for tag, label in ARMS:
    Fa = F.copy()
    Fa[:, 10:20] = members[tag]
    res[tag] = {}
    for L in LEADS:
        o = stage3(Fa, L)
        if o is not None:
            res[tag][L] = o
    print(f"  {tag:8s} done")

print(f"\n  DA-STE correlation, leakage-free")
print(f"  {'lead':>5s} " + " ".join(f"{t:>9s}" for t, _ in ARMS)
      + "   adapted-unadapted")
for L in LEADS:
    if L not in res['full']:
        continue
    vals = {t: r_of(res[t][L]['daste'], res[t][L]['y']) for t, _ in ARMS}
    adapt = (vals['full'] + vals['no_mmd']) / 2
    unadapt = (vals['no_grl'] + vals['no_da']) / 2
    print(f"  {L:5d} " + " ".join(f"{vals[t]:9.4f}" for t, _ in ARMS)
          + f"      {adapt - unadapt:+.4f}")

print(f"\n  DA-GSTNN component mean correlation (not stacked)")
print(f"  {'lead':>5s} " + " ".join(f"{t:>9s}" for t, _ in ARMS))
for L in LEADS:
    if L not in res['full']:
        continue
    print(f"  {L:5d} " + " ".join(
        f"{r_of(res[t][L]['gstnn'], res[t][L]['y']):9.4f}" for t, _ in ARMS))

# ── PART 3, paired contrasts with the null controls alongside ────────
print("\n" + "=" * 72)
print("PART 3  paired contrasts on DA-STE, moving-block bootstrap")
print("=" * 72)
print("  NULL rows differ only in a weight on a term the code proves is")
print("  zero. Their spread is the noise floor. Nothing smaller counts.\n")

CONTRASTS = [('full', 'no_mmd', 'NULL'),
             ('no_grl', 'no_da', 'NULL'),
             ('full', 'no_grl', 'adapted vs unadapted'),
             ('full', 'no_da', 'adapted vs unadapted'),
             ('no_mmd', 'no_grl', 'adapted vs unadapted'),
             ('no_mmd', 'no_da', 'adapted vs unadapted')]

rng = np.random.default_rng(SEED)
for L in LEADS:
    if L not in res['full']:
        continue
    print(f"  lead {L}, n = {res['full'][L]['n']}")
    print(f"    {'contrast':20s} {'delta r':>9s} {'95% CI':>20s}  kind")
    for a, b, kind in CONTRASTS:
        oa, ob = res[a][L], res[b][L]
        ya, yb = oa['y'], ob['y']
        if len(ya) != len(yb) or not np.allclose(ya, yb):
            print(f"    {a+' - '+b:20s}  targets differ, skipped")
            continue
        # paired per-month squared-error difference maps to delta r via
        # a bootstrap on the two correlation estimates over the same
        # resampled index set
        n = len(ya)
        nb = int(np.ceil(n / BOOT_BLOCK))
        pool = np.arange(0, n - BOOT_BLOCK + 1)
        draws = np.empty(N_BOOT)
        for k in range(N_BOOT):
            s = rng.choice(pool, size=nb, replace=True)
            ix = np.concatenate([np.arange(x, x + BOOT_BLOCK)
                                 for x in s])[:n]
            draws[k] = (r_of(oa['daste'][ix], ya[ix])
                        - r_of(ob['daste'][ix], yb[ix]))
        point = r_of(oa['daste'], ya) - r_of(ob['daste'], yb)
        lo, hi = np.percentile(draws, [LO, HI])
        star = "  excludes 0" if (lo > 0 or hi < 0) else ""
        print(f"    {a+' - '+b:20s} {point:+9.4f}  [{lo:+.4f}, {hi:+.4f}]"
              f"  {kind}{star}")
    print()

print("=" * 72)
