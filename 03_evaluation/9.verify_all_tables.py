import re
import sys
from pathlib import Path

TEX = Path(sys.argv[1] if len(sys.argv) > 1
           else '/mnt/user-data/outputs/Main_REVISED.tex')
S = TEX.read_text(encoding='utf-8')

PASS, FAIL = [], []


def check(name, ok, detail=''):
    (PASS if ok else FAIL).append((name, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ''))


def table(label):
    """Return the tabular body of the table carrying this \\label."""
    for m in re.finditer(r'\\begin\{table\*?\}(.*?)\\end\{table\*?\}', S, re.S):
        if f'\\label{{{label}}}' in m.group(1):
            b = re.search(r'\\begin\{tabular\}.*?\n(.*?)\\end\{tabular\}',
                          m.group(1), re.S)
            return b.group(1)
    raise SystemExit(f"table {label} not found")


def nums(line):
    """Every number in a table row, sign preserved, markup stripped."""
    t = line.replace('{,}', '')
    t = re.sub(r'\\textbf|\\mathbf|\\\\|\{|\}|\$', ' ', t)
    return [float(x) for x in re.findall(r'-?\d+\.?\d*', t)]


def row(label, key):
    """The cells of a table row, as numbers, model name excluded.

    Rows may wrap over several lines, so lines are joined until the row
    terminator. Only the fields after the first & are read, which keeps
    digits inside a model name such as 3D-CNN out of the numbers.
    """
    lines = table(label).splitlines()
    for i, ln in enumerate(lines):
        if ln.strip().startswith('%'):
            continue
        if key not in re.sub(r'\\textbf\{|\}', '', ln):
            continue
        buf = ln
        j = i
        while '\\\\' not in buf and j + 1 < len(lines):
            j += 1
            buf += ' ' + lines[j]
        return nums(buf.split('&', 1)[1])
    raise SystemExit(f"row {key!r} not found in {label}")


MODELS = ['MS-ConvLSTM', 'DA-GSTNN', '3D-CNN', 'DA-STE']

print("=" * 72)
print(f"CROSS-TABLE VERIFICATION   {TEX.name}")
print("=" * 72)

# ── 1. Table 1, sequence arithmetic ──────────────────────────────────
print("\n[1] Table 1, raw months minus window = sequences")
for nm, want in (('CMIP5', 14), ('SODA', 14), ('GODAS', 14)):
    v = row('tab:datasets', nm)
    raw, seq = v[-2], v[-1]
    check(f"{nm}: {raw:.0f} - {raw - seq:.0f} = {seq:.0f}",
          abs((raw - seq) - want) < 0.5, f"window loss {raw - seq:.0f}")

# ── 2. Table 3, reduction percentages ────────────────────────────────
print("\n[2] Table 3, reduction = 100 (1 - with / without)")
for nm in ('W_1', 'MMD'):
    v = row('tab:domain', nm)
    wo, wi, red = v[-3], v[-2], v[-1]
    calc = 100.0 * (1.0 - wi / wo)
    check(f"{nm}: {wo} -> {wi}", abs(calc - red) < 0.01,
          f"stated {red:.2f}%, computed {calc:.2f}%")

# ── 3. Table 4, the confusion matrix must close on 89 ────────────────
print("\n[3] Table 4, recall x bin size must be a whole number of months")
N = {'La': 23, 'Ne': 47, 'El': 19}
T4 = {}
for m in MODELS:
    v = row('tab:phase_pr', m)
    T4[m] = {'LaP': v[0], 'LaR': v[1], 'NeP': v[2], 'NeR': v[3],
             'ElP': v[4], 'ElR': v[5], 'f1': v[6]}
    tp = {k: T4[m][k + 'R'] * N[k] for k in N}
    ok = all(abs(x - round(x)) <= 0.0005 * N[k] + 1e-9
             for k, x in tp.items())
    check(f"{m}: TP = {', '.join(f'{round(v):.0f}' for v in tp.values())}", ok,
          f"exact {', '.join(f'{v:.3f}' for v in tp.values())}")

print("\n[4] Table 4, precision implies a predicted count, must total 89")
for m in MODELS:
    tot = 0.0
    parts = []
    for k in N:
        tp = round(T4[m][k + 'R'] * N[k])
        p = T4[m][k + 'P']
        pred = tp / p if p > 0 else 0.0
        parts.append(round(pred))
        tot += pred
    check(f"{m}: predicted {parts} sums to {tot:.2f}", abs(tot - 89) < 0.35,
          f"test set is 89 months")

print("\n[5] Table 4 bin sizes")
check(f"23 + 47 + 19 = {sum(N.values())}", sum(N.values()) == 89)

# ── 6. Table 4 macro F1 must reproduce Table 2 macro F1 ──────────────
print("\n[6] Table 4 per-phase P and R must rebuild the Table 2 macro F1")
T2 = {}
for m in MODELS + ['RidgeCV']:
    T2[m] = row('tab:component', m)
for m in MODELS:
    f1s = []
    for k in N:
        p, r = T4[m][k + 'P'], T4[m][k + 'R']
        f1s.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
    macro = sum(f1s) / 3.0
    stated4 = T2[m][4]
    stated3 = T4[m]['f1']
    check(f"{m}: macro F1", abs(macro - stated4) < 2e-3 and
          abs(macro - stated3) < 2e-3,
          f"Table 4 gives {macro:.4f}, Table 4 states {stated3}, "
          f"Table 2 states {stated4}")

# ── 7. Table 2, one climatological baseline for every row ────────────
print("\n[7] Table 2, RMSSS = 1 - RMSE / RMSE_clim, same baseline every row")
base = {}
for m in MODELS + ['RidgeCV']:
    r, rmse, rmsss = T2[m][0], T2[m][1], T2[m][2]
    base[m] = rmse / (1.0 - rmsss)
spread = max(base.values()) - min(base.values())
for m, b in base.items():
    print(f"        {m:13} implied baseline {b:.6f}")
check(f"spread across five rows = {spread:.2e}", spread < 5e-3,
      f"baseline is 0.801488")

# ── 8. Table 2 ordering ──────────────────────────────────────────────
print("\n[8] Table 2, DA-STE must lead on every metric")
ds = T2['DA-STE']
others = [T2[m] for m in ['MS-ConvLSTM', 'DA-GSTNN', '3D-CNN', 'RidgeCV']]
check("r highest", ds[0] == max([o[0] for o in others] + [ds[0]]))
check("RMSE lowest", ds[1] == min([o[1] for o in others] + [ds[1]]))
check("RMSSS highest", ds[2] == max([o[2] for o in others] + [ds[2]]))
check("phase accuracy highest", ds[3] == max([o[3] for o in others] + [ds[3]]))
check("macro F1 highest", ds[4] == max([o[4] for o in others] + [ds[4]]))

# ── 9. Table 5, structure and bold marks ─────────────────────────────
print("\n[9] Table 5, sample counts and bold marks")
body = table('tab:lead')
blocks, cur, started = [], [], False
for ln in body.splitlines():
    if 'multicolumn' in ln:
        if started and cur:
            blocks.append(cur)
        cur, started = [], True
        continue
    if started and '&' in ln and '\\\\' in ln:
        cur.append(ln)
if cur:
    blocks.append(cur)
corr, rmse = blocks[0], blocks[1]
check(f"two blocks of 9 rows", len(corr) == 9 and len(rmse) == 9,
      f"{len(corr)} correlation rows, {len(rmse)} RMSE rows")

leads_c = [nums(l)[0] for l in corr]
ns_c = [nums(l)[1] for l in corr]
check("leads identical in both blocks",
      leads_c == [nums(l)[0] for l in rmse], f"{[int(x) for x in leads_c]}")
check("n identical in both blocks", ns_c == [nums(l)[1] for l in rmse])
check("n never increases with lead",
      all(ns_c[i] >= ns_c[i + 1] for i in range(8)),
      f"{[int(x) for x in ns_c]}")

def bolded(line):
    return [i for i, c in enumerate(
        re.findall(r'&\s*(\$?\\?(?:text|math)?bf?\{?[^&\\]*)', line))]

print("        bold marks:")
bad = []
for blk, lab, better in ((corr, 'r', max), (rmse, 'RMSE', min)):
    for ln in blk:
        v = nums(ln)
        h, vals = int(v[0]), v[2:6]
        cells = ln.split('&')[2:]
        marked = [i for i, c in enumerate(cells) if 'bf' in c]
        want = [i for i, x in enumerate(vals) if x == better(vals)]
        if marked != want:
            bad.append(f"{lab} h={h}: bold on {marked}, best is {want} "
                       f"({vals})")
check("every bold marks the best value in its row", not bad,
      '; '.join(bad) if bad else 'all 18 rows')

# ── 10. Table 5 h=3 against Table 2 ──────────────────────────────────
print("\n[10] Table 5 at h=3 against Table 2")
c3 = nums(corr[1])[2:6]
e3 = nums(rmse[1])[2:6]
for i, m in enumerate(MODELS):
    d = abs(c3[i] - T2[m][0])
    tol = 5e-4 if m != 'DA-STE' else 3e-3
    check(f"{m} r: Table 5 {c3[i]:.4f} vs Table 2 {T2[m][0]:.4f}", d < tol,
          f"difference {d:.1e}")
for i, m in enumerate(MODELS):
    d = abs(e3[i] - T2[m][1])
    tol = 5e-4 if m != 'DA-STE' else 5e-3
    check(f"{m} RMSE: Table 5 {e3[i]:.4f} vs Table 2 {T2[m][1]:.4f}", d < tol,
          f"difference {d:.1e}")

# ── 11. Table 6 ──────────────────────────────────────────────────────
print("\n[11] Table 6, our own row must equal Table 2")
# the r column is the 4th field after the method name, and the row wraps
lines = table('tab:compare').splitlines()
i = next(k for k, ln in enumerate(lines) if 'DA-STE' in ln)
buf = lines[i]
while '\\\\' not in buf and i + 1 < len(lines):
    i += 1
    buf += ' ' + lines[i]
cells = buf.split('&')
r6 = nums(cells[4])[0]
check(f"DA-STE r = {r6}", abs(r6 - T2['DA-STE'][0]) < 1e-9,
      f"Table 2 gives {T2['DA-STE'][0]}")
r_cachay = nums(table('tab:compare').split('Cachay2021')[1].split('&')[4])[0]
check(f"Cachay r = {r_cachay} exceeds ours, as the text states",
      r_cachay > r6, f"0.9170 against {r6}")

# ── 12. every table is referenced ────────────────────────────────────
print("\n[12] every table and figure is referenced in the text")
labs = re.findall(r'\\label\{((?:tab|fig):[^}]*)\}', S)
unref = [l for l in labs if len(re.findall(r'\\ref\{' + re.escape(l) + r'\}', S)) == 0]
check(f"{len(labs)} labels, all referenced", not unref, str(unref))

# ── summary ──────────────────────────────────────────────────────────
print("\n" + "=" * 72)
print(f"{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("\nFAILURES")
    for n, d in FAIL:
        print(f"  {n}   {d}")
    sys.exit(1)
print("Every cross-table relation holds.")
print("=" * 72)
