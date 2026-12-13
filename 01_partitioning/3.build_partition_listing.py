══════════════════════════════════════════════════════════════════════

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    pass

import csv
import numpy as np
from pathlib import Path

from pathlib import Path
DATA_ROOT = Path(os.environ.get("DASTE_DATA", "./data"))
OUT = ROOT
WINDOW, LEAD, OFFSET = 12, 3, 14        # target of sequence i is month i+14
START_Y, START_M = 1980, 1
N_SEQ = 442


def grab(name):
    p = ROOT / name
    if p.is_file():
        return p
    hits = sorted(ROOT.rglob(name), key=lambda q: q.stat().st_mtime,
                  reverse=True)
    if not hits:
        raise SystemExit(f"NOT FOUND on Drive: {name}")
    return hits[0]


def cal(idx):
    t = (START_Y * 12 + (START_M - 1)) + int(idx)
    return f"{t // 12}-{t % 12 + 1:02d}"


_p = grab('meta_splits_FIXED.npz')
print(f"using {_p}")
sp = np.load(_p)
_keys = list(sp.keys())
for _k in ('train_idx', 'test_idx'):
    if _k not in _keys:
        raise SystemExit(
            f"'{_k}' is not in {_p.name}.\nKeys present: {_keys}\n"
            "Send me this line and I will adjust the names.")
train_idx = np.sort(np.asarray(sp['train_idx']).ravel())
test_idx = np.sort(np.asarray(sp['test_idx']).ravel())
print(f"train {len(train_idx)}   test {len(test_idx)}   "
      f"total {len(train_idx) + len(test_idx)}")

if len(np.intersect1d(train_idx, test_idx)):
    raise SystemExit("train and test overlap")
if len(train_idx) + len(test_idx) != N_SEQ:
    raise SystemExit(f"expected {N_SEQ} sequences, got "
                     f"{len(train_idx) + len(test_idx)}")

# ── the two blocked-CV fold maps, as used in the paper ───────────────
def folds(k):
    return np.array_split(np.arange(N_SEQ), k)


FOLD = {}
for k in (5, 8):
    FOLD[k] = np.empty(N_SEQ, dtype=int)
    for f, idx in enumerate(folds(k), start=1):
        FOLD[k][idx] = f

# embargo at h=3 is WINDOW + LEAD sequences either side of the test block
EMB = WINDOW + LEAD
embargoed = np.zeros(N_SEQ, dtype=bool)
for idx in folds(5):
    lo, hi = idx[0], idx[-1]
    a, b = max(0, lo - EMB), min(N_SEQ - 1, hi + EMB)
    embargoed[a:lo] = True
    embargoed[hi + 1:b + 1] = True

split = np.array(['train'] * N_SEQ, dtype=object)
split[test_idx] = 'test'

csv_path = OUT / 'Supplementary_S1_partition_months.csv'
with open(csv_path, 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['seq_index', 'input_window_start', 'input_window_end',
                'target_month', 'scattered_split', 'blocked_fold_K5',
                'blocked_fold_K8', 'embargoed_at_h3_K5'])
    for i in range(N_SEQ):
        w.writerow([i, cal(i), cal(i + WINDOW - 1), cal(i + OFFSET),
                    split[i], FOLD[5][i], FOLD[8][i],
                    'yes' if embargoed[i] else 'no'])
print(f"written {csv_path}")

# ── the readable summary ─────────────────────────────────────────────
adj = sum(1 for i in test_idx
          if (i - 1) in set(train_idx.tolist()) or
             (i + 1) in set(train_idx.tolist()))

txt_path = OUT / 'Supplementary_S1_partition_months.txt'
with open(txt_path, 'w') as fh:
    W = fh.write
    W("SUPPLEMENTARY S1\n")
    W("Month lists for every partition reported\n")
    W("=" * 66 + "\n\n")
    W("Sequence i uses GODAS months i to i+11 and verifies at month\n")
    W("i+14, counting from January 1980. The 456 GODAS monthly fields\n")
    W(f"therefore yield {N_SEQ} sequences whose targets span "
      f"{cal(OFFSET)} to {cal(N_SEQ - 1 + OFFSET)}.\n\n")

    W("-" * 66 + "\n")
    W(f"1. SCATTERED PARTITION, as originally submitted\n")
    W("-" * 66 + "\n")
    W(f"   training sequences : {len(train_idx)}\n")
    W(f"   test sequences     : {len(test_idx)}\n")
    W(f"   test targets span  : {cal(test_idx[0] + OFFSET)} to "
      f"{cal(test_idx[-1] + OFFSET)}\n")
    W(f"   test months with a training month immediately adjacent: "
      f"{adj} of {len(test_idx)}\n\n")
    W("   The 89 test target months, in calendar order:\n\n")
    row = [cal(i + OFFSET) for i in test_idx]
    for j in range(0, len(row), 8):
        W("     " + "  ".join(row[j:j + 8]) + "\n")
    W("\n   The 353 training target months, in calendar order:\n\n")
    row = [cal(i + OFFSET) for i in train_idx]
    for j in range(0, len(row), 8):
        W("     " + "  ".join(row[j:j + 8]) + "\n")

    for k in (5, 8):
        W("\n" + "-" * 66 + "\n")
        W(f"2. BLOCKED CROSS-VALIDATION WITH EMBARGO, K = {k}\n")
        W("-" * 66 + "\n")
        W(f"   Embargo at h=3 is W + h = {EMB} sequences either side of\n")
        W("   each test block. Every sequence is predicted out of fold.\n\n")
        for f, idx in enumerate(folds(k), start=1):
            W(f"   fold {f}: test targets {cal(idx[0] + OFFSET)} to "
              f"{cal(idx[-1] + OFFSET)}  ({len(idx)} months)\n")
    W("\n" + "=" * 66 + "\n")
    W("Per-sequence detail, including fold membership and embargo\n")
    W("status, is in Supplementary_S1_partition_months.csv\n")
print(f"written {txt_path}")

print(f"\ncheck: {adj} of {len(test_idx)} test months sit beside a "
      f"training month")
print(f"       the manuscript and the response letter both state 88 of 89")
if adj != 88:
    print("       MISMATCH, send me this output before submitting")