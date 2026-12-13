# ═══════════════════════════════════════════════════════════════════════
#  CELL 8  —  replaces your CELL 58
#  Heading: "Step 3.10: DataLoaders for Source (CMIP5) and Target (GODAS)"
#
#  ONE CHANGE: the target-domain loader now uses only the 353 training
#  months instead of all 442. The 89 test months no longer influence the
#  adapted feature representation.
# ═══════════════════════════════════════════════════════════════════════

from torch.utils.data import DataLoader, random_split, Subset
import torch

if 'DA_GSTNN_CONFIG' not in globals():
    DA_GSTNN_CONFIG = {'training': {'seed': 42, 'batch_size': 32}}
    print("Warning: DA_GSTNN_CONFIG was missing, initialized with defaults.")

# ── SOURCE DOMAIN: CMIP5, unchanged ───────────────────────────────────
n_cmip5 = len(cmip5_dataset_graph)
n_train = int(0.8 * n_cmip5)
n_val   = n_cmip5 - n_train
torch.manual_seed(DA_GSTNN_CONFIG['training']['seed'])
cmip5_train, cmip5_val = random_split(cmip5_dataset_graph, [n_train, n_val])

train_loader_src = DataLoader(cmip5_train,
                              batch_size=DA_GSTNN_CONFIG['training']['batch_size'],
                              shuffle=True, drop_last=True)
val_loader_src   = DataLoader(cmip5_val,
                              batch_size=DA_GSTNN_CONFIG['training']['batch_size'],
                              shuffle=False)

# ══════════════════════════════════════════════════════════════════════
#  TARGET DOMAIN — THE CHANGE
#
#  BEFORE:
#      godas_loader = DataLoader(godas_dataset_graph, ...)   # all 442
#      -> the 89 test months shaped the adapted representation
#
#  AFTER: restricted to train_idx (353 months)
# ══════════════════════════════════════════════════════════════════════
godas_target_subset = Subset(godas_dataset_graph, train_idx.tolist())

godas_loader = DataLoader(godas_target_subset,
                          batch_size=DA_GSTNN_CONFIG['training']['batch_size'],
                          shuffle=True, drop_last=True)

# ── verification ──────────────────────────────────────────────────────
print(f"CMIP5 train : {len(train_loader_src.dataset)} samples, "
      f"{len(train_loader_src)} batches")
print(f"CMIP5 val   : {len(val_loader_src.dataset)} samples")
print(f"GODAS target: {len(godas_loader.dataset)} samples, "
      f"{len(godas_loader)} batches")

assert len(godas_loader.dataset) == 353, (
    f"Stage II target has {len(godas_loader.dataset)} samples, expected 353. "
    "The 89 test months must NOT be in the target domain.")

_used = set(godas_target_subset.indices)
assert _used.isdisjoint(set(test_idx.tolist())), "TEST MONTHS LEAKED INTO STAGE II"

print("\n  Stage II target domain restricted to the 353 training months.")
print("  The 89 test months are untouched until Stage III prediction.")

# ── keep a record for the reviewer response ───────────────────────────
import json
prov = {
    'stage_II_source'      : 'CMIP5 graph sequences, 80/20 train/val',
    'stage_II_target'      : f'GODAS train_idx only, n={len(godas_target_subset)}',
    'stage_II_target_mode' : 'unlabelled (MMD + domain classifier only)',
    'test_months_used_in_stage_II': False,
    'n_test_quarantined'   : int(len(test_idx)),
}
json.dump(prov, open(CKPT / 'stage2_provenance.json', 'w'), indent=2)
print(f"\n  Provenance written to {CKPT / 'stage2_provenance.json'}")