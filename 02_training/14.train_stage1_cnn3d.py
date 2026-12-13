import torch
import torch.nn as nn
import numpy as np
import time
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score
import pandas as pd # Import pandas for datetime operations

# Ensure CNN3DEnsemble and calculate_skill_metrics are defined globally
if 'CNN3DEnsemble' not in globals():
    raise NameError("CNN3DEnsemble class not found. Please ensure it is defined in a previous cell.")
if 'calculate_skill_metrics' not in globals():
    raise NameError("calculate_skill_metrics function not found. Please ensure it is defined in a previous cell.")

print("\n" + "="*70)
print("INITIALIZING 3D-CNN ENSEMBLE")
print("="*70)

# Start timer
start_time_cnn3d = time.time()

# Update TRAINING_CONFIG_CNN3D to ensemble member size
TRAINING_CONFIG_CNN3D['n_ensemble_models'] = 10

# Initialize ensemble
cnn3d_ensemble = CNN3DEnsemble(
    model_class=CNN3DModel,
    n_models=TRAINING_CONFIG_CNN3D['n_ensemble_models'],
    device=TRAINING_CONFIG_CNN3D['device'],
    model_params=TRAINING_CONFIG_CNN3D['model_params']
)

print(f"CNN3D Ensemble initialized with {TRAINING_CONFIG_CNN3D['n_ensemble_models']} models")

# Train ensemble
trained_cnn3d_ensemble = None
try:
    trained_cnn3d_ensemble = cnn3d_ensemble.train_ensemble(
        train_loader=train_loader_cnn3d,
        val_loader=val_loader_cnn3d,
        config=TRAINING_CONFIG_CNN3D
    )
    training_time_cnn3d = time.time() - start_time_cnn3d
    print(f"\n✓ CNN3D Ensemble training completed in {training_time_cnn3d:.2f} seconds")

except Exception as e:
    print(f"Error during CNN3D ensemble training: {e}")

# ==============================================
# EVALUATE 3D-CNN ENSEMBLE
# ==============================================
print("\n" + "="*70)
print("EVALUATING 3D-CNN ENSEMBLE WITH COMPREHENSIVE METRICS")
print("="*70)

if trained_cnn3d_ensemble is not None:
    X_val_cnn3d = []
    y_val_cnn3d = []
    for batch in val_loader_cnn3d:
        X_val_cnn3d.append(batch[0])
        y_val_cnn3d.append(batch[1])

    X_val_cnn3d_tensor_np = torch.cat(X_val_cnn3d, dim=0).numpy()
    y_val_cnn3d_tensor = torch.cat(y_val_cnn3d, dim=0).numpy()

    # Prepare climatology for ACCS/RMSSS calculation
    val_indices = val_dataset_cnn3d.indices
    climatology_obj = calculate_nino_climatology_from_labels(cmip5_nino_label)

    # Offset by (seq_len + pred_horizon - 1)
    val_target_times = train_t_times_combined[14:][val_indices]
    aligned_climatology_val = np.array([climatology_obj.sel(month=pd.to_datetime(t).month).item() for t in val_target_times])

    print("Making CNN3D ensemble predictions...")
    predictions_cnn3d = trained_cnn3d_ensemble.predict(X_val_cnn3d_tensor_np, return_uncertainty=True)
    preds_mean = predictions_cnn3d['mean']

    print("\nCalculating 3D-CNN skill metrics...")
    metrics_cnn3d = calculate_skill_metrics(preds_mean, y_val_cnn3d_tensor, target_climatology_aligned=aligned_climatology_val)

    # Categorical classification labels
    predicted_phases_cnn3d = classify_enso_phase_numeric(preds_mean)
    true_phases_cnn3d = classify_enso_phase_numeric(y_val_cnn3d_tensor)

    # Calculate F1-Score (Macro) and classification stats
    f1_macro_cnn3d = f1_score(true_phases_cnn3d, predicted_phases_cnn3d, average='macro', zero_division=0)
    overall_precision_cnn3d = precision_score(true_phases_cnn3d, predicted_phases_cnn3d, average='macro', zero_division=0)
    overall_recall_cnn3d = recall_score(true_phases_cnn3d, predicted_phases_cnn3d, average='macro', zero_division=0)

    # Calculate per-phase precision and recall
    phase_labels_cnn3d = ['La Niña', 'Neutral', 'El Niño']
    precision_per_phase_cnn3d = precision_score(true_phases_cnn3d, predicted_phases_cnn3d, labels=[0, 1, 2], average=None, zero_division=0)
    recall_per_phase_cnn3d = recall_score(true_phases_cnn3d, predicted_phases_cnn3d, labels=[0, 1, 2], average=None, zero_division=0)

    print("\n--- 3D-CNN ENSEMBLE PERFORMANCE (Validation Set) ---")
    print(f"  Correlation (r) : {metrics_cnn3d.get('Correlation', 0):.4f}")
    print(f"  ACCS            : {metrics_cnn3d.get('ACCS', 0):.4f}")
    print(f"  RMSSS           : {metrics_cnn3d.get('RMSSS', 0):.4f}")
    print(f"  RMSE            : {metrics_cnn3d.get('RMSE', 0):.4f} °C")
    print(f"  MAE             : {metrics_cnn3d.get('MAE', 0):.4f} °C")
    print(f"  Amplitude Error : {metrics_cnn3d.get('Amplitude Error', 0):.4f}")
    print(f"  Phase Accuracy  : {metrics_cnn3d.get('Phase Accuracy', 0)*100:.2f}%")
    print(f"  Macro F1-Score  : {f1_macro_cnn3d:.4f}")

    print("\n--- Precision and Recall per ENSO Phase (3D-CNN) ---")
    for i, label in enumerate(phase_labels_cnn3d):
        print(f"  {label:<8}: Precision = {precision_per_phase_cnn3d[i]:.4f}, Recall = {recall_per_phase_cnn3d[i]:.4f}")

    print(f"\n  Overall (Macro Avg) Precision: {overall_precision_cnn3d:.4f}")
    print(f"  Overall (Macro Avg) Recall   : {overall_recall_cnn3d:.4f}")

    # Save results
    trained_cnn3d_ensemble.save_ensemble('cnn3d_ensemble.pth')
    results_cnn3d = {
        'predictions': predictions_cnn3d,
        'targets': y_val_cnn3d_tensor,
        'metrics': metrics_cnn3d,
        'f1_score': f1_macro_cnn3d,
        'overall_precision': overall_precision_cnn3d,
        'overall_recall': overall_recall_cnn3d,
        'config': TRAINING_CONFIG_CNN3D,
        'training_time': training_time_cnn3d
    }
    np.save('cnn3d_results.npy', results_cnn3d)

    globals().update({
        'cnn3d_ensemble': cnn3d_ensemble,
        'trained_cnn3d_ensemble': trained_cnn3d_ensemble,
        'metrics_cnn3d': metrics_cnn3d,
        'f1_macro_cnn3d': f1_macro_cnn3d,
        'precision_per_phase_cnn3d': precision_per_phase_cnn3d,
        'recall_per_phase_cnn3d': recall_per_phase_cnn3d

    })
else:
    print("Training failed.")