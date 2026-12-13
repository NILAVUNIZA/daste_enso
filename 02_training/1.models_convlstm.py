import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib.pyplot as plt
import time
from scipy.stats import pearsonr
import pandas as pd
import os
from sklearn.metrics import precision_score, recall_score

# --- Custom Loss Function (moved from LOrnDyzp5Tgi) ---
class PearsonCorrelationLoss(nn.Module):
    def __init__(self, mse_weight=1.0, corr_weight=0.5):
        super(PearsonCorrelationLoss, self).__init__()
        self.mse_weight = mse_weight
        self.corr_weight = corr_weight
        self.mse = nn.MSELoss()

    def forward(self, output, target):
        mse_loss = self.mse(output, target)

        # Correlation coefficient calculation
        output_mean = torch.mean(output)
        target_mean = torch.mean(target)

        num = torch.sum((output - output_mean) * (target - target_mean))
        den = torch.sqrt(torch.sum((output - output_mean)**2) * torch.sum((target - target_mean)**2) + 1e-8)

        corr = num / den
        # We subtract correlation from 1 to minimize it (maximizing correlation)
        corr_loss = 1.0 - corr

        return self.mse_weight * mse_loss + self.corr_weight * corr_loss

# --- Global Helper Functions ---

def classify_enso_phase_numeric(nino_index_values, threshold=0.5):
    phases = np.empty_like(nino_index_values, dtype=int)
    phases[nino_index_values >= threshold] = 2
    phases[nino_index_values <= -threshold] = 0
    phases[(nino_index_values > -threshold) & (nino_index_values < threshold)] = 1
    return phases

def calculate_nino_climatology_from_labels(nino_labels_da):
    if not np.issubdtype(nino_labels_da.time.dtype, np.datetime64):
        raise ValueError("Time coordinate must be datetime64 for climatology calculation.")
    climatology = nino_labels_da.groupby('time.month').mean(dim='time')
    return climatology

def calculate_metrics_helpers(predictions, targets, target_climatology_aligned=None):
    metrics = {}
    preds, targs = predictions.flatten(), targets.flatten()
    pred_phases = classify_enso_phase_numeric(preds)
    true_phases = classify_enso_phase_numeric(targs)
    metrics['Phase Accuracy'] = np.mean(pred_phases == true_phases)
    if target_climatology_aligned is not None:
        climatology_aligned = target_climatology_aligned.flatten()
        pred_anomalies = preds - climatology_aligned
        true_anomalies = targs - climatology_aligned
        if np.std(pred_anomalies) > 0 and np.std(true_anomalies) > 0:
            metrics['Anomaly Correlation'] = pearsonr(pred_anomalies, true_anomalies)[0]
        else:
            metrics['Anomaly Correlation'] = 0.0
        metrics['ACCS'] = metrics['Anomaly Correlation']
        rmse_forecast_anom = np.sqrt(np.mean((pred_anomalies - true_anomalies)**2))
        rmse_climatology_anom = np.sqrt(np.mean(true_anomalies**2))
        metrics['RMSSS'] = 1 - (rmse_forecast_anom / rmse_climatology_anom) if rmse_climatology_anom > 0 else 0.0
    else:
        metrics['Anomaly Correlation'] = np.nan
        metrics['ACCS'] = np.nan
        metrics['RMSSS'] = np.nan
    metrics['Amplitude Error'] = np.std(preds) - np.std(targs)
    metrics['Overall Precision'] = precision_score(true_phases, pred_phases, average='macro', zero_division=0)
    metrics['Overall Recall'] = recall_score(true_phases, pred_phases, average='macro', zero_division=0)
    return metrics

def calculate_skill_metrics(predictions, targets, target_climatology_aligned=None):
    preds, targs = predictions.flatten(), targets.flatten()
    rmse = np.sqrt(np.mean((preds - targs)**2))
    corr = np.corrcoef(preds, targs)[0, 1] if np.std(preds) > 0 and np.std(targs) > 0 else 0
    mae = np.mean(np.abs(preds - targs))
    results = {'RMSE': rmse, 'Correlation': corr, 'MAE': mae}
    results.update(calculate_metrics_helpers(predictions, targets, target_climatology_aligned))
    return results

def get_data_for_training(ds, lab, tropical_pacific_bounds):
    b, res = tropical_pacific_bounds, 5
    lats = np.arange(b['lat_min'], b['lat_max'] + res, res)
    lons = np.arange(b['lon_min'], b['lon_max'] + res, res)
    da = ds['sst'].mean('lev') if 'lev' in ds['sst'].dims else ds['sst']
    da = da.sel(lat=slice(b['lat_min'], b['lat_max']), lon=slice(b['lon_min'], b['lon_max'])).interp(lat=lats, lon=lons, method='nearest')
    sst = np.nan_to_num(da.values, nan=0.0).astype(np.float32)
    clim = np.stack([sst[m::12].mean(axis=0) for m in range(12)])
    anom = np.array([sst[i] - clim[i % 12] for i in range(len(sst))])
    gl, gt = np.gradient(sst, axis=(2, 1))
    f = np.stack([sst, anom, gl, gt], axis=1)
    common = np.intersect1d(da.time.values, lab.time.values)
    return f[np.isin(da.time.values, common)], lab.sel(time=common).values.astype(np.float32), da.time.values[np.isin(da.time.values, common)]

def prep_sequences(f_data, t_data, mu_val, sd_val, seq_len_val, pred_horizon_val):
    f_data_norm = (f_data - mu_val) / sd_val
    n = len(f_data_norm) - seq_len_val - pred_horizon_val + 1
    if n <= 0: return torch.empty(0), torch.empty(0)
    X = torch.from_numpy(np.stack([f_data_norm[i:i+seq_len_val] for i in range(n)]))
    y = torch.from_numpy(t_data[seq_len_val + pred_horizon_val - 1 : seq_len_val + pred_horizon_val - 1 + n])
    return X, y

class _ConvLSTMCell(nn.Module):
    def __init__(self, in_ch, hid_ch, ks=3):
        super().__init__()
        self.hid_ch = hid_ch
        self.conv = nn.Conv2d(in_ch + hid_ch, 4 * hid_ch, ks, padding=ks//2)
        self.bn = nn.BatchNorm2d(hid_ch)
    def forward(self, x, h, c):
        gates = self.conv(torch.cat([x, h], 1))
        i, f, o, g = gates.chunk(4, 1)
        c_next = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h_next = torch.sigmoid(o) * torch.tanh(c_next)
        return self.bn(h_next), c_next
    def init(self, B, H, W, dev):
        z = torch.zeros(B, self.hid_ch, H, W, device=dev)
        return z, z.clone()

class LightConvLSTMEnso(nn.Module):
    def __init__(self, in_ch=4, hid=64): # Increased hidden dimension from 16 to 64
        super().__init__()
        self.f1 = _ConvLSTMCell(in_ch, hid, ks=3)
        self.f2 = _ConvLSTMCell(hid, hid, ks=3)
        self.pool = nn.AdaptiveAvgPool2d((4, 8))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(hid * 4 * 8, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x):
        B, T, C, H, W = x.shape
        h1, c1 = self.f1.init(B, H, W, x.device)
        h2, c2 = self.f2.init(B, H, W, x.device)
        for t in range(T):
            h1, c1 = self.f1(x[:, t], h1, c1)
            h2, c2 = self.f2(h1, h2, c2)
        return self.head(self.pool(h2)).squeeze(-1)

def run_ensemble_pipeline(
    cmip5_input_decoded, godas_input_decoded, soda_input_decoded,
    cmip5_nino_label, godas_nino_label, soda_nino_label,
    tropical_pacific_bounds, n_members=3, epochs=100 # Increased epochs
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("⚙️ Pre-calculating data sequences...")
    c5_f, c5_t, _ = get_data_for_training(cmip5_input_decoded, cmip5_nino_label, tropical_pacific_bounds)
    gd_f, gd_t, _ = get_data_for_training(godas_input_decoded, godas_nino_label, tropical_pacific_bounds)
    mu, sd = c5_f.mean((0, 2, 3), keepdims=True), c5_f.std((0, 2, 3), keepdims=True) + 1e-8

    X_c5, y_c5 = prep_sequences(c5_f, c5_t, mu, sd, 12, 3)
    X_gd, y_gd = prep_sequences(gd_f, gd_t, mu, sd, 12, 3)

    n_val = int(len(X_c5) * 0.15)
    train_ds, val_ds = random_split(TensorDataset(X_c5, y_c5), [len(X_c5)-n_val, n_val])
    train_ldr = DataLoader(train_ds, batch_size=32, shuffle=True, pin_memory=True)
    val_ldr = DataLoader(val_ds, batch_size=32, pin_memory=True)
    test_ldr = DataLoader(TensorDataset(X_gd, y_gd), batch_size=32, pin_memory=True)

    godas_nino_climatology = calculate_nino_climatology_from_labels(godas_nino_label)
    test_target_times = godas_nino_label.sel(time=godas_nino_label.time[14:14+len(y_gd)]).time.values
    aligned_climatology_for_test = np.array([godas_nino_climatology.sel(month=pd.to_datetime(t).month).item() for t in test_target_times])

    ensemble_preds, individual_model_metrics, best_model_paths = [], [], []
    all_trained_models = []
    gc.collect()

    for m in range(n_members):
        print(f"\n🚀 Training member {m+1}/{n_members}...")
        path_m = f"best_model_member_{m+1}.pth"
        model = LightConvLSTMEnso(4, 64).to(device) # Initializing with increased hid
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4) # Changed to AdamW and adjusted LR
        # Changed loss function to PearsonCorrelationLoss
        crit = PearsonCorrelationLoss(mse_weight=1.0, corr_weight=0.5)
        # Changed scheduler to CosineAnnealingWarmRestarts
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=20, T_mult=2, eta_min=1e-7)

        best_val_corr, patience, epochs_no_improve = -np.inf, 20, 0 # Increased patience

        for ep in range(epochs):
            model.train()
            for xb, yb in train_ldr:
                opt.zero_grad()
                loss = crit(model(xb.to(device)), yb.to(device).flatten()) # Flatten yb for loss
                loss.backward()
                opt.step()

            model.eval()
            v_preds, v_targets = [], []
            with torch.no_grad():
                for xb, yb in val_ldr:
                    p = model(xb.to(device))
                    v_preds.append(p.cpu().numpy())
                    v_targets.append(yb.numpy())

            v_preds, v_targets = np.concatenate(v_preds).flatten(), np.concatenate(v_targets).flatten() # Flatten targets here
            val_metrics = calculate_skill_metrics(v_preds, v_targets, target_climatology_aligned=aligned_climatology_for_test)
            current_val_corr = val_metrics['Correlation']

            if current_val_corr > best_val_corr:
                best_val_corr = current_val_corr
                torch.save(model.state_dict(), path_m)
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            scheduler.step(ep) # Update scheduler based on epoch

            if ep % 10 == 0:
                print(f"  Epoch {ep:2d} | Val Corr: {current_val_corr:.4f} | Best Val Corr: {best_val_corr:.4f} | LR: {opt.param_groups[0]['lr']:.6f}")

            if epochs_no_improve >= patience:
                print(f"  Early stopping triggered after {epochs_no_improve} epochs without improvement.")
                break

        best_model_paths.append(path_m)
        model.load_state_dict(torch.load(path_m))
        all_trained_models.append(model)
        m_preds = []
        with torch.no_grad():
            for xb, yb in test_ldr: m_preds.append(model(xb.to(device)).cpu().numpy())
        ensemble_preds.append(np.concatenate(m_preds).flatten()) # Flatten predictions here
        individual_model_metrics.append(calculate_skill_metrics(ensemble_preds[-1], y_gd.numpy().flatten(), target_climatology_aligned=aligned_climatology_for_test)) # Flatten y_gd.numpy()

    final_preds = np.mean(ensemble_preds, axis=0)
    ensemble_metrics = calculate_skill_metrics(final_preds, y_gd.numpy().flatten(), target_climatology_aligned=aligned_climatology_for_test) # Flatten y_gd.numpy()

    for path in best_model_paths:
        if os.path.exists(path): os.remove(path)
    return final_preds, y_gd.numpy(), ensemble_metrics, individual_model_metrics, None, None, None, None, all_trained_models, mu, sd