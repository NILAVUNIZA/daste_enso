import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import time

# Ensure PearsonCorrelationLoss and ENSOCompositeLoss classes are defined (copied for robustness)
class PearsonCorrelationLoss(nn.Module):
    """
    Pearson Correlation Loss for ENSO forecasting.
    Combines MSE with Pearson correlation to prevent learning inverse relationships.
    """
    def __init__(self, mse_weight=1.0, corr_weight=0.5):
        super().__init__()
        self.mse_weight = mse_weight
        self.corr_weight = corr_weight

    def forward(self, predictions, targets):
        # Clamp to prevent extreme values
        pred = torch.clamp(predictions, -10, 10)
        targ = torch.clamp(targets, -10, 10)

        # MSE loss component
        mse_loss = F.mse_loss(pred, targ)

        # Pearson correlation component
        pred_mean = pred.mean()
        targ_mean = targ.mean()
        pred_std = pred.std() + 1e-8
        targ_std = targ.std() + 1e-8

        pred_norm = (pred - pred_mean) / pred_std
        targ_norm = (targ - targ_mean) / targ_std
        correlation = (pred_norm * targ_norm).mean()

        # Combined loss: minimize MSE, MAXIMIZE correlation
        total_loss = self.mse_weight * mse_loss - self.corr_weight * correlation

        return total_loss

class ENSOCompositeLoss(nn.Module):
    """Combined loss function for better ENSO prediction"""
    def __init__(self, alpha=0.3, beta=0.2, gamma=0.1):
        super().__init__()
        self.alpha = alpha  # Phase loss weight
        self.beta = beta    # Gradient loss weight
        self.gamma = gamma  # Seasonal weight

    def forward(self, predictions, targets, month_indices=None):
        # 1. Main MSE loss
        mse_loss = F.mse_loss(predictions.squeeze(), targets)

        # 2. Phase-aware loss (critical for ENSO)
        pred_sign = torch.sign(predictions.squeeze())
        target_sign = torch.sign(targets)
        phase_loss = F.l1_loss(pred_sign, target_sign)

        # 3. Gradient consistency loss
        if len(predictions) > 1:
            pred_grad = predictions[1:] - predictions[:-1]
            target_grad = targets[1:] - targets[:-1]
            grad_loss = F.mse_loss(pred_grad.squeeze(), target_grad)
        else:
            grad_loss = torch.tensor(0.0, device=predictions.device)

        # 4. Seasonal weighting (optional)
        if month_indices is not None:
            # Higher weight for critical ENSO months (Sep-Feb)
            weights = torch.ones_like(predictions)
            critical_months = [9, 10, 11, 12, 1, 2]  # Sep to Feb
            for idx, month in enumerate(month_indices):
                if month in critical_months:
                    weights[idx] = 2.0
            seasonal_loss = (weights * (predictions.squeeze() - targets)**2).mean()
        else:
            seasonal_loss = torch.tensor(0.0, device=predictions.device)

        # Combined loss
        total_loss = mse_loss + \
                    self.alpha * phase_loss + \
                    self.beta * grad_loss + \
                    self.gamma * seasonal_loss

        return total_loss

def train_cnn3d_model(model, train_loader, val_loader, config):
    """
    Trains the CNN3DModel with validation, early stopping, and gradient clipping.
    """
    device = config['device']
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay']
    )

    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=config['patience'] // 2
    )

    if config['use_pearson_loss']:
        criterion = PearsonCorrelationLoss(
            mse_weight=config['pearson_mse_weight'],
            corr_weight=config['pearson_corr_weight']
        )
        print("Using PearsonCorrelationLoss")
    elif config.get('use_enso_loss', False):
        criterion = ENSOCompositeLoss(
            alpha=config.get('alpha', 0.3),
            beta=config.get('beta', 0.2),
            gamma=config.get('gamma', 0.1)
        )
        print("Using ENSOCompositeLoss")
    else:
        criterion = config['loss_fn']
        print("Using MSE Loss (default or from config)")

    best_val_metric = -float('inf') if config['use_pearson_loss'] else float('inf')
    patience_counter = 0

    history = {
        'train_loss': [],
        'val_loss': [],
        'val_rmse': [],
        'val_corr': [],
        'lr': []
    }

    print(f"Starting 3D-CNN training for {config['epochs']} epochs...")

    for epoch in range(config['epochs']):
        model.train()
        train_loss = 0.0

        for X, y_reg, _ in train_loader:
            X, y_reg = X.to(device), y_reg.to(device)

            optimizer.zero_grad()
            predictions = model(X) # CNN3DModel directly returns prediction

            loss = criterion(predictions, y_reg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.get('max_grad_norm', 1.0))
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for X, y_reg, _ in val_loader:
                X, y_reg = X.to(device), y_reg.to(device)
                predictions = model(X)

                loss = criterion(predictions, y_reg)
                val_loss += loss.item()

                all_preds.append(predictions.cpu().numpy())
                all_targets.append(y_reg.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        val_preds = np.concatenate(all_preds).flatten()
        val_targets = np.concatenate(all_targets).flatten()

        val_rmse = np.sqrt(np.mean((val_preds - val_targets)**2))
        val_corr = np.corrcoef(val_preds, val_targets)[0, 1] if np.std(val_preds) > 0 and np.std(val_targets) > 0 else 0.0

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_rmse'].append(val_rmse)
        history['val_corr'].append(val_corr)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        current_val_metric = val_corr if config['use_pearson_loss'] else avg_val_loss
        scheduler.step(current_val_metric)

        save_checkpoint = False
        if config['use_pearson_loss']:
            if current_val_metric > best_val_metric:
                best_val_metric = current_val_metric
                patience_counter = 0
                save_checkpoint = True
            else:
                patience_counter += 1
        else:
            if current_val_metric < best_val_metric:
                best_val_metric = current_val_metric
                patience_counter = 0
                save_checkpoint = True
            else:
                patience_counter += 1

        if save_checkpoint:
            torch.save(model.state_dict(), 'best_cnn3d_model.pth')
            print(f"  ✓ Saved best model (Val {'Corr' if config['use_pearson_loss'] else 'Loss'}: {best_val_metric:.4f})")

        print(f'Epoch {epoch+1}/{config["epochs"]}: ' +
              f'Train Loss: {avg_train_loss:.4f}, ' +
              f'Val Loss: {avg_val_loss:.4f}, ' +
              f'Val RMSE: {val_rmse:.4f}, ' +
              f'Val Corr: {val_corr:.4f}, ' +
              f'LR: {optimizer.param_groups[0]["lr"]:.6f}')

        if patience_counter >= config['patience']:
            print(f'  Early stopping triggered at epoch {epoch+1}')
            break

    model.load_state_dict(torch.load('best_cnn3d_model.pth'))
    print("3D-CNN Training completed.")
    return model, history

print("3D-CNN training function `train_cnn3d_model` defined.")
