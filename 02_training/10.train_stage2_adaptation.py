import torch
import torch.nn as nn
import numpy as np

def train_dagstnn(model, src_loader, tgt_loader, val_loader, config):
    device = config['training']['device']
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=config['training']['lr'],
                                  weight_decay=config['training']['weight_decay'])
    # Changed to CosineAnnealingWarmRestarts for better convergence
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2, eta_min=1e-6)

    # Losses
    if config['training']['use_pearson_loss']:
        criterion_reg = PearsonCorrelationLoss(
            mse_weight=config['training']['pearson_mse_weight'],
            corr_weight=config['training']['pearson_corr_weight']
        )
    else:
        criterion_reg = nn.MSELoss()
    criterion_domain = nn.CrossEntropyLoss()

    best_val_corr = -float('inf')
    patience_counter = 0

    history = {
        'train_loss': [],
        'val_loss': [],
        'val_rmse': [],
        'val_corr': [],
        'lr': []
    }

    # Helper for per‑node MMD
    def per_node_mmd_loss(src_feat, tgt_feat, num_nodes, hidden_dim, bandwidths):
        src = src_feat.view(-1, num_nodes, hidden_dim)
        tgt = tgt_feat.view(-1, num_nodes, hidden_dim)
        mmd_total = 0.0
        for node in range(num_nodes):
            x = src[:, node, :].detach().cpu().numpy()
            y = tgt[:, node, :].detach().cpu().numpy()
            # compute unbiased MMD%% (use same code as before)
            n = x.shape[0]
            m = y.shape[0]
            if n == 0 or m == 0:
                continue

            if 'compute_mmd' in globals():
                mmd = compute_mmd(x, y, bandwidths)
            else:
                mmd = 0.0

            mmd_total += mmd
        return torch.tensor(mmd_total / num_nodes, device=src_feat.device)

    for epoch in range(config['training']['epochs']):
        model.train()
        total_loss, total_reg_loss, total_mmd_loss, total_domain_loss = 0.0, 0.0, 0.0, 0.0

        src_iter = iter(src_loader)
        tgt_iter = iter(tgt_loader)

        for _ in range(min(len(src_loader), len(tgt_loader))):
            try:
                X_src, y_src_reg, _ = next(src_iter)
                X_tgt, _, _ = next(tgt_iter)
            except StopIteration:
                break

            X_src, y_src_reg, X_tgt = X_src.to(device), y_src_reg.to(device).flatten(), X_tgt.to(device)

            optimizer.zero_grad()
            pred_src, feat_src = model(X_src, return_features=True)
            _, feat_tgt = model(X_tgt, return_features=True)

            loss_reg = criterion_reg(pred_src, y_src_reg)

            loss_mmd = per_node_mmd_loss(feat_src.detach(), feat_tgt.detach(), config['model_params']['num_nodes'], config['model_params']['hidden_dim'], [0.5, 1.0, 2.0, 4.0])

            if config['model_params']['use_domain_classifier']:
                domain_labels_src = torch.zeros(feat_src.size(0), dtype=torch.long, device=device)
                domain_labels_tgt = torch.ones(feat_tgt.size(0), dtype=torch.long, device=device)
                logits_src = model.domain_predict(grad_reverse(feat_src, alpha=config['training']['domain_weight']))
                logits_tgt = model.domain_predict(grad_reverse(feat_tgt, alpha=config['training']['domain_weight']))
                loss_domain = (criterion_domain(logits_src, domain_labels_src) + criterion_domain(logits_tgt, domain_labels_tgt)) / 2
            else:
                loss_domain = torch.tensor(0.0, device=device)

            loss = loss_reg + config['training']['mmd_weight'] * loss_mmd + loss_domain
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['training']['max_grad_norm'])
            optimizer.step()

            total_loss += loss.item()
            total_reg_loss += loss_reg.item()
            total_mmd_loss += loss_mmd.item()
            total_domain_loss += loss_domain.item()

        model.eval()
        val_preds, val_targets, val_loss_sum = [], [], 0.0
        with torch.no_grad():
            for X, y_reg, _ in val_loader:
                X, y_reg = X.to(device), y_reg.to(device).flatten()
                pred = model(X)
                v_loss = F.mse_loss(pred, y_reg)
                val_loss_sum += v_loss.item()
                val_preds.append(pred.cpu().numpy())
                val_targets.append(y_reg.cpu().numpy())

        avg_train_loss = total_loss / len(src_loader)
        avg_val_loss = val_loss_sum / len(val_loader)
        val_preds, val_targets = np.concatenate(val_preds).flatten(), np.concatenate(val_targets).flatten()

        val_rmse = np.sqrt(np.mean((val_preds - val_targets)**2))
        val_corr = np.corrcoef(val_preds, val_targets)[0,1] if np.std(val_preds) > 0 and np.std(val_targets) > 0 else 0.0

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_rmse'].append(val_rmse)
        history['val_corr'].append(val_corr)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        scheduler.step(epoch) # Step the CosineAnnealingWarmRestarts scheduler

        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d} | Loss: {avg_train_loss:.4f} | Val RMSE: {val_rmse:.4f} Val Corr: {val_corr:.4f}")

        if val_corr > best_val_corr:
            best_val_corr = val_corr
            patience_counter = 0
            torch.save(model.state_dict(), 'best_dagstnn.pth')
        else:
            patience_counter += 1
            if patience_counter >= config['training']['patience']:
                print(f"Early stopping at epoch {epoch+1}"); break

    model.load_state_dict(torch.load('best_dagstnn.pth'))
    print("DA‑GSTNN training completed.")
    return model, history


class DAGSTNNEnsemble(nn.Module):
    def __init__(self, n_models, config):
        super().__init__()
        self.n_models = n_models
        self.config = config
        self.models = nn.ModuleList()
        self.weights = []
        self.histories = []

        for i in range(n_models):
            model = DAGSTNN(
                num_nodes=config['model_params']['num_nodes'],
                node_features=config['model_params']['node_features'],
                seq_length=config['model_params']['seq_length'],
                pred_horizon=config['model_params']['pred_horizon'],
                hidden_dim=config['model_params'].get('hidden_dim', 64),
                use_domain_classifier=config['model_params'].get('use_domain_classifier', True)
            )
            self.models.append(model)

    def train_ensemble(self, src_loader, tgt_loader, val_loader):
        start_time_total = time.time()
        self.weights = []
        self.histories = []
        device = self.config['training']['device']

        for i in range(self.n_models):
            print(f"\n--- Training Ensemble Member {i+1}/{self.n_models} ---")
            member_start_time = time.time()
            torch.manual_seed(self.config['training']['seed'] + i)

            model = self.models[i]
            trained_model, history = train_dagstnn(
                model,
                src_loader,
                tgt_loader,
                val_loader,
                self.config
            )
            self.histories.append(history)

            trained_model.eval()
            preds, targs = [], []
            with torch.no_grad():
                for X, y, _ in val_loader:
                    p = trained_model(X.to(device), return_features=False)
                    preds.append(p.cpu().numpy())
                    targs.append(y.numpy())

            val_preds = np.concatenate(preds).flatten()
            val_targs = np.concatenate(targs).flatten()
            corr = np.corrcoef(val_preds, val_targs)[0,1] if np.std(val_preds) > 0 else 0.0
            self.weights.append(max(0, corr))

            duration = time.time() - member_start_time
            final_lr = history['lr'][-1] if 'lr' in history else 'N/A'
            print(f"Member {i+1} trained in {duration:.2f}s. Val Corr: {corr:.4f}, Final LR: {final_lr}")

        total_w = sum(self.weights)
        if total_w > 0:
            self.weights = [w/total_w for w in self.weights]
        else:
            self.weights = [1.0/self.n_models] * self.n_models

        total_training_time = time.time() - start_time_total
        print(f"\nAGSTNN Ensemble training completed!")
        print(f"  Total training time: {total_training_time:.2f} seconds")
        self.evaluate_and_save(val_loader, total_training_time)

    def predict_with_uncertainty(self, X):
        self.eval()
        device = self.config['training']['device']
        all_preds = []
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(device) if isinstance(X, np.ndarray) else X.to(device)
            for model in self.models:
                p = model(X_tensor, return_features=False)
                all_preds.append(p.cpu().numpy())

        all_preds = np.array(all_preds)
        mean_pred = np.average(all_preds, axis=0, weights=self.weights)
        std_pred = np.std(all_preds, axis=0)
        return {'mean': mean_pred, 'std': std_pred, 'members': all_preds}

    def evaluate_and_save(self, val_loader, training_time):
        all_y, all_preds = [], []
        for X, y, _ in val_loader:
            res = self.predict_with_uncertainty(X)
            all_preds.append(res['mean'])
            all_y.append(y.numpy())

        preds = np.concatenate(all_preds).flatten()
        targets = np.concatenate(all_y).flatten()

        if 'cmip5_val' in globals() and 'sequenced_cmip5_target_times' in globals():
            cmip5_val_indices = cmip5_val.indices
            climatology_times_for_val = sequenced_cmip5_target_times[cmip5_val_indices]
            climatology_val_aligned = np.array([calculate_nino_climatology_from_labels(cmip5_nino_label).sel(month=pd.to_datetime(t).month).item() for t in climatology_times_for_val])
        else:
            print("Warning: Climatology for validation metrics not fully aligned. ACCS/RMSSS might be NaN.")
            climatology_val_aligned = None

        metrics = calculate_skill_metrics(preds, targets, target_climatology_aligned=climatology_val_aligned)

        predicted_phases = classify_enso_phase_numeric(preds)
        true_phases = classify_enso_phase_numeric(targets)
        phase_labels = ['La Ni%%a', 'Neutral', 'El Ni%%o']

        precision_per_phase = precision_score(true_phases, predicted_phases, labels=[0, 1, 2], average=None, zero_division=0)
        recall_per_phase = recall_score(true_phases, predicted_phases, labels=[0, 1, 2], average=None, zero_division=0)
        overall_precision = precision_score(true_phases, predicted_phases, average='macro', zero_division=0)
        overall_recall = recall_score(true_phases, predicted_phases, average='macro', zero_division=0)

        print("\n" + "="*70)
        print("AGSTNN ENSEMBLE TRAINING RESULTS SUMMARY")
        print("="*70)
        for k, v in metrics.items():
            if k not in ['Overall Precision', 'Overall Recall']:
                print(f"  {k}: {v:.4f}")

        print("\n--- Precision and Recall per ENSO Phase ---")
        for i, label in enumerate(phase_labels):
            print(f"  {label:<8}: Precision = {precision_per_phase[i]:.4f}, Recall = {recall_per_phase[i]:.4f}")

        print("\n--- Overall (Macro Average) Precision and Recall ---")
        print(f"  Overall Precision: {overall_precision:.4f}")
        print(f"  Overall Recall:    {overall_recall:.4f}")


        save_path = 'agstnn_ensemble_8models_100epochs.pth'
        torch.save(self.state_dict(), save_path)

        results_dict = {
            'predictions': preds,
            'targets': targets,
            'metrics': metrics,
            'config': self.config,
            'training_time': training_time,
            'overall_precision': overall_precision,
            'overall_recall': overall_recall,
            'precision_per_phase': precision_per_phase,
            'recall_per_phase': recall_per_phase
        }
        np.save('agstnn_results.npy', results_dict)
        print(f"\n✓ Saved: {save_path}, agstnn_results.npy")