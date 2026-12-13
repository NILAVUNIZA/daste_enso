print("="*70)
print("STAGE III — CORRECTED PROTOCOL")
print("  meta-learner fitted on 353 TRAIN months")
print("  evaluated ONCE on 89 TEST months")
print("="*70)

# ---- 4-channel ConvLSTM input (as in your cell 153) -----------------
raw_features_gd, *_ = get_data_for_training(
    godas_input_decoded, godas_nino_label, tropical_pacific_bounds)
X_gd_norm = (raw_features_gd - mu) / sd

def build_meta_features(indices):
    """30-column meta-feature matrix for any set of GODAS indices."""
    conv = []
    with torch.no_grad():
        for m in trained_ensemble:
            m.eval().to(device)
            pm = []
            for idx in indices:
                w = torch.FloatTensor(X_gd_norm[idx:idx+12]).unsqueeze(0).to(device)
                pm.append(m(w).cpu().numpy().flatten())
            conv.append(np.concatenate(pm))
    X_conv = np.array(conv).T

    X_dag = dagstnn_ensemble.predict_with_uncertainty(
        X_godas_graph_nodes_n[indices])['members'].T

    X_cnn = trained_cnn3d_ensemble.predict(
        X_godas_spatial_n[indices], return_uncertainty=True)['ensemble_members'].T

    return np.column_stack([X_conv, X_dag, X_cnn])

# ---- build train and test meta-features separately ------------------
if ck('F_train.npy') and ck('F_test.npy'):
    F_train, F_test = ld_n('F_train.npy'), ld_n('F_test.npy')
else:
    print("\nBuilding meta-features on TRAIN split (353)...")
    F_train = build_meta_features(train_idx)
    print("Building meta-features on TEST split (89)...")
    F_test  = build_meta_features(test_idx)
    sv_n(F_train, 'F_train.npy'); sv_n(F_test, 'F_test.npy')

y_train = y_godas_spatial_reg[train_idx]
y_test  = y_godas_spatial_reg[test_idx]
print(f"\nF_train {F_train.shape}   F_test {F_test.shape}")
assert F_train.shape == (353, 30) and F_test.shape == (89, 30)

# ---- RidgeCV linear baseline, fitted on TRAIN only ------------------
arch_mean = lambda F: np.column_stack(
    [F[:, 0:10].mean(1), F[:, 10:20].mean(1), F[:, 20:30].mean(1)])

ridge = RidgeCV(alphas=[1e-3, 1e-2, 1e-1, 1, 10.0])
ridge.fit(arch_mean(F_train), y_train)
ridge_test_pred = ridge.predict(arch_mean(F_test))
r_ridge = np.corrcoef(ridge_test_pred, y_test)[0, 1]
print(f"\nRidgeCV coefficients  : {np.round(ridge.coef_, 4)}")
print(f"RidgeCV r (held-out)  : {r_ridge:.4f}")

# ---- BaggingRegressor of GBRs, fitted on TRAIN only -----------------
base_gbr = GradientBoostingRegressor(
    n_estimators=200, learning_rate=0.05, max_depth=4,
    subsample=0.8, random_state=SEED)
meta = BaggingRegressor(estimator=base_gbr, n_estimators=10,
                        max_samples=1.0, random_state=SEED, n_jobs=-1)
meta.fit(F_train, y_train)

train_pred = meta.predict(F_train)   # in-sample, diagnostic only
test_pred  = meta.predict(F_test)    # THE reportable prediction

# ---- 5-fold out-of-fold on TRAIN (reviewer: nested validation) ------
oof = np.zeros_like(y_train, dtype=float)
for tr, va in KFold(5, shuffle=True, random_state=SEED).split(F_train):
    mk = BaggingRegressor(
        estimator=GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4,
            subsample=0.8, random_state=SEED),
        n_estimators=10, max_samples=1.0, random_state=SEED, n_jobs=-1)
    mk.fit(F_train[tr], y_train[tr])
    oof[va] = mk.predict(F_train[va])

r_in   = np.corrcoef(train_pred, y_train)[0, 1]
r_oof  = np.corrcoef(oof,        y_train)[0, 1]
r_test = np.corrcoef(test_pred,  y_test )[0, 1]

print("\n" + "="*60)
print(f"  r in-sample (train) : {r_in:.4f}   inflated, never report")
print(f"  r out-of-fold       : {r_oof:.4f}")
print(f"  r HELD-OUT TEST     : {r_test:.4f}   <<< REPORT THIS")
print(f"  overfitting gap     : {r_in - r_test:.4f}")
print("="*60)

# ---- full metrics on the held-out test set --------------------------
clim = calculate_nino_climatology_from_labels(godas_nino_label)
dates = pd.date_range('1980-01-01',
                      periods=len(y_godas_spatial_reg) + 14, freq='MS')[14:]
aligned_clim = np.array([clim.sel(month=pd.to_datetime(t).month,
                                 method='nearest').item()
                         for t in dates[test_idx]])

final_metrics = calculate_skill_metrics(
    test_pred, y_test, target_climatology_aligned=aligned_clim)
print("\nHeld-out metrics:", final_metrics)

pred_ph = classify_enso_phase_numeric(test_pred)
true_ph = classify_enso_phase_numeric(y_test)
print("Macro F1:", round(f1_score(true_ph, pred_ph,
                                  average='macro', zero_division=0), 4))
print("Recall (LN,Ne,EN):", np.round(recall_score(
    true_ph, pred_ph, labels=[0,1,2], average=None, zero_division=0), 4))

# ---- block bootstrap CI (reviewer comment 4) ------------------------
rng = np.random.default_rng(SEED)
def boot_ci(pred, obs, block=6, n_boot=2000):
    n = len(obs); nb = int(np.ceil(n/block)); out = []
    for _ in range(n_boot):
        st = rng.integers(0, max(1, n-block), nb)
        ix = np.concatenate([np.arange(s, min(s+block, n)) for s in st])[:n]
        if len(np.unique(obs[ix])) > 1:
            out.append(np.corrcoef(pred[ix], obs[ix])[0, 1])
    return np.percentile(out, [2.5, 97.5])

lo, hi = boot_ci(test_pred, y_test)
print(f"\nr = {r_test:.4f}   95% block-bootstrap CI [{lo:.4f}, {hi:.4f}]")

def eff_n(x, y):
    n = len(x)
    rx = np.corrcoef(x[:-1], x[1:])[0,1]; ry = np.corrcoef(y[:-1], y[1:])[0,1]
    return n * (1-rx*ry) / (1+rx*ry)
ne = eff_n(test_pred, y_test)
t  = r_test*np.sqrt(max(ne-2,1)/max(1-r_test**2,1e-12))
p  = 2*(1-stats.t.cdf(abs(t), df=max(ne-2,1)))
print(f"Effective n = {ne:.1f} of {len(y_test)}   p = {p:.2e}")

# ---- save everything -------------------------------------------------
sv_n(test_pred, 'test_predictions.npy')
sv_n(y_test,    'test_targets.npy')
sv_j(meta,  'meta_model.joblib')
sv_j(ridge, 'ridge_model.joblib')

final_meta_preds = test_pred     # name used by your later plotting cells

results = {'r_test': float(r_test), 'r_oof': float(r_oof),
           'r_in_sample': float(r_in), 'r_ridge': float(r_ridge),
           'overfit_gap': float(r_in-r_test),
           'ci_low': float(lo), 'ci_high': float(hi),
           'eff_n': float(ne), 'p_value': float(p),
           'n_train': int(len(train_idx)), 'n_test': int(len(test_idx)),
           'seed': SEED, 'timestamp': str(datetime.datetime.now())}
results.update({k: float(v) for k, v in final_metrics.items()
                if isinstance(v, (int, float, np.floating))})
json.dump(results, open(CKPT/'FINAL_RESULTS.json','w'), indent=2)
print("\n" + json.dumps(results, indent=2))
