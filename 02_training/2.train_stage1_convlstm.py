final_preds_ensemble, targets_ensemble, ensemble_metrics, individual_metrics, _, _, _, _, trained_ensemble, mu, sd = run_ensemble_pipeline(
    cmip5_input_decoded=cmip5_input_decoded,
    godas_input_decoded=godas_input_decoded,
    soda_input_decoded=soda_input_decoded,
    cmip5_nino_label=cmip5_nino_label,
    godas_nino_label=godas_nino_label,
    soda_nino_label=soda_nino_label,
    tropical_pacific_bounds=tropical_pacific_bounds,
    n_members=10,
    epochs=100
)