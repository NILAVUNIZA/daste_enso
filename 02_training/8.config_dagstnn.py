DA_GSTNN_CONFIG = {
    'model_params': {
        'num_nodes': 33,
        'node_features': 2,          # SST and T300
        'seq_length': 12,
        'pred_horizon': 3,
        'hidden_dim': 128,           # Increased capacity for high accuracy

        # NOTE: this entry is never read. DAGSTNNEnsemble.__init__ does
        # not pass num_blocks to DAGSTNN, so the class default of 4
        # applies to every trained member. The paper's "four dilated
        # blocks" describes the models that were actually trained.
        'num_blocks': 10,            # dead value, retained as it ran

        'num_blocks': 10,             # Deeper network
        'dilation_base': 2,
        'kernel_size': 3,
        'use_domain_classifier': True,
        'lambda_domain': 0.05        # Reduced domain lambda
    },
    'training': {
        'epochs': 100,
        'lr': 8e-4,                  # Tuned LR
        'weight_decay': 1e-5,        # Relaxed regularization to fit better
        'batch_size': 32,
        'patience': 30,
        'max_grad_norm': 2.0,        # Allow larger gradient steps
        'mmd_weight': 0.005,         # Heavily reduced to focus on forecasting
        'domain_weight': 0.05,       # Heavily reduced to focus on forecasting
        'use_pearson_loss': True,
        'pearson_mse_weight': 1.0,
        'pearson_corr_weight': 2.0,  # Strongly force correlation maximization
        'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        'seed': 42
    }
}

print("Aggressively tuned DA-GSTNN configuration for >0.85 Correlation and ~0.1 RMSE.")