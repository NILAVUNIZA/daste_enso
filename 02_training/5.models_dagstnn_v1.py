import torch
import torch.nn as nn
import torch.nn.functional as F

class DilatedInceptionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(DilatedInceptionBlock, self).__init__()
        self.dilations = [1, 2, 4, 8]
        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=(1, kernel_size),
                      dilation=(1, d), padding=(0, (kernel_size - 1) * d // 2))
            for d in self.dilations
        ])
        self.gate = nn.Conv2d(in_channels, out_channels, kernel_size=(1, kernel_size), padding=(0, kernel_size // 2))

    def forward(self, x):
        # x shape: (batch, channels, nodes, seq_len)
        outputs = [conv(x) for conv in self.convs]
        x_merged = torch.cat(outputs, dim=1)
        gate = torch.sigmoid(self.gate(x))
        return x_merged * gate

class DA_GSTNN(nn.Module):
    def __init__(self, num_nodes, node_features, seq_length, pred_horizon, hidden_dim=32):
        super(DA_GSTNN, self).__init__()
        self.num_nodes = num_nodes
        self.seq_length = seq_length

        self.embedding = nn.Linear(node_features, hidden_dim)

        # Temporal blocks
        self.temporal_blocks = nn.ModuleList([
            DilatedInceptionBlock(hidden_dim, hidden_dim) for _ in range(4)
        ])

        # Adaptive Antisymmetric Graph Layer (simplified representation)
        self.node_embeddings = nn.Parameter(torch.randn(num_nodes, 10))
        self.graph_conv = nn.Linear(hidden_dim, hidden_dim)

        # Output Regressor
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_dim * num_nodes, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

        # Domain Classifier Head
        self.grl = GradientReversalLayer(lambda_val=1.0)
        self.domain_classifier = nn.Sequential(
            nn.Linear(hidden_dim * num_nodes, 64),
            nn.ReLU(),
            nn.Linear(64, 2) # Binary classification: CMIP5 vs GODAS
        )

    def forward(self, x):
        # x shape: (batch, seq_len, nodes, features)
        b, t, n, f = x.shape

        # Embedding
        x = self.embedding(x).transpose(1, 3) # (b, hidden, n, t)

        # Temporal processing
        for block in self.temporal_blocks:
            residual = x
            x = block(x)
            x = F.relu(x + residual)

        # Global features for penultimate layer
        features = x.mean(dim=-1) # (b, hidden, n)
        flat_features = features.view(b, -1)

        # Regression task
        prediction = self.regressor(flat_features).squeeze(-1)

        # Domain classification task (adversarial)
        domain_feat = self.grl(flat_features)
        domain_prediction = self.domain_classifier(domain_feat)

        return {
            'prediction': prediction,
            'domain_prediction': domain_prediction,
            'features': flat_features
        }

# Instantiate model from global configuration
device = TRAINING_CONFIG['device']
dagstnn_model = DA_GSTNN(
    num_nodes=TRAINING_CONFIG['model_params']['num_nodes'],
    node_features=TRAINING_CONFIG['model_params']['node_features'],
    seq_length=TRAINING_CONFIG['model_params']['seq_length'],
    pred_horizon=TRAINING_CONFIG['model_params']['pred_horizon']
).to(device)

print(f"DA-GSTNN model instantiated and moved to {device}.")
total_params = sum(p.numel() for p in dagstnn_model.parameters() if p.requires_grad)
print(f"Total trainable parameters: {total_params:,}")