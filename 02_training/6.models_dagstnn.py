import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ------------------------------------------------------------------------------
# Gradient Reversal Layer (for adversarial domain adaptation)
# ------------------------------------------------------------------------------
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

def grad_reverse(x, alpha=1.0):
    return GradientReversal.apply(x, alpha)

# ------------------------------------------------------------------------------
# Adaptive Antisymmetric Graph Layer
# ------------------------------------------------------------------------------
class AdaptiveAntisymmetricGraph(nn.Module):
    def __init__(self, num_nodes, init_scale=0.01, use_softmax=False):
        super().__init__()
        self.num_nodes = num_nodes
        self.use_softmax = use_softmax
        self.M = nn.Parameter(init_scale * torch.randn(num_nodes, num_nodes))
        self.register_buffer('mask', torch.ones(num_nodes, num_nodes) - torch.eye(num_nodes))

    def forward(self):
        A = self.M - self.M.T
        A = A * self.mask
        if self.use_softmax:
            A = F.softmax(A, dim=1)
        return A

# ------------------------------------------------------------------------------
# Temporal Dilated Block with Graph Convolution
# ------------------------------------------------------------------------------
class DilatedGraphBlock(nn.Module):
    def __init__(self, num_nodes, in_channels, hidden_channels, dilation, kernel_size=3):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.dilation = dilation
        self.kernel_size = kernel_size
        padding = dilation * (kernel_size - 1) // 2

        self.graph_fc = nn.Linear(in_channels, hidden_channels)

        self.conv1 = nn.Conv1d(num_nodes * hidden_channels, num_nodes * hidden_channels, kernel_size=kernel_size, dilation=dilation, padding=padding, groups=num_nodes)
        self.conv2 = nn.Conv1d(num_nodes * hidden_channels, num_nodes * hidden_channels, kernel_size=kernel_size, dilation=dilation, padding=padding, groups=num_nodes)
        self.gate1 = nn.Conv1d(num_nodes * hidden_channels, num_nodes * hidden_channels, kernel_size=kernel_size, dilation=dilation, padding=padding, groups=num_nodes)
        self.gate2 = nn.Conv1d(num_nodes * hidden_channels, num_nodes * hidden_channels, kernel_size=kernel_size, dilation=dilation, padding=padding, groups=num_nodes)

        self.residual = nn.Conv1d(num_nodes * in_channels, num_nodes * hidden_channels, kernel_size=1) if in_channels != hidden_channels else nn.Identity()

    def forward(self, x, adj):
        b, t, n, c = x.shape
        x_graph = torch.einsum('btni,nm->btmi', x, adj)
        x_graph = self.graph_fc(x_graph)
        x_t = x_graph.permute(0, 2, 3, 1).reshape(b, n * self.hidden_channels, t)

        h1, g1 = self.conv1(x_t), self.gate1(x_t)
        h2, g2 = self.conv2(x_t), self.gate2(x_t)
        out = torch.tanh(h1) * torch.sigmoid(g1) + torch.tanh(h2) * torch.sigmoid(g2)

        out = out + self.residual(x_t)
        return out.view(b, n, self.hidden_channels, t).permute(0, 3, 1, 2)

# ------------------------------------------------------------------------------
# DA‑GSTNN Main Model
# ------------------------------------------------------------------------------
class DAGSTNN(nn.Module):
    def __init__(self, num_nodes, node_features, seq_length, pred_horizon, hidden_dim=64, num_blocks=4, dilation_base=2, kernel_size=3, use_domain_classifier=True, lambda_domain=0.1):
        super().__init__()
        self.num_nodes = num_nodes
        self.node_features = node_features
        self.seq_length = seq_length
        self.pred_horizon = pred_horizon
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.use_domain_classifier = use_domain_classifier
        self.lambda_domain = lambda_domain

        self.adj_layer = AdaptiveAntisymmetricGraph(num_nodes)
        self.input_embed = nn.Linear(node_features, hidden_dim)

        self.blocks = nn.ModuleList([DilatedGraphBlock(num_nodes, hidden_dim, hidden_dim, dilation_base**i, kernel_size) for i in range(num_blocks)])

        self.temporal_fc = nn.Sequential(nn.Linear(seq_length * hidden_dim, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, pred_horizon))

        if use_domain_classifier:
            self.domain_classifier = nn.Sequential(nn.Linear(num_nodes * hidden_dim, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 2))

    def forward(self, x, return_features=False):
        b, t, n, f = x.shape
        h = self.input_embed(x)
        adj = self.adj_layer()

        for block in self.blocks:
            h = block(h, adj)

        features_flat = h[:, -1, :, :].reshape(b, -1)
        h_mean = h.mean(dim=2)
        h_flat = h_mean.reshape(b, t * self.hidden_dim)
        pred = self.temporal_fc(h_flat)

        # Take only the last predicted step to match 1D targets
        pred = pred[:, -1]

        if return_features:
            return pred, features_flat
        else:
            return pred

    def domain_predict(self, features):
        return self.domain_classifier(features) if self.use_domain_classifier else None