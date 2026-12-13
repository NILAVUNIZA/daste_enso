import torch
import torch.nn as nn

class MultiScaleMMDLoss(nn.Module):
    """
    Computes the Maximum Mean Discrepancy (MMD) between two distributions
    using a multi-scale RBF kernel.
    """
    def __init__(self, bandwidths=[0.5, 1.0, 2.0, 4.0]):
        super(MultiScaleMMDLoss, self).__init__()
        self.bandwidths = bandwidths

    def compute_kernel(self, dist_matrix, sigma):
        """Helper method to calculate the RBF kernel matrix."""
        gamma = 1.0 / (2.0 * sigma**2)
        return torch.exp(-gamma * dist_matrix)

    def forward(self, x, y):
        """
        Args:
            x: Source features (batch_size, feature_dim)
            y: Target features (batch_size, feature_dim)
        Returns:
            mmd2: The averaged MMD^2 value across scales.
        """
        n = x.size(0)
        m = y.size(0)

        # Compute squared Euclidean distances
        # (x-y)^2 = x^2 + y^2 - 2xy
        x_sq = torch.sum(x**2, dim=1).view(-1, 1)
        y_sq = torch.sum(y**2, dim=1).view(-1, 1)

        dist_xx = x_sq + x_sq.t() - 2 * torch.mm(x, x.t())
        dist_yy = y_sq + y_sq.t() - 2 * torch.mm(y, y.t())
        dist_xy = x_sq + y_sq.t() - 2 * torch.mm(x, y.t())

        mmd2_total = 0.0
        for sigma in self.bandwidths:
            k_xx = self.compute_kernel(dist_xx, sigma)
            k_yy = self.compute_kernel(dist_yy, sigma)
            k_xy = self.compute_kernel(dist_xy, sigma)

            # Unbiased estimator formula: E[k(x,x')] + E[k(y,y')] - 2E[k(x,y)]
            # Subtracting self-distances (diagonal) for k_xx and k_yy
            term_xx = (torch.sum(k_xx) - torch.sum(torch.diag(k_xx))) / (n * (n - 1))
            term_yy = (torch.sum(k_yy) - torch.sum(torch.diag(k_yy))) / (m * (m - 1))
            term_xy = torch.sum(k_xy) / (n * m)

            mmd2_total += (term_xx + term_yy - 2 * term_xy)

        return mmd2_total / len(self.bandwidths)

print("✓ MultiScaleMMDLoss class implemented with bandwidths: ", [0.5, 1.0, 2.0, 4.0])
