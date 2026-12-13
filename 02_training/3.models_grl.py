import torch
import torch.nn as nn
from torch.autograd import Function

class GradientReversalFunction(Function):
    """
    PyTorch autograd function for Gradient Reversal.
    Acts as an identity function during forward pass.
    Multiplies gradients by -lambda during backward pass.
    """
    @staticmethod
    def forward(ctx, x, lambda_val):
        ctx.lambda_val = lambda_val
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # Reverse the gradient by multiplying with negative lambda
        output = grad_output.neg() * ctx.lambda_val
        return output, None

class GradientReversalLayer(nn.Module):
    """
    Gradient Reversal Layer (GRL) module.
    This layer is used for adversarial domain classification tasks. It allows the
    feature extractor to learn domain-invariant representations by reversing the
    gradients coming from the domain classifier head during backpropagation.

    Args:
        lambda_val (float): Scaling factor for the reversed gradient. Default: 1.0
    """
    def __init__(self, lambda_val=1.0):
        super(GradientReversalLayer, self).__init__()
        self.lambda_val = lambda_val

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_val)

print("✓ GradientReversalLayer and autograd Function defined successfully.")