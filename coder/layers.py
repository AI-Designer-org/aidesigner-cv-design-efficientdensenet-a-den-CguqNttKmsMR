"""
DenseNeXt — Layer Components

LayerNorm2d, SEBlock, and DropPath (Stochastic Depth).

All modules are bf16/fp16 safe and torch.compile compatible.
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# LayerNorm2d (ConvNeXt-style channel-wise LN for 4D tensors)
# ---------------------------------------------------------------------------

class LayerNorm2d(nn.Module):
    """LayerNorm over the channel dimension for 4D (B, C, H, W) tensors.

    Unlike BatchNorm2d, this is batch-independent — no sync overhead,
    no running statistics, stable at any batch size.

    Args:
        num_channels: Number of input channels (C).
        eps: Small constant for numerical stability.
    """

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))   # (C,)
        self.bias = nn.Parameter(torch.zeros(num_channels))     # (C,)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) → (B, C, H, W) same shape.

        Shape invariants:
            - Batch B >= 1; C arbitrary
            - dtype in {float32, bfloat16, float16}; LayerNorm numerically
              stable in all three
        """
        # Compute mean and variance along channel dim
        mean = x.mean(dim=1, keepdim=True)           # (B, 1, H, W)
        var = x.var(dim=1, keepdim=True, unbiased=False)  # (B, 1, H, W)
        x = (x - mean) * torch.rsqrt(var + self.eps) # (B, C, H, W)
        return self.weight[:, None, None] * x + self.bias[:, None, None]  # (B, C, H, W)


# ---------------------------------------------------------------------------
# Squeeze-and-Excitation Block
# ---------------------------------------------------------------------------

class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention.

    Global AvgPool → FC(↓r) → GELU → FC(↑) → Sigmoid → Scale

    Args:
        channels: Number of input/output channels (C).
        r: Reduction ratio (default 4). Higher r = fewer gating params.
    """

    def __init__(self, channels: int, r: int = 4):
        super().__init__()
        reduced = max(channels // r, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),              # (B, C, 1, 1)
            nn.Flatten(),                          # (B, C)
            nn.Linear(channels, reduced, bias=False),  # (B, C/r)
            nn.GELU(),                             # (B, C/r)
            nn.Linear(reduced, channels, bias=False),  # (B, C)
            nn.Sigmoid(),                          # (B, C)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) → (B, C, H, W) same shape, channel-gated.

        Shape invariants:
            - No spatial or channel dimension changes
            - dtype in {float32, bfloat16}; float16 may underflow in sigmoid
        """
        B, C = x.shape[:2]
        scale = self.fc(x).view(B, C, 1, 1)       # (B, C, 1, 1) — broadcastable
        return x * scale                           # (B, C, H, W)


# ---------------------------------------------------------------------------
# DropPath (Stochastic Depth)
# ---------------------------------------------------------------------------

def drop_path(
    x: torch.Tensor,
    drop_prob: float = 0.0,
    training: bool = True,
) -> torch.Tensor:
    """Drop paths (Stochastic Depth) per sample.

    Each sample in the batch independently keeps or drops its entire
    residual branch.  Drops are scaled by 1/(1-p) at training time
    (inverted dropout) so the expected output magnitude is preserved.

    Args:
        x: Input tensor of any shape.  First dim is batch.
        drop_prob: Probability of dropping a path.  0 = no dropout.
        training: If False, this is a no-op.

    Returns:
        Tensor of the same shape as x.
    """
    if drop_prob == 0.0 or not training:
        return x

    keep_prob = 1.0 - drop_prob
    # Shape: (B, 1, 1, 1, ...) — broadcastable to x
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(
        shape, dtype=x.dtype, device=x.device
    )
    random_tensor.floor_()  # binarize: 1 = keep, 0 = drop
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    """DropPath — Stochastic Depth as an nn.Module.

    Args:
        drop_prob: Probability of dropping a path (0 = no dropout).
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)
