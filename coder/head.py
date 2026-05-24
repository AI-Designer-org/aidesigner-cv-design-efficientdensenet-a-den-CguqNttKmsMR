"""
DenseNeXt — Classification Head

Global AvgPool → LayerNorm → Linear.

Shape convention: (B, C, H, W) input → (B, num_classes) output.
"""

import torch
import torch.nn as nn

from layers import LayerNorm2d


class DenseNeXtHead(nn.Module):
    """Classification head for DenseNeXt.

    Architecture:
        LayerNorm (pre-pool normalization) →
        Global AvgPool (spatial reduction) →
        Linear (classification projection)

    Why LN before pooling?
        Normalizing features before the final linear layer ensures
        well-conditioned inputs to the classifier, improving convergence.

    Args:
        in_channels: C — number of input feature channels (post last block).
        num_classes: Number of output classes (set to 0 for backbone-only).
    """

    def __init__(self, in_channels: int, num_classes: int = 1000):
        super().__init__()
        self.norm = LayerNorm2d(in_channels)
        self.num_classes = num_classes
        if num_classes > 0:
            self.fc = nn.Linear(in_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) → (B, num_classes) or (B, C) if num_classes == 0."""
        B, C, H, W = x.shape                        # batch, channels, height, width

        x = self.norm(x)                             # (B, C, H, W)
        x = x.mean(dim=[2, 3])                       # (B, C)  — Global AvgPool
        if self.num_classes > 0:
            x = self.fc(x)                           # (B, num_classes)

        return x
