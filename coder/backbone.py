"""
DenseNeXt — Backbone Components

Contains the core architectural building blocks:

- BaseOperator (ABC)           — Abstract base for the novel ABDL operator
- DenseNeXtLayer (ABDL)        — Adaptive-Bottleneck Dense Layer (the novel operator)
- DenseCSPBlock                — Cross-Stage Partial Dense Block with gradient checkpointing
- DenseNeXtStem                — Two-layer stride-2 conv stem
- Transition                   — Compression transition between blocks

Shape convention: (B, C, H, W) throughout (batch, channels, height, width).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from abc import ABC, abstractmethod
from typing import Optional

from layers import LayerNorm2d, SEBlock, DropPath


# ---------------------------------------------------------------------------
# Abstract Base Class for the novel operator
# ---------------------------------------------------------------------------

class BaseOperator(ABC, nn.Module):
    """Base class for the novel Adaptive-Bottleneck Dense Layer (ABDL).

    Subclasses must implement forward(x) where:
        Input:  (B, C_in, H, W)
        Output: (B, C_out, H, W) where C_out = C_in + growth_rate
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C_in, H, W) → (B, C_in + growth_rate, H, W) (dense concat)"""
        pass


# ---------------------------------------------------------------------------
# Adaptive-Bottleneck Dense Layer (ABDL) — the novel operator
# ---------------------------------------------------------------------------

class DenseNeXtLayer(BaseOperator):
    """Adaptive-Bottleneck Dense Layer (ABDL).

    The central innovation of DenseNeXt.  Unlike the original DenseNet where
    the 3×3 conv operates on 4·k·C_in channels (cost scaling with C_in),
    this layer uses a FIXED bottleneck dimension B that is decoupled from
    the input channel count C_in.  The depthwise 3×3 conv always operates
    at exactly B channels, making spatial mixing cost constant per layer.

    Architecture:
        LN → GELU → Conv1×1 (C_in → B) → GELU → DWConv3×3 (B → B) →
        GELU → SE(B, r) → Conv1×1 (B → k) → LN → [Stochastic Depth] →
        Concat(residual, output)

    Args:
        in_channels: C_in — number of input channels.
        growth_rate: k — number of channels appended by this layer.
        bottleneck_channels: B — fixed intermediate dimension.
        se_ratio: SE reduction ratio (default 4).
        drop_rate: Stochastic depth probability (0 = no dropout).
    """

    def __init__(
        self,
        in_channels: int,
        growth_rate: int,
        bottleneck_channels: int,
        se_ratio: int = 4,
        drop_rate: float = 0.0,
    ):
        super().__init__()
        self.growth_rate = growth_rate
        self.drop_rate = drop_rate
        k = growth_rate
        B = bottleneck_channels

        # Pre-activation norm
        self.norm = LayerNorm2d(in_channels)

        # 1. Bottleneck expansion: C_in → B
        self.bottleneck = nn.Conv2d(
            in_channels, B, kernel_size=1, bias=False
        )

        # 2. Depthwise spatial mixing: B → B at fixed cost (independent of C_in!)
        self.dwconv = nn.Conv2d(
            B, B, kernel_size=3, padding=1, groups=B, bias=False
        )

        # 3. Channel attention on bottleneck features
        # se_ratio=0 means no SE block (identity pass-through)
        if se_ratio > 0:
            self.se = SEBlock(B, r=se_ratio)
        else:
            self.se = nn.Identity()

        # 4. Projection: B → k
        self.proj = nn.Conv2d(
            B, k, kernel_size=1, bias=False
        )

        # 5. Post-projection LN: stabilizes concatenated feature distribution
        self.out_norm = LayerNorm2d(k)

        # 6. Stochastic depth (applied before concat, per-sample)
        self.drop_path = DropPath(drop_rate)

        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C_in, H, W) → (B, C_in + k, H, W) via dense concat.

        Args:
            x: (B, C_in, H, W) — input hidden states.

        Returns:
            (B, C_in + k, H, W) — dense-concatenated output, residual
            appended (not added!) as additional channels.

        Shape invariants:
            - Batch B >= 1; C_in matches config
            - H, W preserved (no spatial downsampling in this layer)
            - dtype in {float32, bfloat16}; float16 not recommended for SE sigmoid
        """
        B, C_in, H, W = x.shape                     # batch, channels, height, width

        # Pre-activation
        residual = self.norm(x)                      # (B, C_in, H, W)
        out = self.gelu(residual)                    # (B, C_in, H, W)

        # 1. Bottleneck: C_in → B
        out = self.bottleneck(out)                   # (B, B, H, W)
        out = self.gelu(out)                         # (B, B, H, W)

        # 2. Depthwise spatial mixing — O(9·B·H·W), independent of C_in!
        out = self.dwconv(out)                       # (B, B, H, W)
        out = self.gelu(out)                         # (B, B, H, W)

        # 3. Channel attention
        out = self.se(out)                           # (B, B, H, W)

        # 4. Project to growth rate: B → k
        out = self.proj(out)                         # (B, k, H, W)

        # 5. Post-projection norm
        out = self.out_norm(out)                     # (B, k, H, W)

        # 6. Stochastic depth (training only)
        out = self.drop_path(out)                    # (B, k, H, W)

        # Training-time NaN guard
        if self.training:
            assert not torch.isnan(out).any(), f"NaN in {self.__class__.__name__} output"

        # Dense connection: concatenate along channel dim
        return torch.cat([x, out], dim=1)            # (B, C_in + k, H, W)


# ---------------------------------------------------------------------------
# Cross-Stage Partial (CSP) Dense Block
# ---------------------------------------------------------------------------

class DenseCSPBlock(nn.Module):
    """Cross-Stage Partial Dense Block.

    Splits the input along the channel dimension:
      - dense_part (csp_ratio × C_in) → L× DenseNeXtLayer → dense_out
      - skip_part ((1-csp_ratio) × C_in) → identity

    Output = concat(dense_out, skip_part) → (B, C_in + L*k, H, W)

    This halves the effective channel growth per block, reduces per-layer
    compute by ~50%, and preserves gradient flow through the skip path.

    Gradient checkpointing is supported via the `use_checkpoint` flag.

    Args:
        in_channels: C_in — input channels.
        growth_rate: k — growth rate per dense layer.
        num_layers: L — number of dense layers in this block.
        bottleneck_channels: B — fixed bottleneck dim for all layers.
        se_ratio: SE reduction ratio (default 4).
        csp_ratio: Fraction of channels fed into dense layers (default 0.5).
        drop_rate: Max stochastic depth probability (linearly decayed).
    """

    def __init__(
        self,
        in_channels: int,
        growth_rate: int,
        num_layers: int,
        bottleneck_channels: int,
        se_ratio: int = 4,
        csp_ratio: float = 0.5,
        drop_rate: float = 0.0,
    ):
        super().__init__()
        assert 0.0 < csp_ratio <= 1.0, f"csp_ratio must be in (0, 1], got {csp_ratio}"

        self.csp_ratio = csp_ratio
        split = int(in_channels * csp_ratio)
        self.dense_in_channels = max(split, 1)
        self.skip_in_channels = in_channels - self.dense_in_channels

        # Build dense layers — each operates on the CSP-split input channels
        self.layers = nn.ModuleList()
        cin = self.dense_in_channels
        for i in range(num_layers):
            # Linear decay of stochastic depth across layers within this block
            sd_rate = drop_rate * (i / max(num_layers - 1, 1)) if drop_rate > 0 else 0.0
            self.layers.append(
                DenseNeXtLayer(
                    in_channels=cin,
                    growth_rate=growth_rate,
                    bottleneck_channels=bottleneck_channels,
                    se_ratio=se_ratio,
                    drop_rate=sd_rate,
                )
            )
            cin += growth_rate  # each layer appends k channels

        self.out_channels = self.skip_in_channels + self.dense_in_channels + num_layers * growth_rate

    def _forward_layers(self, dense_part: torch.Tensor) -> torch.Tensor:
        """Run all dense layers sequentially."""
        for layer in self.layers:
            dense_part = layer(dense_part)           # (B, cin+k, H, W) → ...
        return dense_part

    def forward(
        self,
        x: torch.Tensor,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        """x: (B, C_in, H, W) → (B, C_out, H, W) where C_out = C_in + L*k.

        Args:
            x: (B, C_in, H, W) — input tensor.
            use_checkpoint: If True, use gradient checkpointing for each
                            dense layer to reduce memory during training.

        Returns:
            (B, C_in + L*k, H, W) — concatenation of dense output and skip path.

        Shape invariants:
            - Batch B >= 1
            - H, W preserved (no spatial downsampling in this block)
            - C_out = C_in + L*k regardless of csp_ratio value
            - dtype in {float32, bfloat16}
        """
        B, C_in, H, W = x.shape                     # batch, channels, height, width

        # Split along channel dimension
        dense_part = x[:, :self.dense_in_channels, :, :]  # (B, C_in*r, H, W)
        skip_part = x[:, self.dense_in_channels:, :, :]   # (B, C_in*(1-r), H, W)

        # Process dense path with optional gradient checkpointing
        if use_checkpoint and self.training:
            dense_part = checkpoint(
                self._forward_layers, dense_part, use_reentrant=False
            )
        else:
            dense_part = self._forward_layers(dense_part)

        # Concat: dense output + untouched skip
        out = torch.cat([dense_part, skip_part], dim=1)  # (B, C_in + L*k, H, W)

        return out


# ---------------------------------------------------------------------------
# Stem — Two-layer stride-2 conv
# ---------------------------------------------------------------------------

class DenseNeXtStem(nn.Module):
    """Two-layer stride-2 conv stem with pre-activation.

    Input:  (B, 3, 224, 224)
    Output: (B, stem_channels, 56, 56)

    Uses two 3×3 stride-2 convs (224→112→56) for gentler downsampling
    than a single patchify stem.  All norms are LayerNorm (no BatchNorm).
    """

    def __init__(self, stem_channels: int = 64):
        super().__init__()
        c1 = max(32, stem_channels // 2)
        self.conv1 = nn.Conv2d(
            3, c1, kernel_size=3, stride=2, padding=1, bias=False
        )
        self.norm1 = LayerNorm2d(c1)
        self.conv2 = nn.Conv2d(
            c1, stem_channels, kernel_size=3, stride=2, padding=1, bias=False
        )
        self.norm2 = LayerNorm2d(stem_channels)
        self.gelu = nn.GELU()
        self.out_channels = stem_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, 224, 224) → (B, stem_channels, 56, 56)."""
        B, C, H, W = x.shape                        # batch, 3, 224, 224

        x = self.conv1(x)                            # (B, c1, 112, 112)
        x = self.norm1(x)                            # (B, c1, 112, 112)
        x = self.gelu(x)                             # (B, c1, 112, 112)

        x = self.conv2(x)                            # (B, stem_channels, 56, 56)
        x = self.norm2(x)                            # (B, stem_channels, 56, 56)
        x = self.gelu(x)                             # (B, stem_channels, 56, 56)

        return x


# ---------------------------------------------------------------------------
# Transition Block — Compression + Downsampling
# ---------------------------------------------------------------------------

class Transition(nn.Module):
    """Compression transition between dense blocks.

    LN → GELU → Conv1×1 (compression) → GELU → AvgPool2×2 (stride 2)

    Halves spatial resolution (H×W → H/2 × W/2) and compresses
    channels by the configured compression factor.

    Args:
        in_channels: C_in — input channels.
        out_channels: C_out — output channels after compression.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.norm = LayerNorm2d(in_channels)
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False
        )
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C_in, H, W) → (B, C_out, H/2, W/2).

        Args:
            x: (B, C_in, H, W) — input features before compression.

        Returns:
            (B, C_out, H/2, W/2) — compressed and downsampled features.

        Shape invariants:
            - Spatial dims halved via AvgPool2d(k=2, s=2)
            - Channels reduced from C_in to C_out via 1x1 conv
            - dtype in {float32, bfloat16}
        """
        B, C_in, H, W = x.shape                     # batch, channels, height, width

        x = self.norm(x)                             # (B, C_in, H, W)
        x = self.gelu(x)                             # (B, C_in, H, W)
        x = self.conv(x)                             # (B, C_out, H, W)
        x = self.gelu(x)                             # (B, C_out, H, W)
        x = F.avg_pool2d(x, kernel_size=2, stride=2) # (B, C_out, H/2, W/2)

        return x
