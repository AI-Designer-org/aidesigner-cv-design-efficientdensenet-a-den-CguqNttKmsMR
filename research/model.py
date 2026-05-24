"""
DenseNeXt — Fast Dense Networks with Adaptive-Bottleneck Dense Layers

Reference: research.md (accompanying research document)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

__all__ = [
    "densenext_t",
    "densenext_s",
    "densenext_b",
    "DenseNeXt",
]


# ---------------------------------------------------------------------------
# Utility: LayerNorm for 4D tensors (ConvNeXt-style)
# ---------------------------------------------------------------------------

class LayerNorm2d(nn.Module):
    """LayerNorm over channel dimension for 4D (N, C, H, W) tensors."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(dim=1, keepdim=True)
        s = (x - u).pow(2).mean(dim=1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


# ---------------------------------------------------------------------------
# Squeeze-and-Excitation
# ---------------------------------------------------------------------------

class SEBlock(nn.Module):
    """Squeeze-and-Excitation with channel reduction ratio r."""

    def __init__(self, channels: int, r: int = 4):
        super().__init__()
        reduced = max(channels // r, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, reduced, bias=False),
            nn.GELU(),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, C, H, W)"""
        b, c = x.shape[:2]
        # AdaptiveAvgPool2d reduces to (N, C, 1, 1), then squeeze for Linear
        scale = self.fc(x).view(b, c, 1, 1)
        return x * scale


# ---------------------------------------------------------------------------
# Adaptive-Bottleneck Dense Layer (ABDL)
# ---------------------------------------------------------------------------

class DenseNeXtLayer(nn.Module):
    """
    Adaptive-Bottleneck Dense Layer.

    LN → GELU → Conv1×1 (C_in → B) → DWConv3×3 → SE → Conv1×1 (B → k)

    The bottleneck dimension B is fixed per block, decoupling spatial mixing
    cost from the input channel count C_in.  This prevents the per-layer
    compute explosion that occurs in the original DenseNet (where the 3×3
    conv sees 4k · C_in channels).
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
        self.drop_rate = drop_rate
        k = growth_rate
        B = bottleneck_channels

        # Pre-activation: LN + GELU
        self.norm = LayerNorm2d(in_channels)
        # 1. Bottleneck (C_in → B)
        self.bottleneck = nn.Conv2d(in_channels, B, kernel_size=1, bias=False)
        # 2. Depthwise spatial mixing (B → B)
        self.dwconv = nn.Conv2d(B, B, kernel_size=3, padding=1, groups=B, bias=False)
        # 3. Channel attention
        self.se = SEBlock(B, r=se_ratio)
        # 4. Projection (B → k)
        self.proj = nn.Conv2d(B, k, kernel_size=1, bias=False)
        # Post-projection norm (applied before concatenation, helps stabilize training)
        self.out_norm = LayerNorm2d(k)

        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.norm(x)
        out = self.gelu(residual)
        # Expand/bottleneck
        out = self.bottleneck(out)
        out = self.gelu(out)
        # Depthwise spatial mixing
        out = self.dwconv(out)
        # SE channel attention (applied to activated features)
        out = self.gelu(out)
        out = self.se(out)
        # Project to growth rate
        out = self.proj(out)
        out = self.out_norm(out)

        if self.drop_rate > 0.0 and self.training:
            out = F.dropout(out, p=self.drop_rate, training=True)

        # Dense connection: concatenate along channel dim
        return torch.cat([x, out], dim=1)


# ---------------------------------------------------------------------------
# Dense Block with Cross-Stage Partial (CSP) Aggregation
# ---------------------------------------------------------------------------

class DenseCSPBlock(nn.Module):
    """
    Cross-Stage Partial Dense Block.

    Splits the input channels into two paths (default 50/50):
      - Path 1 → dense layers (full dense connectivity within the path)
      - Path 2 → identity skip

    Output = concat(dense_path_output, skip_path_output).

    This halves the effective channel growth within the block, reduces
    per-layer compute by 50%, and preserves gradient flow through the skip.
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
        assert 0.0 < csp_ratio <= 1.0, "csp_ratio must be in (0, 1]"

        self.csp_ratio = csp_ratio
        split = int(in_channels * csp_ratio)
        self.dense_in_channels = max(split, 1)
        self.skip_in_channels = in_channels - self.dense_in_channels

        # Build dense layers operating on the CSP-split input
        self.layers = nn.ModuleList()
        cin = self.dense_in_channels
        for i in range(num_layers):
            # Stochastic depth: linear decay across layers in this block
            sd = drop_rate * (i / num_layers) if drop_rate > 0 else 0.0
            self.layers.append(
                DenseNeXtLayer(
                    in_channels=cin,
                    growth_rate=growth_rate,
                    bottleneck_channels=bottleneck_channels,
                    se_ratio=se_ratio,
                    drop_rate=sd,
                )
            )
            cin += growth_rate  # each layer adds k channels

        self.out_channels = cin + self.skip_in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Split along channel dim
        dense_part = x[:, : self.dense_in_channels, :, :]
        skip_part = x[:, self.dense_in_channels :, :, :]

        # Dense processing
        for layer in self.layers:
            dense_part = layer(dense_part)

        # Concatenate dense output + skip
        return torch.cat([dense_part, skip_part], dim=1)


# ---------------------------------------------------------------------------
# Recalibrated Transition (RT)
# ---------------------------------------------------------------------------

class Transition(nn.Module):
    """
    Compression transition: LN → GELU → Conv1×1 (compression) → AvgPool2d.

    Uses standard avg-pool downsampling (no strided conv) to keep params
    focused on the dense layers where they drive representational capacity.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.norm = LayerNorm2d(in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.norm(x)
        out = self.gelu(out)
        out = self.conv(out)
        out = self.gelu(out)
        return F.avg_pool2d(out, kernel_size=2, stride=2)


# ---------------------------------------------------------------------------
# Stem
# ---------------------------------------------------------------------------

class DenseNeXtStem(nn.Module):
    """Two-layer stride-2 conv stem with pre-activation."""

    def __init__(self, stem_channels: int = 64):
        super().__init__()
        c1, c2 = max(32, stem_channels // 2), stem_channels
        self.conv1 = nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm1 = LayerNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm2 = LayerNorm2d(c2)
        self.gelu = nn.GELU()
        self.out_channels = c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.gelu(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.gelu(x)
        return x


# ---------------------------------------------------------------------------
# Classifier Head
# ---------------------------------------------------------------------------

class DenseNeXtHead(nn.Module):
    """Global AvgPool → LayerNorm → Linear."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.norm = LayerNorm2d(in_channels)
        self.fc = nn.Linear(in_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = x.mean(dim=[2, 3])  # Global AvgPool
        x = self.fc(x)
        return x


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class DenseNeXt(nn.Module):
    """
    DenseNeXt — Fast Dense Networks with Adaptive-Bottleneck Dense Layers.

    Parameters
    ----------
    block_configs : List[Tuple[int, int, int]]
        For each block: (growth_rate, bottleneck_channels, num_layers)
    csp_ratio : float
        Fraction of channels fed into dense layers per block (default 0.5)
    stem_channels : int
        Output channels of the stem (default 64)
    se_ratio : int
        SE reduction ratio in dense layers (default 4)
    transition_se_ratio : int
        SE reduction ratio in recalibrated transitions (default 8)
    num_classes : int
        Number of output classes
    drop_rate : float
        Stochastic depth drop rate (max, linearly decayed)
    compression : float
        Channel compression factor in transitions (default 0.5)
    """

    def __init__(
        self,
        block_configs: List[Tuple[int, int, int]],
        csp_ratio: float = 0.5,
        stem_channels: int = 64,
        se_ratio: int = 4,
        num_classes: int = 1000,
        drop_rate: float = 0.1,
        compression: float = 0.5,
    ):
        super().__init__()
        self.stem = DenseNeXtStem(stem_channels)
        channels = self.stem.out_channels

        self.blocks = nn.ModuleList()
        self.transitions = nn.ModuleList()

        for i, (growth_rate, bottleneck_channels, num_layers) in enumerate(
            block_configs
        ):
            block = DenseCSPBlock(
                in_channels=channels,
                growth_rate=growth_rate,
                num_layers=num_layers,
                bottleneck_channels=bottleneck_channels,
                se_ratio=se_ratio,
                csp_ratio=csp_ratio,
                drop_rate=drop_rate,
            )
            self.blocks.append(block)
            channels = block.out_channels

            # Add transition after each block except the last
            if i < len(block_configs) - 1:
                out_ch = int(channels * compression)
                transition = Transition(
                    in_channels=channels,
                    out_channels=out_ch,
                )
                self.transitions.append(transition)
                channels = out_ch

        self.head = DenseNeXtHead(in_channels=channels, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i < len(self.transitions):
                x = self.transitions[i](x)
        x = self.head(x)
        return x


# ---------------------------------------------------------------------------
# Model Presets
# ---------------------------------------------------------------------------

def densenext_t(num_classes: int = 1000, **kwargs):
    """DenseNeXt-Tiny: ~2.5M params, ~0.6G MACs."""
    return DenseNeXt(
        block_configs=[
            (24, 96, 4),    # block 1: k=24, B=96, L=4
            (32, 128, 6),   # block 2: k=32, B=128, L=6
            (48, 192, 8),   # block 3: k=48, B=192, L=8
            (48, 192, 4),   # block 4: k=48, B=192, L=4
        ],
        stem_channels=48,
        num_classes=num_classes,
        **kwargs,
    )


def densenext_s(num_classes: int = 1000, **kwargs):
    """DenseNeXt-Small: ~5.7M params, ~1.3G MACs.

    Primary research target — expected ImageNet top-1 ≥72.6%,
    training throughput ≥2× DenseNet-121.
    """
    return DenseNeXt(
        block_configs=[
            (32, 128, 4),   # block 1: k=32, B=128, L=4
            (48, 192, 8),   # block 2: k=48, B=192, L=8
            (64, 256, 16),  # block 3: k=64, B=256, L=16 (capacity reinvested)
            (64, 256, 4),   # block 4: k=64, B=256, L=4
        ],
        stem_channels=64,
        num_classes=num_classes,
        **kwargs,
    )


def densenext_b(num_classes: int = 1000, **kwargs):
    """DenseNeXt-Base: ~7.5M params, ~1.8G MACs.

    Highest capacity variant — closest to DenseNet-121 accuracy
    while remaining under 10M params.
    """
    return DenseNeXt(
        block_configs=[
            (48, 144, 6),   # block 1: k=48, B=144, L=6
            (64, 192, 8),   # block 2: k=64, B=192, L=8
            (80, 256, 12),  # block 3: k=80, B=256, L=12
            (80, 256, 6),   # block 4: k=80, B=256, L=6
        ],
        stem_channels=64,
        num_classes=num_classes,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Utility: count parameters and MACs (approx)
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_info(model: nn.Module) -> dict:
    """Return parameter count and per-component breakdown."""
    total = count_parameters(model)
    components = {}
    for name, module in model.named_modules():
        if isinstance(module, (DenseNeXtLayer, DenseCSPBlock, Transition, DenseNeXtStem, DenseNeXtHead)):
            params = count_parameters(module)
            components[type(module).__name__ + "_" + name] = params
    return {"total": total, "components": components}


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    for name, builder in [("T", densenext_t), ("S", densenext_s), ("B", densenext_b)]:
        model = builder(num_classes=1000)
        params = count_parameters(model)
        x = torch.randn(2, 3, 224, 224)
        y = model(x)
        print(f"DenseNeXt-{name}: {params/1e6:.2f}M params, output shape {y.shape}")
