"""
DenseNeXt — Fast Dense Networks with Adaptive-Bottleneck Dense Layers

Full model assembly: config → stem → [CSP-block + transition] × 3 → block4 → head.

Primary research target: DenseNeXt-S (~6.3M params, ~1.67G MACs).

Usage:
    from model import densenext_s, DenseNeXtConfig, count_params

    cfg = DenseNeXtConfig.small()
    model = DenseNeXt(cfg)
    count_params(model)

    x = torch.randn(2, 3, 224, 224)
    logits = model(x)  # (2, 1000)

References:
    - DenseNet (Huang et al., CVPR 2017)
    - CSPNet (Wang et al., CVPR 2020)
    - ConvNeXt (Liu et al., CVPR 2022)
    - SENet (Hu et al., CVPR 2018)
"""

import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

from backbone import DenseCSPBlock, DenseNeXtStem, Transition
from head import DenseNeXtHead


# ---------------------------------------------------------------------------
# Model Configuration
# ---------------------------------------------------------------------------

@dataclass
class DenseNeXtConfig:
    """Configuration for DenseNeXt architecture.

    Attributes:
        block_configs: List of (growth_rate k, bottleneck_dim B, num_layers L)
                       for each dense block (4 blocks standard).
        stem_channels: Output channels of the two-layer stride-2 conv stem.
        num_classes: Number of output classes (0 = backbone-only).
        csp_ratio: Fraction of input channels fed into dense layers (0.5 = 50/50 split).
        se_ratio: SE reduction ratio in dense layers (4 = reduce by 4x).
        drop_rate: Max stochastic depth probability (linearly decayed across layers).
        compression: Channel compression factor at transition blocks (0.5 = halve).
        use_bias: If True, use bias in conv layers (default False per ConvNeXt).
        norm_type: Normalization type ('layernorm' or 'batchnorm').
        activation: Activation function ('gelu' or 'relu').
        img_size: Input image spatial size.
        in_channels: Number of input image channels.
    """

    # Architecture dimensions
    block_configs: List[Tuple[int, int, int]] = field(
        default_factory=lambda: [
            (32, 128, 4),   # block 1:  k=32,  B=128, L=4
            (48, 192, 8),   # block 2:  k=48,  B=192, L=8
            (64, 256, 16),  # block 3:  k=64,  B=256, L=16  (capacity centerpiece)
            (64, 256, 4),   # block 4:  k=64,  B=256, L=4
        ]
    )
    """List of (growth_rate k, bottleneck_dim B, num_layers L) per block."""

    stem_channels: int = 64
    """Output channels of the two-layer stride-2 conv stem."""

    num_classes: int = 1000
    """Number of output classes (set to 0 for feature-only backbone)."""

    # CSP
    csp_ratio: float = 0.5
    """Fraction of channels fed into dense layers (rest bypasses via skip)."""

    # Dense layer internals
    se_ratio: int = 4
    """SE reduction ratio in dense layers (higher = fewer gating params)."""

    drop_rate: float = 0.1
    """Max stochastic depth drop probability (linearly decayed across layers)."""

    compression: float = 0.5
    """Channel compression factor at transition blocks."""

    use_bias: bool = False
    """No bias in conv layers (ConvNeXt best practice)."""

    # Normalization and activation
    norm_type: str = "layernorm"
    """Normalization type: 'layernorm' (default) or 'batchnorm'."""

    activation: str = "gelu"
    """Activation function: 'gelu' (default) or 'relu'."""

    # Input
    img_size: int = 224
    in_channels: int = 3

    # ------------------------------------------------------------------
    # Presets
    # ------------------------------------------------------------------

    @classmethod
    def tiny(cls) -> "DenseNeXtConfig":
        """DenseNeXt-Tiny: ~1.75M params, ~0.48G MACs."""
        return cls(
            block_configs=[
                (24, 96, 4),   # block 1
                (32, 128, 6),  # block 2
                (48, 192, 8),  # block 3
                (48, 192, 4),  # block 4
            ],
            stem_channels=48,
            num_classes=1000,
        )

    @classmethod
    def small(cls) -> "DenseNeXtConfig":
        """DenseNeXt-Small: ~6.3M params, ~1.67G MACs.

        Primary research target. Expected ImageNet top-1 ≥72.6%,
        training throughput ≥2× DenseNet-121.
        """
        return cls(
            block_configs=[
                (32, 128, 4),   # block 1: k=32,  B=128, L=4
                (48, 192, 8),   # block 2: k=48,  B=192, L=8
                (64, 256, 16),  # block 3: k=64,  B=256, L=16
                (64, 256, 4),   # block 4: k=64,  B=256, L=4
            ],
            stem_channels=64,
            num_classes=1000,
        )

    @classmethod
    def base(cls) -> "DenseNeXtConfig":
        """DenseNeXt-Base: ~7.5M params, ~1.8G MACs.

        Highest capacity under 10M parameters.
        """
        return cls(
            block_configs=[
                (48, 144, 6),   # block 1
                (64, 192, 8),   # block 2
                (80, 256, 12),  # block 3
                (80, 256, 6),   # block 4
            ],
            stem_channels=64,
            num_classes=1000,
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def __post_init__(self):
        assert 0.0 < self.csp_ratio <= 1.0, f"csp_ratio must be in (0, 1], got {self.csp_ratio}"
        assert 0.0 <= self.drop_rate <= 1.0
        assert 0.0 < self.compression <= 1.0
        assert self.norm_type in ("layernorm", "batchnorm"), f"Unknown norm_type: {self.norm_type}"
        assert self.activation in ("gelu", "relu"), f"Unknown activation: {self.activation}"
        for k, B, L in self.block_configs:
            assert k >= 4, f"growth_rate too small: {k}"
            assert B >= k, f"bottleneck_dim {B} < growth_rate {k}"
            assert L >= 1, f"num_layers must be >= 1, got {L}"


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class DenseNeXt(nn.Module):
    """DenseNeXt — Fast Dense Network with Adaptive-Bottleneck Dense Layers.

    Assembles the full architecture:
        Stem (224→56) →
        Block 1 (DenseCSP, 56×56) → Transition 1 (56→28) →
        Block 2 (DenseCSP, 28×28) → Transition 2 (28→14) →
        Block 3 (DenseCSP, 14×14) → Transition 3 (14→7) →
        Block 4 (DenseCSP, 7×7) →
        Classification Head

    All feature maps use (B, C, H, W) shape convention.

    Args:
        cfg: DenseNeXtConfig instance with architecture parameters.
    """

    def __init__(self, cfg: DenseNeXtConfig):
        super().__init__()
        self.cfg = cfg

        # Stem
        self.stem = DenseNeXtStem(stem_channels=cfg.stem_channels)
        channels = self.stem.out_channels               # = stem_channels

        # Blocks and transitions
        self.blocks = nn.ModuleList()
        self.transitions = nn.ModuleList()

        for i, (growth_rate, bottleneck_channels, num_layers) in enumerate(
            cfg.block_configs
        ):
            # DenseCSP block
            block = DenseCSPBlock(
                in_channels=channels,
                growth_rate=growth_rate,
                num_layers=num_layers,
                bottleneck_channels=bottleneck_channels,
                se_ratio=cfg.se_ratio,
                csp_ratio=cfg.csp_ratio,
                drop_rate=cfg.drop_rate,
            )
            self.blocks.append(block)
            channels = block.out_channels

            # Transition after each block except the last
            if i < len(cfg.block_configs) - 1:
                out_ch = int(channels * cfg.compression)
                trans = Transition(
                    in_channels=channels,
                    out_channels=out_ch,
                )
                self.transitions.append(trans)
                channels = out_ch

        # Classification head
        self.head = DenseNeXtHead(
            in_channels=channels,
            num_classes=cfg.num_classes,
        )

    def forward(
        self,
        x: torch.Tensor,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        """Full forward pass.

        Args:
            x: (B, 3, H, W) — input image, H=W=cfg.img_size.
            use_checkpoint: If True, use gradient checkpointing in dense blocks
                            to reduce memory during training.

        Returns:
            (B, num_classes) logits for classification,
            or (B, C) pooled features if num_classes == 0.

        Shape invariants:
            - Batch B >= 1; H >= 4, W >= 4 (stem requires min 4x4)
            - dtype in {float32, bfloat16}; float16 supported but not recommended
            - Output is logits (not probabilities) — apply softmax for predictions
        """
        B, C, H, W = x.shape                           # batch, channels, height, width

        x = self.stem(x)                                # (B, stem_channels, 56, 56)

        for i, block in enumerate(self.blocks):
            x = block(x, use_checkpoint=use_checkpoint)  # (B, C_block, H, W)
            if i < len(self.transitions):
                x = self.transitions[i](x)               # (B, C_trans, H/2, W/2)

        x = self.head(x)                                # (B, num_classes)

        return x


# ---------------------------------------------------------------------------
# Model Presets (convenience functions)
# ---------------------------------------------------------------------------

def densenext_t(num_classes: int = 1000, **kwargs) -> DenseNeXt:
    """DenseNeXt-Tiny: ~1.75M params, ~0.48G MACs.

    Args:
        num_classes: Number of output classes.
        **kwargs: Overrides for DenseNeXtConfig fields.

    Returns:
        DenseNeXt model instance.
    """
    cfg = DenseNeXtConfig.tiny()
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    cfg.num_classes = num_classes
    return DenseNeXt(cfg)


def densenext_s(num_classes: int = 1000, **kwargs) -> DenseNeXt:
    """DenseNeXt-Small: ~6.3M params, ~1.67G MACs.

    Primary research target — expected ImageNet top-1 ≥72.6%,
    training throughput ≥2× DenseNet-121.

    Args:
        num_classes: Number of output classes.
        **kwargs: Overrides for DenseNeXtConfig fields.

    Returns:
        DenseNeXt model instance.
    """
    cfg = DenseNeXtConfig.small()
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    cfg.num_classes = num_classes
    return DenseNeXt(cfg)


def densenext_b(num_classes: int = 1000, **kwargs) -> DenseNeXt:
    """DenseNeXt-Base: ~7.5M params, ~1.8G MACs.

    Highest capacity variant under 10M parameters.

    Args:
        num_classes: Number of output classes.
        **kwargs: Overrides for DenseNeXtConfig fields.

    Returns:
        DenseNeXt model instance.
    """
    cfg = DenseNeXtConfig.base()
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    cfg.num_classes = num_classes
    return DenseNeXt(cfg)


# ---------------------------------------------------------------------------
# Parameter Count Utility
# ---------------------------------------------------------------------------

def count_params(model: nn.Module, verbose: bool = True) -> int:
    """Count and print total and trainable parameters.

    Args:
        model: PyTorch model.
        verbose: If True, print parameter counts.

    Returns:
        Total number of trainable parameters.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if verbose:
        print(f"Total params: {total:,} | Trainable: {trainable:,}")
    return trainable
