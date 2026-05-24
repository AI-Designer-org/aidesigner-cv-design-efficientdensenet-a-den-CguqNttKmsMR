"""
DenseNeXt — Smoke Test Suite

Validates:
  1. All three model variants (T, S, B) instantiate and forward correctly
  2. Output shapes are correct: (B, num_classes)
  3. Parameter counts are under 10M
  4. Gradient checkpointing produces same shapes
  5. Training mode vs eval mode (stochastic depth disabled)
  6. Mid-feature tensor shapes match expectations
  7. Component-level shape tests (ABDL, CSP, Stem, Transition, Head)

Run with:
    python smoke_test.py
"""

import torch
import sys
import os

# Ensure we can import from this directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import (
    DenseNeXtConfig,
    DenseNeXt,
    densenext_t,
    densenext_s,
    densenext_b,
    count_params,
)
from backbone import (
    DenseNeXtLayer,
    DenseCSPBlock,
    DenseNeXtStem,
    Transition,
)
from head import DenseNeXtHead
from layers import LayerNorm2d, SEBlock, DropPath, drop_path


def test_layer_norm_2d():
    """LayerNorm2d: (B, C, H, W) → (B, C, H, W) same shape."""
    print("  [test] LayerNorm2d...", end=" ")
    ln = LayerNorm2d(64)
    x = torch.randn(2, 64, 8, 8)
    y = ln(x)
    assert y.shape == x.shape, f"Bad shape: {y.shape}"
    # Mean should be near 0, std near 1 along channel dim
    assert abs(y.mean(dim=1).mean().item()) < 1e-2, "Mean not centered"
    print("OK")


def test_se_block():
    """SEBlock: (B, C, H, W) → (B, C, H, W) same shape."""
    print("  [test] SEBlock...", end=" ")
    se = SEBlock(64, r=4)
    x = torch.randn(2, 64, 8, 8)
    y = se(x)
    assert y.shape == x.shape, f"Bad shape: {y.shape}"
    print("OK")


def test_drop_path():
    """DropPath: training mode drops, eval mode is identity."""
    print("  [test] DropPath...", end=" ")
    dp = DropPath(drop_prob=0.5)
    x = torch.randn(4, 64, 8, 8)

    # Eval: identity
    dp.eval()
    y = dp(x)
    assert torch.allclose(x, y), "Eval mode should be identity"
    assert y.shape == x.shape, f"Bad shape: {y.shape}"

    # Training: should drop some samples
    dp.train()
    y = dp(x)
    assert y.shape == x.shape, f"Bad shape: {y.shape}"
    # At least some samples should be zero (with p=0.5, this is very likely)
    # Don't assert on this since it's random, just check shape

    # drop_prob=0: identity even in training
    dp0 = DropPath(drop_prob=0.0)
    dp0.train()
    y = dp0(x)
    assert torch.allclose(x, y), "drop_prob=0 should be identity"
    print("OK")


def test_dense_next_layer():
    """DenseNeXtLayer (ABDL): (B, C_in, H, W) → (B, C_in + k, H, W)."""
    print("  [test] DenseNeXtLayer...", end=" ")
    B, C_in, H, W, k = 2, 32, 56, 56, 32
    layer = DenseNeXtLayer(
        in_channels=C_in,
        growth_rate=k,
        bottleneck_channels=128,
        se_ratio=4,
        drop_rate=0.0,
    )
    x = torch.randn(B, C_in, H, W)
    y = layer(x)
    expected_channels = C_in + k
    assert y.shape == (B, expected_channels, H, W), (
        f"Bad shape: {y.shape}, expected ({B}, {expected_channels}, {H}, {W})"
    )

    # Test with stochastic depth
    layer_sd = DenseNeXtLayer(
        in_channels=C_in,
        growth_rate=k,
        bottleneck_channels=128,
        se_ratio=4,
        drop_rate=0.2,
    )
    layer_sd.train()
    y_sd = layer_sd(x)
    assert y_sd.shape == (B, expected_channels, H, W), f"Bad shape with SD: {y_sd.shape}"
    print("OK")


def test_dense_csp_block():
    """DenseCSPBlock: (B, C_in, H, W) → (B, C_in + L*k, H, W)."""
    print("  [test] DenseCSPBlock...", end=" ")
    B, C_in, H, W = 2, 64, 56, 56
    k, L = 32, 4
    block = DenseCSPBlock(
        in_channels=C_in,
        growth_rate=k,
        num_layers=L,
        bottleneck_channels=128,
        se_ratio=4,
        csp_ratio=0.5,
        drop_rate=0.1,
    )
    x = torch.randn(B, C_in, H, W)
    y = block(x)
    expected_channels = C_in + L * k
    assert y.shape == (B, expected_channels, H, W), (
        f"Bad shape: {y.shape}, expected ({B}, {expected_channels}, {H}, {W})"
    )

    # Verify CSP split: dense_in ≈ C_in * 0.5
    assert block.dense_in_channels == C_in // 2, f"dense_in_channels: {block.dense_in_channels}"
    assert block.skip_in_channels == C_in - C_in // 2

    # Test with gradient checkpointing
    block.train()
    y_cp = block(x, use_checkpoint=True)
    assert y_cp.shape == y.shape, (
        f"Checkpoint shape mismatch: {y_cp.shape} vs {y.shape}"
    )
    print("OK")


def test_stem():
    """DenseNeXtStem: (B, 3, 224, 224) → (B, stem_channels, 56, 56)."""
    print("  [test] DenseNeXtStem...", end=" ")
    stem = DenseNeXtStem(stem_channels=64)
    x = torch.randn(2, 3, 224, 224)
    y = stem(x)
    assert y.shape == (2, 64, 56, 56), f"Bad shape: {y.shape}"
    print("OK")


def test_transition():
    """Transition: (B, C_in, H, W) → (B, C_out, H/2, W/2)."""
    print("  [test] Transition...", end=" ")
    trans = Transition(in_channels=192, out_channels=96)
    x = torch.randn(2, 192, 28, 28)
    y = trans(x)
    assert y.shape == (2, 96, 14, 14), f"Bad shape: {y.shape}"
    print("OK")


def test_head():
    """DenseNeXtHead: (B, C, H, W) → (B, num_classes)."""
    print("  [test] DenseNeXtHead...", end=" ")
    head = DenseNeXtHead(in_channels=888, num_classes=1000)
    x = torch.randn(2, 888, 7, 7)
    y = head(x)
    assert y.shape == (2, 1000), f"Bad shape: {y.shape}"
    print("OK")


def test_model_variant(
    name: str,
    builder,
    expected_params: float,
    num_classes: int = 1000,
):
    """Test a full model variant: forward pass + param count + shape."""
    print(f"  [test] DenseNeXt-{name} forward...", end=" ")
    model = builder(num_classes=num_classes)
    model.eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)

    expected_shape = (2, num_classes) if num_classes > 0 else ...
    assert logits.shape == (2, num_classes), (
        f"Bad output shape: {logits.shape}, expected ({2}, {num_classes})"
    )

    # Check param count
    params = sum(p.numel() for p in model.parameters())
    if expected_params > 0:
        assert params < 10_000_000, (
            f"DenseNeXt-{name} has {params:,} params (limit: 10M)"
        )
        # Warn if significantly different from expected
        ratio = params / expected_params
        if ratio < 0.8 or ratio > 1.2:
            print(f"\n    ⚠  Expected ~{expected_params/1e6:.2f}M, got {params/1e6:.2f}M "
                  f"(ratio: {ratio:.2f})", end="")

    print(f"OK ({params/1e6:.2f}M params)")


def test_checkpoint_vs_no_checkpoint():
    """Verify checkpoint forward produces same output shape as no-checkpoint."""
    print("  [test] Checkpoint consistency...", end=" ")
    model = densenext_s(num_classes=1000)
    model.train()

    x = torch.randn(2, 3, 224, 224)

    # Forward without checkpoint
    out_normal = model(x, use_checkpoint=False)

    # Forward with checkpoint
    out_cp = model(x, use_checkpoint=True)

    assert out_normal.shape == out_cp.shape, (
        f"Shape mismatch: normal {out_normal.shape} vs checkpoint {out_cp.shape}"
    )
    print("OK")


def test_backbone_only_mode():
    """num_classes=0 should return features (no classifier)."""
    print("  [test] Backbone-only mode...", end=" ")
    cfg = DenseNeXtConfig.small()
    cfg.num_classes = 0
    model = DenseNeXt(cfg)
    model.eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)

    # Last block output: Block4 with C_in=632, L=4, k=64 → 632+256=888 at 7×7
    assert out.shape == (2, 888), f"Bad backbone shape: {out.shape}"
    print(f"OK ({out.shape})")


def test_training_mode():
    """Training mode forward + backward (gradient flow check)."""
    print("  [test] Training mode + backward...", end=" ")
    cfg = DenseNeXtConfig.tiny()
    model = DenseNeXt(cfg)
    model.train()

    x = torch.randn(2, 3, 224, 224)
    logits = model(x, use_checkpoint=True)               # (2, 1000)
    loss = logits.mean()                                  # scalar
    loss.backward()                                       # check backward

    # Verify gradients flow to all parameters
    for name, param in model.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"
        assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"

    print("OK (gradients verified)")


def test_bfloat16():
    """Model forward in bfloat16 (numerical safety check)."""
    print("  [test] bfloat16 forward...", end=" ")
    if not torch.cuda.is_available():
        print("SKIP (no CUDA)")
        return

    model = densenext_s(num_classes=1000).cuda().bfloat16()
    model.eval()

    x = torch.randn(2, 3, 224, 224, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        y = model(x)

    assert y.shape == (2, 1000), f"Bad bf16 shape: {y.shape}"
    assert not torch.isnan(y).any(), "NaN in bfloat16 output"
    print("OK")


def test_config_validation():
    """DenseNeXtConfig validation catches bad values."""
    print("  [test] Config validation...", end=" ")
    try:
        DenseNeXtConfig(csp_ratio=0.0)  # should fail
        assert False, "Should have raised AssertionError for csp_ratio=0"
    except AssertionError:
        pass

    try:
        DenseNeXtConfig(compression=0.0)  # should fail
        assert False, "Should have raised AssertionError for compression=0"
    except AssertionError:
        pass

    try:
        DenseNeXtConfig(block_configs=[(2, 128, 4)])  # k too small
        assert False, "Should have raised AssertionError for k=2"
    except AssertionError:
        pass

    try:
        DenseNeXtConfig(block_configs=[(32, 16, 4)])  # B < k
        assert False, "Should have raised AssertionError for B < k"
    except AssertionError:
        pass

    print("OK")


def test_param_count():
    """Verify all variants are under 10M."""
    print("\n  ── Parameter counts ──")
    for name, builder in [
        ("DenseNeXt-T", densenext_t),
        ("DenseNeXt-S", densenext_s),
        ("DenseNeXt-B", densenext_b),
    ]:
        model = builder(num_classes=1000)
        params = count_params(model, verbose=False)
        status = "✓" if params < 10_000_000 else "✗ OVER LIMIT"
        print(f"    {name:<16} {params:>8,} params  {status}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("DenseNeXt — Smoke Test Suite")
    print("=" * 60)

    print("\n── Component-level tests ──")
    test_layer_norm_2d()
    test_se_block()
    test_drop_path()
    test_dense_next_layer()
    test_dense_csp_block()
    test_stem()
    test_transition()
    test_head()

    print("\n── Model-level tests ──")
    test_model_variant("T", densenext_t, 1_750_000)
    test_model_variant("S", densenext_s, 6_300_000)
    test_model_variant("B", densenext_b, 7_500_000)
    test_model_variant("T (num_classes=10)", lambda num_classes=1000: densenext_t(num_classes=num_classes), 0, num_classes=10)

    print("\n── Integration tests ──")
    test_checkpoint_vs_no_checkpoint()
    test_backbone_only_mode()
    test_training_mode()
    test_bfloat16()
    test_config_validation()

    print("\n── Summary ──")
    test_param_count()

    # Report parameter count for primary variant
    model_s = densenext_s(num_classes=1000)
    params = sum(p.numel() for p in model_s.parameters())
    print(f"\n  DenseNeXt-S: {params:,} total parameters")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
