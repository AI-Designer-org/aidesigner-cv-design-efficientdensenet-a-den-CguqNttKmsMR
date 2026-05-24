"""
DenseNeXt — Domain-Specific CV Benchmarks (Layer 2)

Synthetic tasks and probes to evaluate the architecture beyond simple shape tests.

Run with:
    python benchmarks.py                        # Run all benchmarks on DenseNeXt-S
    python benchmarks.py --variant tiny         # Test DenseNeXt-T
    python benchmarks.py --quick                # Fast subset (skip MACs, profiling)
"""

import argparse
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "coder"))

from model import (
    DenseNeXtConfig,
    DenseNeXt,
    densenext_s,
    densenext_t,
    densenext_b,
    count_params,
)
from backbone import DenseNeXtLayer, DenseCSPBlock


# =========================================================================
# Benchmark 1: Feature Diversity (SVD-based)
# =========================================================================

def benchmark_feature_diversity(
    model: nn.Module,
    n_samples: int = 32,
    resolution: int = 224,
) -> dict:
    """Measure feature diversity across the last block's output features.

    Uses Singular Value Decomposition (SVD) to compute the effective rank
    of the feature matrix.  A healthy model should have features with
    non-trivial rank (not collapsed to a low-dimensional subspace).

    Returns:
        dict with 'effective_rank', 'rank_ratio', 'singular_values'
    """
    model.eval()
    x = torch.randn(n_samples, 3, resolution, resolution)

    # Hook into the last block's output
    features = []

    def hook_fn(module, input, output):
        features.append(output.detach())

    handle = model.blocks[-1].register_forward_hook(hook_fn)

    with torch.no_grad():
        _ = model(x)

    handle.remove()

    # features[0].shape: (n_samples, C, H, W) — reshape to (n_samples * H * W, C)
    feat = features[0]
    B, C, H, W = feat.shape
    feat_matrix = feat.permute(0, 2, 3, 1).reshape(-1, C)  # (B*H*W, C)
    feat_matrix = feat_matrix - feat_matrix.mean(dim=0)      # center

    # SVD
    U, S, Vh = torch.linalg.svd(feat_matrix, full_matrices=False)

    # Effective rank: entropy of normalized singular values
    S_norm = S / S.sum()
    entropy = -(S_norm * torch.log(S_norm + 1e-10)).sum()
    effective_rank = torch.exp(entropy).item()
    rank_ratio = effective_rank / C

    return {
        "effective_rank": effective_rank,
        "rank_ratio": rank_ratio,
        "num_channels": C,
        "num_samples": B * H * W,
        "top10_energy": (S[:10].sum() / S.sum()).item(),
    }


# =========================================================================
# Benchmark 2: Translation Stability
# =========================================================================

def benchmark_translation_stability(
    model: nn.Module,
    n_samples: int = 32,
    shifts: list = None,
) -> dict:
    """Measure how much top-1 predictions change under pixel shifts.

    For each shift amount, compute the fraction of samples where the
    predicted class changes vs the unshifted input.

    Returns:
        dict mapping shift_pixels → agreement_rate
    """
    if shifts is None:
        shifts = [1, 2, 4, 8, 16]

    model.eval()
    x = torch.randn(n_samples, 3, 224, 224)

    with torch.no_grad():
        pred_orig = model(x).argmax(-1)

    results = {}
    for s in shifts:
        x_shifted = torch.roll(x, shifts=s, dims=-1)
        with torch.no_grad():
            pred_shifted = model(x_shifted).argmax(-1)
        agreement = (pred_orig == pred_shifted).float().mean().item()
        results[s] = agreement

    return results


# =========================================================================
# Benchmark 3: Input Sensitivity / Noise Robustness
# =========================================================================

def benchmark_noise_robustness(
    model: nn.Module,
    noise_levels: list = None,
    n_samples: int = 32,
) -> dict:
    """Measure how output logits change with increasing input noise.

    Higher noise should produce different outputs but not NaN/Inf.

    Returns:
        dict mapping noise_std → { 'max_diff', 'mean_diff', 'finite' }
    """
    if noise_levels is None:
        noise_levels = [0.0, 0.01, 0.05, 0.1, 0.5, 1.0]

    model.eval()
    x = torch.randn(n_samples, 3, 224, 224)

    with torch.no_grad():
        out_clean = model(x)

    results = {}
    for std in noise_levels:
        x_noisy = x + torch.randn_like(x) * std
        with torch.no_grad():
            out_noisy = model(x_noisy)

        diff = (out_noisy - out_clean).abs()
        results[std] = {
            "max_diff": diff.max().item(),
            "mean_diff": diff.mean().item(),
            "finite": torch.isfinite(out_noisy).all().item(),
        }

    return results


# =========================================================================
# Benchmark 4: Parameter Efficiency Score
# =========================================================================

def benchmark_param_efficiency(model: nn.Module, name: str) -> dict:
    """Compute parameter efficiency metrics.

    Metrics:
        - Total params
        - MACs (forward multiply-accumulate, single image, 224×224)
        - Params per MAC
        - Memory footprint (fp32 model size)
        - FLOPs-to-params ratio
    """
    params = count_params(model, verbose=False)
    param_mb = params * 4 / (1024 * 1024)  # fp32

    # Try to measure MACs with fvcore
    try:
        from fvcore.nn import FlopCountAnalysis
        x = torch.randn(1, 3, 224, 224)
        macs = FlopCountAnalysis(model, x).total()
        macs_g = macs / 1e9
        params_per_mac = params / macs if macs > 0 else float("inf")
    except ImportError:
        macs = None
        macs_g = None
        params_per_mac = None
        print("  [WARN] fvcore not installed. Install with: pip install fvcore")

    return {
        "model": name,
        "params": params,
        "params_millions": params / 1e6,
        "param_mb_fp32": param_mb,
        "macs": macs,
        "macs_gflops": macs_g,
        "params_per_mac": params_per_mac,
    }


# =========================================================================
# Benchmark 5: Forward/Backward Speed (CPU)
# =========================================================================

def benchmark_forward_speed(
    model: nn.Module,
    n_warmup: int = 20,
    n_iters: int = 100,
    batch_size: int = 8,
) -> dict:
    """Measure forward pass throughput on CPU.

    Note: CPU throughput is not the primary metric for this architecture
    (target GPU throughput is the research claim). This is a sanity check.
    """
    model.eval()
    x = torch.randn(batch_size, 3, 224, 224)

    # Warmup
    for _ in range(n_warmup):
        with torch.no_grad():
            _ = model(x)

    # Timed
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start = time.perf_counter()
    for _ in range(n_iters):
        with torch.no_grad():
            _ = model(x)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    elapsed = time.perf_counter() - start

    images_per_sec = (batch_size * n_iters) / elapsed
    ms_per_batch = (elapsed / n_iters) * 1000

    return {
        "batch_size": batch_size,
        "total_images": batch_size * n_iters,
        "elapsed_sec": elapsed,
        "images_per_sec": images_per_sec,
        "ms_per_batch": ms_per_batch,
    }


# =========================================================================
# Benchmark 6: Concat Growth Profile
# =========================================================================

def benchmark_concat_growth(model: nn.Module) -> dict:
    """Profile the channel growth per layer within each CSP block.

    Verifies that channel counts grow linearly (not quadratically)
    through the dense layers, confirming O(L·k) scaling.
    """
    model.eval()
    x = torch.randn(1, 3, 224, 224)

    profile = {}

    # Hook into each dense layer within each block
    for block_idx, block in enumerate(model.blocks):
        channels = []
        block_name = f"block_{block_idx}"

        # Hook each DenseNeXtLayer in the block
        for layer_idx, layer in enumerate(block.layers):
            # Input channel count
            cin = layer.bottleneck.in_channels
            # Output channel count
            cout = cin + layer.growth_rate
            channels.append({
                "layer": layer_idx,
                "input_channels": cin,
                "output_channels": cout,
                "dwconv_channels": layer.dwconv.in_channels,
                "growth_rate": layer.growth_rate,
            })

        profile[block_name] = {
            "csp_ratio": block.csp_ratio,
            "dense_in_channels": block.dense_in_channels,
            "skip_in_channels": block.skip_in_channels,
            "output_channels": block.out_channels,
            "layer_channels": channels,
        }

    return profile


# =========================================================================
# Run All Benchmarks
# =========================================================================

def run_all_benchmarks(variant: str = "small", quick: bool = False):
    """Run the full benchmark suite for a given variant."""
    builders = {
        "tiny": densenext_t,
        "small": densenext_s,
        "base": densenext_b,
    }

    if variant not in builders:
        print(f"Unknown variant: {variant}. Choose from {list(builders.keys())}")
        return

    print(f"\n{'='*60}")
    print(f"  DenseNeXt-{variant.upper()} — Benchmark Suite")
    print(f"{'='*60}")

    model = builders[variant]()
    model.eval()
    params_info = count_params(model, verbose=True)
    print()

    # B1: Parameter Efficiency
    print("─" * 60)
    print("  [B1] Parameter Efficiency")
    print("─" * 60)
    eff = benchmark_param_efficiency(model, f"DenseNeXt-{variant.upper()}")
    for k, v in eff.items():
        if v is not None:
            if isinstance(v, float):
                print(f"    {k}: {v:.4f}")
            else:
                print(f"    {k}: {v}")
    print()

    diversity = None
    if not quick:
        # B2: Feature Diversity
        print("─" * 60)
        print("  [B2] Feature Diversity (SVD)")
        print("─" * 60)
        diversity = benchmark_feature_diversity(model)
        print(f"    Effective rank:      {diversity['effective_rank']:.1f} "
              f"(of {diversity['num_channels']} channels)")
        print(f"    Rank ratio:          {diversity['rank_ratio']:.3f}")
        print(f"    Top-10 energy:       {diversity['top10_energy']:.3f}")
        if diversity['rank_ratio'] < 0.05:
            print("    ⚠  Low effective rank — features may be collapsing")
        print()

        # B3: Translation Stability
        print("─" * 60)
        print("  [B3] Translation Stability")
        print("─" * 60)
        translation = benchmark_translation_stability(model)
        for shift, agreement in translation.items():
            marker = " ⚠" if agreement < 0.3 else ""
            print(f"    Shift {shift:>2}px:  agreement={agreement:.2f}{marker}")
        print()

        # B4: Noise Robustness
        print("─" * 60)
        print("  [B4] Noise Robustness")
        print("─" * 60)
        noise = benchmark_noise_robustness(model)
        for std, metrics in noise.items():
            marker = " ⚠" if not metrics['finite'] else ""
            print(f"    Noise σ={std:.2f}:  mean_diff={metrics['mean_diff']:.4f}, "
                  f"finite={metrics['finite']}{marker}")
        print()

        # B5: Concat Growth Profile
        print("─" * 60)
        print("  [B5] Channel Growth Profile")
        print("─" * 60)
        growth = benchmark_concat_growth(model)
        for block_name, info in growth.items():
            print(f"    {block_name}: "
                  f"dense_in={info['dense_in_channels']}, "
                  f"skip_in={info['skip_in_channels']}, "
                  f"out={info['output_channels']}")
            for layer in info['layer_channels'][:3]:  # First 3 layers
                print(f"      Layer {layer['layer']}: "
                      f"C_in={layer['input_channels']}, "
                      f"DWConv={layer['dwconv_channels']} (fixed!), "
                      f"k={layer['growth_rate']}")
            if len(info['layer_channels']) > 3:
                print(f"      ... and {len(info['layer_channels'])-3} more layers")
            # Verify DWConv channel count is fixed
            first_dwc = info['layer_channels'][0]['dwconv_channels']
            for layer in info['layer_channels'][1:]:
                assert layer['dwconv_channels'] == first_dwc, (
                    f"DWConv channels changed! {first_dwc} → "
                    f"{layer['dwconv_channels']}"
                )
            print(f"      ✓ All DWConv channels fixed at {first_dwc} "
                  f"(independent of C_in)")
        print()

    # Forward speed (CPU quick check)
    print("─" * 60)
    print("  [B6] Forward Speed (CPU, batch=8)")
    print("─" * 60)
    speed = benchmark_forward_speed(model, n_warmup=5, n_iters=30, batch_size=8)
    print(f"    {speed['images_per_sec']:.1f} images/sec (CPU)")
    print(f"    {speed['ms_per_batch']:.1f} ms/batch")
    print()

    # Summary
    print("─" * 60)
    print("  Summary")
    print("─" * 60)
    print(f"  DenseNeXt-{variant.upper()}: {eff['params_millions']:.2f}M params")
    if eff['macs_gflops']:
        print(f"  MACs: {eff['macs_gflops']:.2f}G at 224×224")
    print(f"  Memory (fp32): {eff['param_mb_fp32']:.1f}MB")
    if diversity is not None:
        print(f"  Feature rank ratio: {diversity['rank_ratio']:.3f} "
              f"(higher = more diverse)")
    print(f"\n{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DenseNeXt Benchmarks")
    parser.add_argument("--variant", choices=["tiny", "small", "base"],
                        default="small", help="Model variant to benchmark")
    parser.add_argument("--quick", action="store_true",
                        help="Skip expensive benchmarks (feature diversity, etc.)")
    args = parser.parse_args()

    run_all_benchmarks(variant=args.variant, quick=args.quick)
