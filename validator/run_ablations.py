"""
DenseNeXt — Ablation Runner (Layer 3)

Tests single-field config changes from the architect's suggested ablations,
reporting parameter counts, MACs, and synthetic benchmarks for each variant.

Run with:
    python run_ablations.py                              # Run all ablations
    python run_ablations.py --ablation no_csp            # Run one specific ablation
    python run_ablations.py --quick                      # Skip expensive benchmarks
    python run_ablations.py --list                       # List available ablations
"""

import argparse
import sys
import os
import time
from dataclasses import replace
from typing import Dict, Callable, Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "coder"))

from model import (
    DenseNeXtConfig,
    DenseNeXt,
    count_params,
)
from benchmarks import (
    benchmark_feature_diversity,
    benchmark_forward_speed,
    benchmark_param_efficiency,
)


# =========================================================================
# Define Ablations — each is a single-field change to DenseNeXtConfig
# =========================================================================

def _baseline_cfg() -> DenseNeXtConfig:
    """Baseline: DenseNeXt-S with default settings."""
    return DenseNeXtConfig.small()


ABLATIONS: Dict[str, Callable[[], DenseNeXtConfig]] = {
    # --- Core architectural ablations ---
    "baseline": _baseline_cfg,

    # Ablation 1: No CSP (csp_ratio=1.0 means ALL channels go through dense path)
    # Tests hypothesis: "CSP halves compute without >1% accuracy loss"
    "no_csp": lambda: replace(
        DenseNeXtConfig.small(), csp_ratio=1.0,
    ),

    # Ablation 2: CSP ratio = 0.7 (less aggressive split)
    "csp_07": lambda: replace(
        DenseNeXtConfig.small(), csp_ratio=0.7,
    ),

    # Ablation 3: CSP ratio = 0.8 (mild split)
    "csp_08": lambda: replace(
        DenseNeXtConfig.small(), csp_ratio=0.8,
    ),

    # Ablation 4: No SE (se_ratio removed → no channel attention)
    # Tests hypothesis: "SE channel attention improves accuracy at modest cost"
    "no_se": lambda: replace(
        DenseNeXtConfig.small(), se_ratio=0,
    ),

    # Ablation 5: SE ratio = 8 (half the gating params)
    "se_r8": lambda: replace(
        DenseNeXtConfig.small(), se_ratio=8,
    ),

    # Ablation 6: SE ratio = 16 (quarter the gating params)
    "se_r16": lambda: replace(
        DenseNeXtConfig.small(), se_ratio=16,
    ),

    # --- Regularization ablations ---
    # Ablation 7: No stochastic depth
    "no_drop_path": lambda: replace(
        DenseNeXtConfig.small(), drop_rate=0.0,
    ),

    # Ablation 8: Higher stochastic depth
    "drop_rate_02": lambda: replace(
        DenseNeXtConfig.small(), drop_rate=0.2,
    ),

    # --- Activation ablations ---
    # Ablation 9: ReLU instead of GELU
    # Tests hypothesis: "GELU's smooth gradient provides better accuracy"
    "relu_activation": lambda: replace(
        DenseNeXtConfig.small(), activation="relu",
    ),

    # --- Bottleneck dimension ablations ---
    # Ablation 10: Smaller bottleneck (B = 192 in block 3 instead of 256)
    "bottleneck_192": lambda: replace(
        DenseNeXtConfig.small(),
        block_configs=[
            (32, 128, 4),   # block 1: same
            (48, 192, 8),   # block 2: same
            (64, 192, 16),  # block 3: B=192 (was 256)
            (64, 192, 4),   # block 4: B=192 (was 256)
        ],
    ),

    # Ablation 11: Larger bottleneck (B = 320 in block 3 instead of 256)
    "bottleneck_320": lambda: replace(
        DenseNeXtConfig.small(),
        block_configs=[
            (32, 128, 4),   # block 1: same
            (48, 192, 8),   # block 2: same
            (64, 320, 16),  # block 3: B=320 (was 256)
            (64, 320, 4),   # block 4: B=320 (was 256)
        ],
    ),

    # --- Norm ablations ---
    # Ablation 12: BatchNorm instead of LayerNorm
    "batchnorm": lambda: replace(
        DenseNeXtConfig.small(), norm_type="batchnorm",
    ),

    # --- Compression ablations ---
    # Ablation 13: Higher compression (less info loss at transitions)
    "compression_075": lambda: replace(
        DenseNeXtConfig.small(), compression=0.75,
    ),

    # Ablation 14: Lower compression (aggressive compression)
    "compression_025": lambda: replace(
        DenseNeXtConfig.small(), compression=0.25,
    ),
}


# =========================================================================
# Ablation Runner
# =========================================================================

def evaluate_ablation(cfg: DenseNeXtConfig, name: str, quick: bool = False) -> dict:
    """Run parameter, MAC, and synthetic benchmarks for one ablation config."""
    print(f"\n  ▶ Running: {name}")
    model = DenseNeXt(cfg)
    model.eval()

    result = {
        "name": name,
    }

    # 1. Parameter count
    result["params"] = count_params(model, verbose=False)
    result["params_millions"] = result["params"] / 1e6

    # 2. Component breakdown
    component_params = {}
    for module_name, module in model.named_modules():
        module_type = type(module).__name__
        if module_type in ("DenseNeXtLayer", "DenseCSPBlock", "Transition",
                          "DenseNeXtStem", "DenseNeXtHead"):
            p = sum(p.numel() for p in module.parameters())
            component_params[f"{module_type}_{module_name}"] = p
    result["component_params"] = component_params

    # 3. MACs via fvcore (if available)
    try:
        from fvcore.nn import FlopCountAnalysis
        x = torch.randn(1, 3, 224, 224)
        macs = FlopCountAnalysis(model, x).total()
        result["macs"] = macs
        result["macs_gflops"] = macs / 1e9
    except ImportError:
        result["macs"] = None
        result["macs_gflops"] = None

    if not quick:
        # 4. Feature diversity (SVD-based)
        diversity = benchmark_feature_diversity(model, n_samples=16)
        result["feature_rank_ratio"] = diversity["rank_ratio"]
        result["feature_effective_rank"] = diversity["effective_rank"]

        # 5. Forward speed (CPU quick check)
        speed = benchmark_forward_speed(
            model, n_warmup=5, n_iters=30, batch_size=8
        )
        result["images_per_sec_cpu"] = speed["images_per_sec"]

    return result


def print_ablation_result(result: dict):
    """Pretty-print a single ablation result."""
    name = result["name"]
    params_m = result["params_millions"]
    macs_g = result.get("macs_gflops")

    # Compute delta vs baseline markers
    markers = ""
    if name != "baseline" and "params_millions" in result:
        pass  # We'll compute deltas in the summary table

    print(f"  ┌ {name}")
    print(f"  ├ params:     {params_m:.2f}M")
    if macs_g:
        print(f"  ├ MACs:       {macs_g:.2f}G")
    print(f"  ├ components:")
    for comp, p in sorted(result.get("component_params", {}).items(),
                          key=lambda x: -x[1]):
        print(f"  │   {comp}: {p/1e3:.1f}K params")
    if "feature_rank_ratio" in result:
        print(f"  ├ rank ratio: {result['feature_rank_ratio']:.3f}")
    if "images_per_sec_cpu" in result:
        print(f"  └ imgs/sec:   {result['images_per_sec_cpu']:.1f} (CPU)")
    print()


def run_ablations(ablations: dict = None, quick: bool = False):
    """Run all specified ablations and produce a summary table.

    Args:
        ablations: Dict of name → config_fn. If None, runs all.
        quick: If True, skip expensive benchmarks.
    """
    if ablations is None:
        ablations = ABLATIONS

    print("=" * 70)
    print("  DenseNeXt — Ablation Suite")
    print("=" * 70)
    print(f"  Quick mode: {quick}")
    print(f"  Ablations: {len(ablations)}")
    print()

    results = []
    for name, config_fn in ablations.items():
        cfg = config_fn()
        result = evaluate_ablation(cfg, name, quick=quick)
        results.append(result)
        print_ablation_result(result)

    # Summary table
    print("=" * 70)
    print("  Ablation Summary")
    print("=" * 70)
    header = f"  {'Name':<22} {'Params(M)':>10} {'MACs(G)':>10} {'Rank':>8} {'Img/s':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    baseline_params = None
    baseline_macs = None
    for r in results:
        if r["name"] == "baseline":
            baseline_params = r["params_millions"]
            baseline_macs = r.get("macs_gflops")
            break

    for r in results:
        name = r["name"]
        pm = r["params_millions"]
        macs = r.get("macs_gflops", 0) or 0
        rank = r.get("feature_rank_ratio", 0)
        imgs = r.get("images_per_sec_cpu", 0)

        # Delta markers
        if name != "baseline" and baseline_params:
            delta_p = (pm - baseline_params) / baseline_params * 100
            delta_s = f" ({delta_p:+.1f}%)" if abs(delta_p) > 0.5 else ""
        else:
            delta_s = ""

        macs_str = f"{macs:>8.2f}G" if macs > 0 else "     N/A "
        print(f"  {name:<22} {pm:>8.2f}M{delta_s:>8} "
              f"{macs_str} "
              f"{rank:>8.3f} {imgs:>8.1f}")

    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DenseNeXt Ablation Runner")
    parser.add_argument("--ablation", type=str, default=None,
                        help="Run a specific ablation by name")
    parser.add_argument("--quick", action="store_true",
                        help="Skip expensive feature diversity benchmarks")
    parser.add_argument("--list", action="store_true",
                        help="List available ablations and exit")
    args = parser.parse_args()

    if args.list:
        print("Available ablations:")
        for name in ABLATIONS:
            print(f"  - {name}")
        sys.exit(0)

    if args.ablation:
        if args.ablation not in ABLATIONS:
            print(f"Unknown ablation: '{args.ablation}'")
            print(f"Available: {list(ABLATIONS.keys())}")
            sys.exit(1)
        ablations = {args.ablation: ABLATIONS[args.ablation]}
    else:
        ablations = ABLATIONS

    run_ablations(ablations, quick=args.quick)
