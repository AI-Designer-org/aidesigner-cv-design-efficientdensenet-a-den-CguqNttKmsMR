"""
DenseNeXt — Profiling Script (Layer 4)

Measures:
  1. Parameter count and MACs via fvcore
  2. Forward/backward throughput via torch.cuda.Event
  3. Peak GPU memory via torch.cuda.max_memory_allocated
  4. Layer-wise timing via torch.profiler
  5. Training vs inference throughput comparison

Run with:
    python profile_model.py                              # Full profile on DenseNeXt-S
    python profile_model.py --variant tiny               # Profile DenseNeXt-T
    python profile_model.py --device cpu                 # CPU profiling
    python profile_model.py --profile                    # Also run torch.profiler
    python profile_model.py --compare-densenet           # Compare with DenseNet-121
"""

import argparse
import sys
import os
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "coder"))

from model import (
    DenseNeXtConfig,
    DenseNeXt,
    densenext_s,
    densenext_t,
    densenext_b,
    count_params,
)

try:
    import torch
    import torch.nn as nn
except ImportError:
    print("ERROR: PyTorch is required. Install with: pip install torch")
    sys.exit(1)


# =========================================================================
# 1. MAC Measurement
# =========================================================================

def measure_macs(
    model: nn.Module,
    input_size: tuple = (1, 3, 224, 224),
    verbose: bool = True,
) -> dict:
    """Measure MACs using fvcore (if available) or estimate.

    The MAC count is the standard multiply-accumulate operations
    for a single forward pass.

    Returns:
        dict with 'macs' (total) and 'macs_g' (in billions).
    """
    try:
        from fvcore.nn import FlopCountAnalysis, flop_count_table

        x = torch.randn(*input_size)
        flops = FlopCountAnalysis(model, x)

        if verbose:
            print("\n  ── Flop Count Table (top 15 operators) ──")
            # Get the table and print first 15 lines
            table = flop_count_table(flops, max_depth=3)
            for line in table.split("\n")[:18]:
                print(f"    {line}")

        total_macs = flops.total()
        return {"macs": total_macs, "macs_g": total_macs / 1e9}

    except ImportError:
        warnings.warn("fvcore not installed. Install with: pip install fvcore")
        # Rough estimate: 2 * params (forward-only FLOP estimate)
        params = count_params(model, verbose=False)
        estimated_macs = params * 2  # Very rough
        return {"macs": estimated_macs, "macs_g": estimated_macs / 1e9}


# =========================================================================
# 2. Throughput Benchmarking
# =========================================================================

def benchmark_throughput(
    model: nn.Module,
    batch_size: int = 64,
    n_warmup: int = 50,
    n_iters: int = 200,
    device: str = "cuda",
    mode: str = "forward",
    use_checkpoint: bool = False,
) -> dict:
    """Measure throughput using torch.cuda.Event for precise GPU timing.

    Args:
        model: The model to benchmark.
        batch_size: Batch size for throughput measurement.
        n_warmup: Number of warm-up iterations.
        n_iters: Number of timed iterations.
        device: 'cuda' or 'cpu'.
        mode: 'forward' (inference) or 'train' (forward + backward).
        use_checkpoint: Use gradient checkpointing (training only).

    Returns:
        dict with throughput metrics.
    """
    if device == "cuda" and not torch.cuda.is_available():
        print("  [WARN] CUDA not available, falling back to CPU")
        device = "cpu"

    model = model.to(device)
    if device == "cuda":
        model = model.bfloat16()  # Mixed precision by default

    model.train() if mode == "train" else model.eval()

    x = torch.randn(batch_size, 3, 224, 224, device=device)
    if device == "cuda":
        x = x.bfloat16()

    # Warmup
    for _ in range(n_warmup):
        if mode == "forward":
            with torch.no_grad():
                _ = model(x, use_checkpoint=use_checkpoint)
        else:
            logits = model(x, use_checkpoint=use_checkpoint)
            loss = logits.mean()
            loss.backward()

    # Synchronize before timing
    if device == "cuda":
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
    else:
        start = time.perf_counter()

    # Timed iterations
    for _ in range(n_iters):
        if mode == "forward":
            with torch.no_grad():
                _ = model(x, use_checkpoint=use_checkpoint)
        else:
            logits = model(x, use_checkpoint=use_checkpoint)
            loss = logits.mean()
            loss.backward()

    if device == "cuda":
        end_event.record()
        torch.cuda.synchronize()
        elapsed_ms = start_event.elapsed_time(end_event)  # milliseconds
        elapsed_sec = elapsed_ms / 1000
    else:
        elapsed_sec = time.perf_counter() - start

    images_per_sec = (batch_size * n_iters) / elapsed_sec
    ms_per_iter = (elapsed_sec / n_iters) * 1000

    return {
        "batch_size": batch_size,
        "n_iters": n_iters,
        "elapsed_sec": elapsed_sec,
        "images_per_sec": images_per_sec,
        "ms_per_iter": ms_per_iter,
        "device": device,
        "mode": mode,
        "use_checkpoint": use_checkpoint,
    }


# =========================================================================
# 3. GPU Memory Profiling
# =========================================================================

def profile_memory(
    model: nn.Module,
    batch_size: int = 128,
    device: str = "cuda",
    use_checkpoint: bool = False,
) -> dict:
    """Profile peak GPU memory during forward + backward.

    Uses torch.cuda.max_memory_allocated with reset before measurement.

    Returns:
        dict with peak memory (MB) for various configurations.
    """
    if device != "cuda" or not torch.cuda.is_available():
        return {"peak_memory_mb": None, "note": "CUDA unavailable"}

    torch.cuda.reset_peak_memory_stats()
    model = model.cuda().bfloat16().train()
    x = torch.randn(batch_size, 3, 224, 224, device="cuda", dtype=torch.bfloat16)

    # Forward + backward
    logits = model(x, use_checkpoint=use_checkpoint)
    loss = logits.mean()
    loss.backward()

    peak_bytes = torch.cuda.max_memory_allocated()
    peak_mb = peak_bytes / (1024 * 1024)

    # Also measure forward-only memory
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    with torch.no_grad():
        _ = model(x, use_checkpoint=False)
    peak_forward_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    return {
        "peak_train_mb": peak_mb,
        "peak_forward_mb": peak_forward_mb,
        "batch_size": batch_size,
        "use_checkpoint": use_checkpoint,
    }


# =========================================================================
# 4. torch.profiler Trace
# =========================================================================

def run_profiler(
    model: nn.Module,
    device: str = "cuda",
    steps: int = 5,
):
    """Run torch.profiler and print top time/memory consumers.

    Only available on CUDA. Falls back to CPU profiler otherwise.
    """
    if device == "cuda" and torch.cuda.is_available():
        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
        sort_key = "cuda_memory_usage"
    else:
        activities = [torch.profiler.ProfilerActivity.CPU]
        sort_key = "self_cpu_time_total"

    model = model.to(device).train()
    x = torch.randn(4, 3, 224, 224, device=device)

    print(f"\n  ── torch.profiler ({device}, {steps} steps) ──")

    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=(device == "cuda"),
        with_stack=False,
    ) as prof:
        for step in range(steps):
            with torch.profiler.record_function(f"step_{step}"):
                logits = model(x, use_checkpoint=False)
                loss = logits.mean()
                loss.backward()

    # Print top consumers by the sort key
    print(prof.key_averages().table(sort_by=sort_key, row_limit=15))

    # Estimate FLOPs
    params = count_params(model, verbose=False)
    # Kaplan et al.: training FLOPs ≈ 6 × params × tokens
    # Here we use a simpler estimate: 6 × params × (H×W) correction
    # For forward-only: ~2 × params
    forward_flops_est = 2 * params
    train_flops_est = 6 * params
    print(f"  Est. forward FLOPs: {forward_flops_est / 1e9:.2f}G  (2× params)")
    print(f"  Est. training FLOPs: {train_flops_est / 1e9:.2f}G  (6× params per Kaplan et al.)")

    return prof


# =========================================================================
# 5. DenseNet-121 Comparison (if available)
# =========================================================================

def compare_with_densenet121(
    model: nn.Module,
    batch_size: int = 64,
    device: str = "cuda",
    n_warmup: int = 20,
    n_iters: int = 100,
) -> dict:
    """Compare throughput and memory with a DenseNet-121 baseline.

    Uses torchvision's DenseNet-121 implementation.

    Returns:
        dict with throughput and memory comparisons.
    """
    try:
        from torchvision.models import densenet121
    except ImportError:
        print("  [WARN] torchvision not available for DenseNet-121 comparison")
        return {}

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    print("\n  ── DenseNet-121 Comparison ──")

    # Build reference DenseNet-121
    ref_model = densenet121(weights=None, num_classes=1000)
    ref_params = count_params(ref_model, verbose=False)
    print(f"  DenseNet-121 params: {ref_params / 1e6:.2f}M")

    # Throughput comparison
    print(f"\n  Throughput comparison (batch={batch_size}, {device}, bf16):")
    for name, m in [("DenseNeXt-S", model), ("DenseNet-121", ref_model)]:
        result = benchmark_throughput(
            m, batch_size=batch_size, n_warmup=max(10, n_warmup),
            n_iters=max(50, n_iters), device=device, mode="forward",
        )
        speedup = "(baseline)" if "121" in name else ""
        if "121" not in name and "speedup" not in locals():
            baseline_imgs = result["images_per_sec"]
            speedup = ""
        elif "121" in name:
            baseline_imgs = result["images_per_sec"]
            speedup = ""
        else:
            ratio = result["images_per_sec"] / baseline_imgs if baseline_imgs > 0 else 0
        print(f"    {name:<16}: {result['images_per_sec']:.0f} img/s  "
              f"{result['ms_per_iter']:.1f} ms/iter  "
              f"(batch={result['batch_size']})")

    return {}


# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="DenseNeXt Profiling Suite")
    parser.add_argument("--variant", choices=["tiny", "small", "base"],
                        default="small", help="Model variant to profile")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda",
                        help="Target device")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size for throughput/memory tests")
    parser.add_argument("--profile", action="store_true",
                        help="Run torch.profiler (slower)")
    parser.add_argument("--compare-densenet", action="store_true",
                        help="Compare throughput with DenseNet-121")
    parser.add_argument("--warmup", type=int, default=50,
                        help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=200,
                        help="Timed iterations")
    args = parser.parse_args()

    builders = {
        "tiny": densenext_t,
        "small": densenext_s,
        "base": densenext_b,
    }

    print("=" * 65)
    print(f"  DenseNeXt-{args.variant.upper()} — Profiling Suite")
    print(f"  Device: {args.device}")
    print(f"  Batch size: {args.batch_size}")
    print("=" * 65)

    model = builders[args.variant]()
    model_params = count_params(model, verbose=False)
    print(f"\n  Model: DenseNeXt-{args.variant.upper()}")
    print(f"  Parameters: {model_params:,} ({model_params/1e6:.2f}M)")

    # 1. MAC measurement
    print("\n── [1] MAC Measurement ──")
    macs = measure_macs(model, verbose=True)
    print(f"  Total MACs: {macs['macs']:,} ({macs['macs_g']:.2f}G)")

    # 2. Throughput (forward)
    print("\n── [2] Throughput (forward / inference) ──")
    fwd_result = benchmark_throughput(
        model, batch_size=args.batch_size,
        n_warmup=args.warmup, n_iters=args.iters,
        device=args.device, mode="forward",
    )
    print(f"  {fwd_result['images_per_sec']:.0f} images/sec  "
          f"({fwd_result['ms_per_iter']:.1f} ms/iter)")

    # 3. Throughput (training)
    print("\n── [3] Throughput (train: fwd + bwd) ──")
    if args.device != "cpu":
        train_result = benchmark_throughput(
            model, batch_size=max(16, args.batch_size // 2),
            n_warmup=max(10, args.warmup // 2),
            n_iters=max(50, args.iters // 2),
            device=args.device, mode="train",
        )
        print(f"  {train_result['images_per_sec']:.0f} images/sec  "
              f"({train_result['ms_per_iter']:.1f} ms/iter)  "
              f"(batch={train_result['batch_size']})")

        # Training with checkpointing
        print("\n── [4] Throughput (train + gradient checkpoint) ──")
        cp_result = benchmark_throughput(
            model, batch_size=max(16, args.batch_size // 2),
            n_warmup=max(10, args.warmup // 2),
            n_iters=max(50, args.iters // 2),
            device=args.device, mode="train", use_checkpoint=True,
        )
        print(f"  {cp_result['images_per_sec']:.0f} images/sec  "
              f"({cp_result['ms_per_iter']:.1f} ms/iter)  "
              f"(batch={cp_result['batch_size']}, checkpointing)")

    # 4. GPU Memory (CUDA only)
    print("\n── [5] GPU Memory ──")
    mem = profile_memory(
        model, batch_size=args.batch_size,
        device=args.device,
    )
    if mem.get("peak_train_mb"):
        print(f"  Peak (fwd+bwd):  {mem['peak_train_mb']:.0f} MB  "
              f"(batch={mem['batch_size']})")
        print(f"  Peak (fwd only): {mem['peak_forward_mb']:.0f} MB  "
              f"(batch={mem['batch_size']})")
    else:
        print("  (CUDA required for memory profiling)")

    # 5. torch.profiler (optional)
    if args.profile:
        print("\n── [6] torch.profiler ──")
        run_profiler(model, device=args.device)

    # 6. DenseNet-121 comparison (optional)
    if args.compare_densenet:
        print("\n── [7] DenseNet-121 Comparison ──")
        compare_with_densenet121(
            model, batch_size=args.batch_size,
            device=args.device, n_warmup=args.warmup, n_iters=args.iters,
        )

    print("\n" + "=" * 65)
    print("  Profiling complete.")
    print("=" * 65)


if __name__ == "__main__":
    main()
