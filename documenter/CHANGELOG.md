# Changelog

## [0.1.0] — 2026-05-24

### Added
- Initial implementation of **DenseNeXt** — a fast DenseNet variant with Adaptive-Bottleneck Dense Layers (ABDL) and Cross-Stage Partial (CSP) aggregation.
- Three model variants: **DenseNeXt-T** (1.75M params), **DenseNeXt-S** (6.3M params, primary research target), **DenseNeXt-B** (7.0M params) — all under 10M parameters.
- `DenseNeXtConfig` dataclass with validation, presets (`tiny`, `small`, `base`), and configurable architecture parameters.
- **Core components:** `DenseNeXtLayer` (ABDL with fixed-B bottleneck, depthwise conv, SE channel attention, post-projection LN), `DenseCSPBlock` (CSP split with gradient checkpointing), `DenseNeXtStem` (two-layer stride-2 conv stem), `Transition` (LN+GELU+Conv1x1+AvgPool compression), `DenseNeXtHead` (LN+GAP+FC classifier).
- **Primitive layers:** `LayerNorm2d` (ConvNeXt-style channel-wise LN), `SEBlock` (squeeze-and-excitation), `DropPath` (stochastic depth).
- Full unit test suite (45+ pytest tests):
  - Shape correctness for all components and full model variants
  - Gradient flow verification (all params receive non-None, finite gradients)
  - Numerical stability (bfloat16, fp16, extreme inputs, zero inputs, constant inputs)
  - CV invariance tests (translation robustness, orientation sensitivity, channel permutation, brightness robustness)
  - Architecture correctness (CSP split, bottleneck independence, checkpointing equivalence, channel growth)
  - Config validation (boundary conditions, bad values rejected)
  - Parameter count verification (all variants < 10M)
  - Stochastic depth behavior (train/eval mode, zero-prob identity)
- Domain-specific CV benchmarks:
  - Feature diversity (SVD effective rank of last-block features)
  - Translation stability (prediction agreement under pixel shifts)
  - Noise robustness (logit changes under input noise)
  - Parameter efficiency (params, MACs, params/MAC ratio)
  - Concat growth profile (linear channel growth verification, fixed DWConv channels)
  - Forward speed (CPU sanity check)
- Ablation runner with 14 single-field ablation configs:
  - CSP ratio sweep (0.5, 0.7, 0.8, 1.0)
  - SE ratio sweep (4, 8, 16, off)
  - Stochastic depth sweep (0.0, 0.1, 0.2)
  - Bottleneck B sweep (192, 256, 320)
  - Activation sweep (GELU, ReLU)
  - Normalization sweep (LayerNorm, BatchNorm)
  - Compression sweep (0.25, 0.5, 0.75)
- Profiling infrastructure:
  - MAC measurement via fvcore
  - GPU throughput benchmarking (torch.cuda.Event)
  - Peak GPU memory profiling
  - DenseNet-121 comparison script (requires torchvision)
  - torch.profiler integration
- Research evaluation:
  - Scorecard (6-dimension scoring: novelty 4/5, experimental 2/5, theory 4/5, results 1/5, reproducibility 4/5, writing 4/5)
  - Claim grounding mapping (12 claims tracked, 6 grounded, 4 hypothesis, 2 TODO)
  - Experiment coverage analysis (baselines, evaluations, ablations, synthetic benchmarks)
  - Rubric with CV-specific research questions

### Documentation
- README with highlights, quick start, repository layout, and citation.
- ARCHITECTURE.md with motivation, ASCII diagram, equations, shape evolution table, 9 design decisions with alternatives, CV domain-specific section, known limitations.
- TRAINING.md with environment setup, default hyperparameters with rationale, recommended training recipe (AdamW, Cosine LR, 300 epochs, RandAugment+Mixup+CutMix), expected behavior table, and troubleshooting guide.
- BENCHMARKS.md with verified parameter counts, synthetic benchmarks, ablation parameter/MAC deltas, compute comparison, profiling description, research-quality evaluation with claim grounding and blocking gaps.
- API.md with every public class, function, constructor signature, method signature with shape contracts.

### Known gaps
- **No ImageNet training run** — accuracy target (≥72.6%) and throughput claim (≥2x DenseNet-121) are unverified.
- **No A100 throughput measurement** — profiling scripts exist but require A100 GPU.
- **No RDNet-tiny or ConvNeXt-T comparison** — baselines not integrated.
- **No training-based ablation results** — all 14 ablations report only parameter/MAC deltas.
- **Recalibrated Transition not implemented** — deferred for future work.
- **Training script not codified** — recipe documented but not packaged as a runnable training loop.
