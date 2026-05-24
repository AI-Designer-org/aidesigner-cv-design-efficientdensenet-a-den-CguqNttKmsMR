# DenseNeXt

Fast Dense Networks with Adaptive-Bottleneck Dense Layers (ABDL) and Cross-Stage Partial (CSP) aggregation — a sub-10M parameter DenseNet variant designed for training throughput 2x that of DenseNet-121.

DenseNeXt addresses the root cause of DenseNet's slow training: the per-layer convolution cost grows linearly with accumulated input channels (`C_in`). The fixed-bottleneck Adaptive-Bottleneck Dense Layer (ABDL) decouples spatial mixing cost from `C_in`, and the Cross-Stage Partial (CSP) split halves the effective channel growth per block. Combined with LayerNorm (eliminating sync-BN overhead), depthwise separable convolutions at a fixed bottleneck width, and a modern training recipe, DenseNeXt targets ≥72.6% ImageNet top-1 accuracy at approximately 60% of the FLOPs of DenseNet-121.

> **Status:** Implementation and validation infrastructure are complete. Core correctness claims (parameter counts, tensor shapes, gradient flow, numerical stability) are verified. Performance claims (ImageNet accuracy, training throughput, peak memory) are **not yet measured** — see [BENCHMARKS.md](docs/BENCHMARKS.md) and the research-evaluation sections for details.

## Highlights

- **Adaptive-Bottleneck Dense Layer (ABDL)** — Fixed bottleneck dimension `B` (128–256) decouples depthwise convolution cost from input channel count, eliminating the `O(C_in)` scaling of standard DenseNet bottleneck layers. See [ARCHITECTURE.md#3-the-core-component](docs/ARCHITECTURE.md#3-the-core-component).

- **Cross-Stage Partial (CSP) aggregation** — Each block's input is split 50/50 along channels; one half feeds dense layers while the other bypasses via identity. This halves per-layer compute without reducing output channel count. See [ARCHITECTURE.md#32-cross-stage-partial-csp-dense-block](docs/ARCHITECTURE.md#32-cross-stage-partial-csp-dense-block).

- **60% of DenseNet-121 FLOPs** — DenseNeXt-S (6.3M params) requires ~1.67 GMACs vs ~2.8 GMACs for DenseNet-121 (8.0M params). Estimated combined throughput gain from MAC reduction, LN over BN, and CSP halving: ~2.0x. See [BENCHMARKS.md](#benchmarks).

- **All variants under 10M parameters** — Verified: Tiny (1.75M), Small (6.34M), Base (7.01M). See `pytest test_model.py -k "under_limit"`.

## Quick start

```bash
pip install -r requirements.txt
python smoke_test.py                  # runs all component + model tests
pytest test_model.py -v               # 45+ pytest tests
python benchmarks.py --quick          # synthetic benchmarks (CPU)
python run_ablations.py --list        # list all 14 ablation configs
```

## Repository layout

```
coder/
  model.py         — DenseNeXtConfig, DenseNeXt model assembly, model presets (T/S/B), count_params
  backbone.py      — DenseNeXtLayer (ABDL), DenseCSPBlock, DenseNeXtStem, Transition
  head.py          — DenseNeXtHead (classification head)
  layers.py        — LayerNorm2d, SEBlock, DropPath (stochastic depth)
  smoke_test.py    — standalone smoke tests
validator/
  test_model.py    — 45+ pytest tests: shapes, gradients, numerics, CV invariance, config
  benchmarks.py    — synthetic benchmarks: feature diversity (SVD), translation stability,
                     noise robustness, parameter efficiency, concat growth profile
  run_ablations.py — 14 single-field ablation configs (params/MAC/synthetic deltas only)
  profile_model.py — MAC measurement (fvcore), GPU throughput, peak memory, DenseNet-121 compare
  research_eval/   — scorecard, claim grounding, experiment coverage, rubric
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — design, inductive biases, shape evolution, design decisions, known limitations
- [docs/TRAINING.md](docs/TRAINING.md) — reproduction, training recipe, hyperparameters, troubleshooting
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — synthetic benchmarks, ablation parameter deltas, profiling, research-evaluation status
- [docs/API.md](docs/API.md) — module-level API reference with shape contracts

## Citation

```bibtex
@misc{densenext2026,
  title  = {DenseNeXt: Fast Dense Networks with Adaptive-Bottleneck Dense Layers},
  author = {TODO},
  year   = {2026},
  note   = {Generated via ml-designer pipeline}
}
```

## Known limitations

- **Accuracy and throughput claims are unverified** — no ImageNet training run or A100 throughput measurement has been performed. See [BENCHMARKS.md](docs/BENCHMARKS.md#research-quality-evaluation) for details.
- **RDNet-tiny and ConvNeXt-T baselines not integrated** — comparison requires porting external codebases.
- **Recalibrated Transition not implemented** — the architecture uses standard AvgPool transitions; the SE-based transition variant is deferred.
- **Training script not included** — the training recipe is documented in [TRAINING.md](docs/TRAINING.md) but not codified as a runnable script.
- **Depthwise conv throughput on non-A100 GPUs** — DW convolutions may be less efficient on V100/T4; see ARCHITECTURE.md risk analysis.
