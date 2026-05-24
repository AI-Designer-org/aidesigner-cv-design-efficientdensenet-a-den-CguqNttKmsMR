# DenseNeXt — Validation Suite

Comprehensive validation infrastructure for the DenseNeXt architecture (sub-10M fast DenseNet).

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run all tests
pytest test_model.py -v

# Run benchmarks
python benchmarks.py
python benchmarks.py --variant tiny --quick

# Run ablations
python run_ablations.py
python run_ablations.py --list          # List available ablations
python run_ablations.py --ablation no_csp

# Profile (requires CUDA for meaningful results)
python profile_model.py
python profile_model.py --variant tiny --device cpu
python profile_model.py --compare-densenet   # Requires torchvision
python profile_model.py --profile            # torch.profiler
```

## File Inventory

| File | Layer | Description |
|------|-------|-------------|
| `test_model.py` | Layer 1 | 45+ pytest tests: shapes, gradients, numerics, CV invariance, architecture correctness, config validation |
| `benchmarks.py` | Layer 2 | Synthetic CV benchmarks: feature diversity (SVD), translation stability, noise robustness, param efficiency, concat growth profile |
| `run_ablations.py` | Layer 3 | 14 single-field ablation configs with parameter/MAC/synthetic benchmark reporting |
| `profile_model.py` | Layer 4 | MAC measurement (fvcore), GPU throughput (torch.cuda.Event), peak memory, torch.profiler, DenseNet-121 comparison |
| `research_eval/scorecard.json` | Layer 5 | Machine-readable 6-dimension scoring (novelty, experimental coverage, theory, results, reproducibility, writing) |
| `research_eval/rubric.md` | Layer 5 | Human-readable scoring rubric with CV-specific research questions |
| `research_eval/experiment_coverage.md` | Layer 5 | Required vs implemented benchmarks/ablations/baselines with gap analysis |
| `research_eval/claim_grounding.md` | Layer 5 | Every research claim mapped to source files, test commands, or TODO: unverified |

## Test Selection

```bash
# Shape tests only
pytest test_model.py -v -k "shapes"

# Gradient flow tests
pytest test_model.py -v -k "gradient"

# Numerical stability
pytest test_model.py -v -k "numerics"

# CV invariance
pytest test_model.py -v -k "cv"

# Architecture correctness
pytest test_model.py -v -k "architectur"

# Parameter counts
pytest test_model.py -v -k "params"

# Stochastic depth
pytest test_model.py -v -k "stochastic"

# Fast subset (skip GPU-dependent tests)
pytest test_model.py -v -k "not bf16 and not fp16 and not memory"
```

## Ablation Catalog

| Ablation | Config Change | What It Tests |
|----------|--------------|---------------|
| `no_csp` | csp_ratio=1.0 | CSP necessity |
| `csp_07` | csp_ratio=0.7 | CSP ratio sensitivity |
| `csp_08` | csp_ratio=0.8 | CSP ratio sensitivity |
| `no_se` | se_ratio=0 | SE necessity |
| `se_r8` | se_ratio=8 | SE ratio sensitivity |
| `se_r16` | se_ratio=16 | SE ratio sensitivity |
| `no_drop_path` | drop_rate=0.0 | Stochastic depth necessity |
| `drop_rate_02` | drop_rate=0.2 | Stochastic depth sensitivity |
| `relu_activation` | activation="relu" | GELU vs ReLU |
| `bottleneck_192` | B=192 in blocks 3-4 | Bottleneck sensitivity |
| `bottleneck_320` | B=320 in blocks 3-4 | Bottleneck sensitivity |
| `batchnorm` | norm_type="batchnorm" | LayerNorm vs BatchNorm |
| `compression_075` | compression=0.75 | Transition compression sensitivity |
| `compression_025` | compression=0.25 | Transition compression sensitivity |

## Blocking Gaps (See research_eval/)

The validation infrastructure is complete but has not executed the critical experiments:

1. **No ImageNet training** — the core accuracy claim (≥72.6%) is untested
2. **No A100 throughput measurement** — the 2× throughput claim is unverified
3. **No training-based ablations** — all 14 ablations report only parameter/MAC deltas
4. **No RDNet-tiny/ConvNeXt-T comparison** — baselines are not integrated

See `research_eval/experiment_coverage.md` for full gap analysis and prioritized next experiments.
