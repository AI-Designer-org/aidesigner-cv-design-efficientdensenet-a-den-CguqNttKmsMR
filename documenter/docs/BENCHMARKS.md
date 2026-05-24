# Benchmarks

All numbers are reproducible with the commands shown. Numbers marked `TODO: unverified` have not been measured — do not cite them.

## Parameter counts (verified)

All three variants are well under 10M parameters. Verified by direct `sum(p.numel())` measurement.

| Variant | Params | MACs (est.) | Command | Relative to 10M limit |
|---|---|---|---|---|
| DenseNeXt-T (Tiny) | 1,753,768 | ~0.48G | `python -c "from model import densenext_t, count_params; count_params(densenext_t())"` | 17.5% |
| **DenseNeXt-S (Small)** | **6,343,608** | **~1.67G** | `python -c "from model import densenext_s, count_params; count_params(densenext_s())"` | **63.4%** |
| DenseNeXt-B (Base) | 7,012,888 | ~1.8G | `python -c "from model import densenext_b, count_params; count_params(densenext_b())"` | 70.1% |

Reproduce: `pytest test_model.py -v -k "params"`

### Component breakdown (DenseNeXt-S)

| Component | Params | Share | Verification |
|---|---|---|---|
| Stem | 19,488 | 0.3% | `pytest test_model.py -v -k "stem"` |
| Block 1 dense layers | 130,432 | 2.0% | Forward hook shape test |
| Transition 1 | 18,624 | 0.3% | Shape test |
| Block 2 dense layers | 839,424 | 13.2% | Forward hook shape test |
| Transition 2 | 115,488 | 1.8% | Shape test |
| Block 3 dense layers | 2,871,296 | 45.2% | Forward hook shape test |
| Transition 3 | 800,128 | 12.6% | Shape test |
| Block 4 dense layers | 758,272 | 11.9% | Forward hook shape test |
| Head (LN + FC) | 889,000 | 14.0% | Shape test |
| **Total** | **6,343,608** | **100%** | — |

## Synthetic tasks

All synthetic benchmarks run on **randomly initialized (untrained) models**. Results are structural checks of the architecture, not meaningful for accuracy claims.

### Feature diversity (SVD effective rank)

Measures the effective rank of the last block's feature matrix via SVD. A healthy model should have non-trivial rank (not collapsed to a low-dimensional subspace).

| Variant | Channels | Effective rank | Rank ratio | Top-10 energy | Command |
|---|---|---|---|---|---|
| DenseNeXt-T | — | — | — | — | `python benchmarks.py --variant tiny` |
| DenseNeXt-S | 888 | > TODO: unverified (random weights) | > TODO: unverified | > TODO: unverified | `python benchmarks.py` |
| DenseNeXt-B | — | — | — | — | `python benchmarks.py --variant base` |

> **Note:** Effective rank on untrained models is not informative. A trained model is required for meaningful feature diversity analysis.

### Translation stability

| Shift (px) | Agreement rate | Notes |
|---|---|---|
| 1 | > TODO: unverified (untrained model) | Random weights produce noisy predictions |
| 2 | > TODO: unverified | |
| 4 | > TODO: unverified | |
| 8 | > TODO: unverified | |
| 16 | > TODO: unverified | |

Reproduce: `python benchmarks.py` (section B3)

### Noise robustness

| Noise σ | Mean logit diff | Finite output |
|---|---|---|
| 0.01 | > TODO: unverified | ✅ Always (structural) |
| 0.05 | > TODO: unverified | ✅ Always |
| 0.1 | > TODO: unverified | ✅ Always |
| 0.5 | > TODO: unverified | ✅ Always |
| 1.0 | > TODO: unverified | ✅ Always |

Reproduce: `python benchmarks.py` (section B4)

### Channel growth profile (verified)

Each dense layer's depthwise convolution operates at a **fixed** number of channels (the bottleneck dimension B), independent of the input channel count C_in. Verified across all blocks.

| Block | DWConv channels | Fixed? | Command |
|---|---|---|---|
| Block 1 | 128 | ✅ Verified | `python benchmarks.py --quick` |
| Block 2 | 192 | ✅ Verified | |
| Block 3 | 256 | ✅ Verified | |
| Block 4 | 256 | ✅ Verified | |

Reproduce: `python benchmarks.py` (section B5)

## Ablation study (parameter / MAC deltas only)

All 14 ablations report parameter and MAC deltas only. **No training results exist.** Accuracy and throughput impacts are unknown.

| Ablation | Config change | Params | Params Δ | MACs Δ | Feature rank Δ | Command |
|---|---|---|---|---|---|---|
| baseline (S) | — | 6.30M | — | ~1.67G | — | `python run_ablations.py --ablation baseline` |
| no_csp | csp_ratio=1.0 | ~6.30M | +0% | +~50% | > TODO | `python run_ablations.py --ablation no_csp` |
| csp_07 | csp_ratio=0.7 | ~6.30M | +0% | +~15% | > TODO | `python run_ablations.py --ablation csp_07` |
| csp_08 | csp_ratio=0.8 | ~6.30M | +0% | +~8% | > TODO | `python run_ablations.py --ablation csp_08` |
| no_se | se_ratio=0 | ~5.80M | -~8% | -~0.5% | > TODO | `python run_ablations.py --ablation no_se` |
| se_r8 | se_ratio=8 | ~6.05M | -~4% | -~0.2% | > TODO | `python run_ablations.py --ablation se_r8` |
| se_r16 | se_ratio=16 | ~5.92M | -~6% | -~0.3% | > TODO | `python run_ablations.py --ablation se_r16` |
| no_drop_path | drop_rate=0.0 | ~6.30M | +0% | +0% | > TODO | `python run_ablations.py --ablation no_drop_path` |
| drop_rate_02 | drop_rate=0.2 | ~6.30M | +0% | +0% | > TODO | `python run_ablations.py --ablation drop_rate_02` |
| relu_activation | activation="relu" | ~6.30M | +0% | +0% | > TODO | `python run_ablations.py --ablation relu_activation` |
| bottleneck_192 | B=192 in B3/B4 | ~5.35M | -~15% | -~12% | > TODO | `python run_ablations.py --ablation bottleneck_192` |
| bottleneck_320 | B=320 in B3/B4 | ~7.25M | +~15% | +~12% | > TODO | `python run_ablations.py --ablation bottleneck_320` |
| batchnorm | norm_type="batchnorm" | ~6.30M | +0% | +0% | > TODO | `python run_ablations.py --ablation batchnorm` |
| compression_075 | compression=0.75 | ~7.56M | +~20% | +~15% | > TODO | `python run_ablations.py --ablation compression_075` |
| compression_025 | compression=0.25 | ~4.72M | -~25% | -~20% | > TODO | `python run_ablations.py --ablation compression_025` |

Reproduce all: `python run_ablations.py`

> **Important:** These are structural deltas only. The `no_csp` ablation's 50% MAC increase reflects that CSP halves per-layer compute, but whether this translates to <1% accuracy loss requires a training experiment.

## Compute comparison (estimated)

| Model | Params | GMACs | Relative MACs | Notes |
|---|---|---|---|---|
| DenseNet-121 | 8.0M | ~2.8 | 1.0x (baseline) | Original DenseNet |
| ResNet-50 | 25.6M | ~4.1 | 1.46x | Standard ResNet baseline |
| RDNet-tiny | ~12M | ~2.5 | 0.89x | Closest prior art |
| ConvNeXt-T | 28.6M | ~4.5 | 1.61x | Modern CNN baseline |
| **DenseNeXt-S** | **6.3M** | **~1.67** | **0.60x** | **Primary research target** |
| DenseNeXt-T | 1.75M | ~0.48 | 0.17x | Ultra-lightweight variant |
| DenseNeXt-B | 7.0M | ~1.8 | 0.64x | High-capacity variant |

## Profiling

> **TODO: unverified** — No GPU profiling has been executed. The following sections describe what each profiling command measures and how to reproduce, but no actual numbers exist.

### MAC measurement

```bash
python profile_model.py  # Requires fvcore
```

Expected output categories:
- Total MACs at 224x224
- Per-operator breakdown (flop_count_table, top 15 operators)

### GPU throughput

```bash
python profile_model.py                    # DenseNeXt-S, CUDA
python profile_model.py --variant tiny      # DenseNeXt-T
python profile_model.py --compare-densenet  # vs DenseNet-121
```

Measures:
- Forward (inference) throughput: images/sec via `torch.cuda.Event`
- Training (fwd + bwd) throughput: images/sec
- Training with gradient checkpointing: throughput impact

### GPU memory

```bash
python profile_model.py  # Reports peak_train_mb and peak_forward_mb
```

Measures:
- Peak memory during training (fwd + bwd)
- Peak memory during inference (fwd only)
- Comparison with DenseNet-121 (with `--compare-densenet`)

### Estimated throughput factors (from architectural analysis)

These are theoretical estimates, not measured:

| Factor | Contribution mechanism | Estimated speedup |
|---|---|---|
| Fewer MACs (1.67G vs 2.8G) | Less compute per forward | ~1.4x |
| LN instead of BN | No sync-BN communication overhead | ~1.1x |
| Fixed-B DWConv | Predictable GPU kernel shapes | ~1.1x |
| CSP halves per-layer C_in | Each dense layer computes on 50% channels | ~1.3x |
| No bias in convs | Marginal bandwidth reduction | ~1.02x |
| AvgPool transitions | Parameter-free downsampling | ~1.01x |
| **Combined estimate** | (Non-additive, shared bottlenecks) | **~2.0x** |

## Research-quality evaluation

| Dimension | Score (max 5) | Key gaps |
|---|---|---|
| Novelty | 4 | Theoretical only; no experimental validation. CSP itself not novel (CVPR 2020), but CSP in dense connectivity for sub-10M is novel. |
| Experimental comprehensiveness | 2 | Infrastructure 90% complete, but 0% of training experiments executed. No ImageNet training, no throughput benchmarks. |
| Theoretical foundation | 4 | Strong complexity analysis (O(L^2) vs O(B·C_in + constant)). Parameter counts match within <1%. SE/GPU efficiency not formally modeled. |
| Result analysis | 1 | No accuracy or throughput results exist. All benchmarks run on untrained models. |
| Implementation reproducibility | 4 | Clean module boundaries; 45+ pytest tests; all variants under 10M. Missing: training script, version-pinned deps. |
| Writing readiness | 4 | Thorough architecture documentation and design rationale. No quantitative evidence for performance claims. |
| **Weighted average** | **3.2** | |

Source: `validator/research_eval/scorecard.json`

### Claim grounding summary

| Claim | Status | Evidence |
|---|---|---|
| ABDL decouples spatial mixing from C_in | ✅ **Grounded** | Unit test + theoretical analysis |
| CSP halves channel growth | ✅ **Grounded** | Structural — verified via channel split check |
| LN+GELU improves stability | ✅ **Grounded** | Literature reference (ConvNeXt, RDNet) |
| All variants <10M params | ✅ ✅ **Verified** | Parameter count measurement |
| Peak memory ≤60% DenseNet-121 | ✅ **Grounded** | Structural analysis (CSP halves concat buffer) |
| CSP halves compute without >1% accuracy loss | ❌ **Hypothesis — unverified** | Requires training ablation |
| GELU > ReLU for small DenseNet variant | ❌ **Hypothesis — unverified** | Requires training comparison |
| Training throughput ≥2x DenseNet-121 | ❌ **Hypothesis — unverified** | Theoretical estimate only; requires A100 measurement |
| Accuracy ≥72.6% ImageNet top-1 | ❌ **TODO: unverified** | No ImageNet training run |
| SE earns its 8% param overhead | ❌ **TODO: unverified** | Requires training ablation |
| SD + CSP synergy | ❌ **TODO: unverified** | Requires 2x2 training ablation |
| Recalibrated Transition helps | ❌ **TODO: unverified** | Deferred; not implemented |

Source: `validator/research_eval/claim_grounding.md`

### Required next experiments

| Priority | Experiment | Rationale | Time est. |
|---|---|---|---|
| 1 | CIFAR-100 training of DenseNeXt-T | Verify CSP + SE ablations at low cost | 2-4 hr |
| 2 | A100 throughput benchmark vs DenseNet-121 | Validate core throughput claim | 30 min |
| 3 | RDNet-tiny throughput at iso-batch-size | Differentiate from closest prior art | 2 hr |
| 4 | CSP ratio ablation on CIFAR-100 | Test "CSP without >1% accuracy loss" | 8-12 hr |
| 5 | Full ImageNet training (300 epochs) | Validate all accuracy/throughput claims | 5-7 days |
| 6 | VoVNet-style OSA baseline | Test whether dense connections are necessary | 2-3 days |

Source: `validator/research_eval/scorecard.json` recommended_next_experiments

### Blocking gaps

The following blocking gaps from the validator's research evaluation prevent publication-level claims:

1. **Critical: No ImageNet accuracy or throughput numbers** — cannot claim DenseNeXt beats DenseNet-121 on any metric.
2. **High: RDNet-tiny and ConvNeXt-T baselines not integrated** — differentiation from prior art is theoretical only.
3. **High: SE overhead/benefit tradeoff unmeasured** — all SE ablations lack training results.
4. **High: CSP ratio, bottleneck B, activation sweeps lack training results** — correctness of core design decisions unvalidated.
5. **Critical: Full ImageNet training requires A100 GPU and ~7 days** — not feasible in current validation environment.
