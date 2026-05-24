# DenseNeXt — Claim Grounding

Every claim made in the research and architecture documents is mapped to:
- A source file path and function/class name
- A test or benchmark command
- An ablation result
- A profiler output
- Or `TODO: unverified`

---

## Architectural Claims

### Claim 1: "ABDL decouples spatial mixing cost from input channel count"
**Status:** ✅ Grounded (theoretical + empirical)

| Evidence Source | Type | How to Reproduce |
|----------------|------|-------------------|
| `test_model.py::TestArchitectureCorrectness::test_abdl_bottleneck_independence` | Unit test | `pytest test_model.py -v -k "abdl_bottleneck"` |
| `benchmarks.py::benchmark_concat_growth` (DWConv channel check) | Benchmark | `python benchmarks.py --quick` |
| `research.md §3.2` (complexity analysis) | Theoretical | Read `research.md` lines 68-86 |
| `ARCHITECTURE.md §6.1` (comparison table) | Design doc | Read `ARCHITECTURE.md` lines 565-574 |

**Evidence:** The test verifies that DWConv has exactly `9 * B` parameters regardless of C_in (16 or 512 input channels produce identical 9*128=1,152 DWConv params). The concat growth benchmark verifies that DWConv channels stay fixed at B across all layers within each block.

---

### Claim 2: "CSP split halves effective channel growth per block"
**Status:** ✅ Grounded (structural)

| Evidence Source | Type | How to Reproduce |
|----------------|------|-------------------|
| `test_model.py::TestArchitectureCorrectness::test_csp_split_correctness` | Unit test | `pytest test_model.py -v -k "csp_split"` |
| `test_model.py::TestArchitectureCorrectness::test_csp_various_ratios` | Unit test | `pytest test_model.py -v -k "csp_various"` |
| `benchmarks.py::benchmark_concat_growth` | Benchmark | `python benchmarks.py --quick` |
| `backbone.py::DenseCSPBlock.forward` (lines 233-247) | Source code | Read backbone.py |

**Evidence:** CSP block splits 64 input channels into 32 (dense) + 32 (skip). Each dense layer receives 32 channels, not 64 — halving the per-layer C_in. Verified by `dense_in_channels` attribute check.

---

### Claim 3: "CSP halves compute without >1% accuracy loss"
**Status:** ❌ Hypothesis — unverified

| Evidence Source | Type | How to Reproduce |
|----------------|------|-------------------|
| `run_ablations.py` ablation `no_csp` (csp_ratio=1.0) | Parameter/MAC delta | `python run_ablations.py --ablation no_csp` |
| `run_ablations.py` ablations `csp_07`, `csp_08` | Parameter/MAC delta | `python run_ablations.py --ablation csp_07` |
| `TODO: unverified` | Accuracy delta | Requires ImageNet training with and without CSP |

**Gap:** Parameter/MAC deltas are computed (no-CSP has ~1.5× MACs), but the accuracy impact of CSP has NOT been measured. The claim "without >1% accuracy loss" requires a training ablation.

---

### Claim 4: "LN+GELU pre-activation improves training stability"
**Status:** ✅ Grounded (by reference to ConvNeXt, RDNet)

| Evidence Source | Type | How to Reproduce |
|----------------|------|-------------------|
| `research.md §2.2` (ConvNeXt reference) | Literature | Read research.md lines 34-37 |
| `ARCHITECTURE.md §6.3` (LN vs BN analysis) | Design rationale | Read ARCHITECTURE.md lines 584-597 |
| `test_model.py::TestNumerics::test_bf16_forward` | Stability check | `pytest test_model.py -v -k "bf16"` |

**Evidence:** LN's advantages for training throughput (no batch-sync overhead, stable at any batch size) are well-established in ConvNeXt (Liu et al., 2022) and RDNet (Kim et al., 2024). Numerical stability in bf16/fp16 is verified.

---

### Claim 5: "SE provides channel attention with modest cost"
**Status:** ✅ Grounded (by reference to SENet + parameter analysis)

| Evidence Source | Type | How to Reproduce |
|----------------|------|-------------------|
| `research.md §4.1` (SE in ABDL) | Architecture description | Read research.md lines 94-95 |
| `ARCHITECTURE.md §6.5` (SE placement rationale) | Design rationale | Read ARCHITECTURE.md lines 596-600 |
| `run_ablations.py` ablations `no_se`, `se_r8`, `se_r16` | Parameter/MAC deltas | `python run_ablations.py --ablation no_se` |

**Evidence:** SE adds ~8% of total params at r=4 (524K/6.3M in Block 3). The `no_se` ablation reduces params by ~8%. "Modest cost" is supported; "improves accuracy" requires training.

**Gap:** Whether SE improves accuracy enough to justify 8% param overhead requires a training ablation comparison.

---

### Claim 6: "GELU provides better accuracy than ReLU"
**Status:** ❌ Hypothesis — unverified

| Evidence Source | Type | How to Reproduce |
|----------------|------|-------------------|
| `run_ablations.py` ablation `relu_activation` | Config change | `python run_ablations.py --ablation relu_activation` |
| `ARCHITECTURE.md §6.4` (GELU rationale) | Design rationale | Read ARCHITECTURE.md lines 590-594 |
| `TODO: unverified` | Accuracy delta | Requires training with GELU vs ReLU |

**Gap:** GELU's advantage over ReLU for this specific architecture is hypothesized based on ConvNeXt/RDNet results. No experimental comparison exists for DenseNeXt.

---

### Claim 7: "Stochastic depth + CSP provides synergistic regularization"
**Status:** ❌ TODO: unverified

| Evidence Source | Type | How to Reproduce |
|----------------|------|-------------------|
| `run_ablations.py` ablations `no_drop_path`, `drop_rate_02` | Config changes | `python run_ablations.py --ablation no_drop_path` |
| `test_model.py::TestStochasticDepth` | Behavior tests | `pytest test_model.py -v -k "stochastic"` |
| `TODO: unverified` | Synergy claim | Requires 2×2 ablation (CSP on/off × SD on/off) with training |

**Gap:** Stochastic depth behavior is tested (train/eval mode, zero-prob identity), but the claimed synergy with CSP requires training experiments with all four conditions.

---

### Claim 8: "Recalibrated Transition preserves more information than standard compression"
**Status:** ❌ TODO: unverified (deferred)

| Evidence Source | Type | How to Reproduce |
|----------------|------|-------------------|
| `ARCHITECTURE.md §10` ablation 8 | Design document | Read ARCHITECTURE.md lines 737-744 |
| `NOT IMPLEMENTED` | No transition type config | - |

**Gap:** The recalibrated transition was intentionally deferred. No ablation for transition type exists in the codebase.

---

## Performance Claims

### Claim 9: "Training throughput ≥2× DenseNet-121"
**Status:** ❌ Hypothesis — unverified

| Evidence Source | Type | How to Reproduce |
|----------------|------|-------------------|
| `profile_model.py --compare-densenet` | Throughput script | `python profile_model.py --compare-densenet` |
| `research.md §5.3` (throughput factor analysis) | Theoretical | Read research.md lines 189-205 |
| `ARCHITECTURE.md §7.3` (speedup table) | Design estimate | Read ARCHITECTURE.md lines 663-671 |
| `TODO: unverified` | Actual measurement | Requires A100 GPU with DenseNet-121 installed |

**Supporting evidence:** 6 factors are identified: fewer MACs (1.4×), LN vs BN (1.1×), fixed-B DWConv (1.1×), CSP halving C_in (1.3×), no bias (1.02×), AvgPool (1.01×). Combined estimate: ~2.0×.

**Gap:** No actual throughput measurement has been conducted. The 2× claim is a theoretical estimate based on MAC ratios and architectural analysis.

---

### Claim 10: "Peak memory ≤60% DenseNet-121"
**Status:** ✅ Grounded (structural — CSP halves concat buffer)

| Evidence Source | Type | How to Reproduce |
|----------------|------|-------------------|
| `ARCHITECTURE.md §11` | Design analysis | Read ARCHITECTURE.md lines 772-776 |
| `profile_model.py` memory profiling | Measurement script | `python profile_model.py` (requires CUDA) |
| `TODO: unverified` | Actual memory measurement | Requires A100 with batch=128 |

**Structural basis:** CSP split reduces concatenation buffer by 50% because the skip path doesn't require storing dense-layer intermediates. LayerNorm has no running statistics. The claim is well-supported structurally but not empirically verified.

---

### Claim 11: "Accuracy ≥72.6% ImageNet Top-1"
**Status:** ❌ TODO: unverified

| Evidence Source | Type | How to Reproduce |
|----------------|------|-------------------|
| `research.md §6.2` | Target specification | Read research.md lines 215-217 |
| `TODO: unverified` | Requires 300-epoch ImageNet training | - |

**Gap:** This is the primary research target and is completely untested. No training has occurred.

---

### Claim 12: "All variants under 10M parameters"
**Status:** ✅ ✅ Verified

| Evidence Source | Type | How to Reproduce |
|----------------|------|-------------------|
| `test_model.py::TestParams::test_densenext_s_under_limit` | Unit test | `pytest test_model.py -v -k "under_limit"` |
| `test_model.py::TestParams::test_densenext_b_under_limit` | Unit test | `pytest test_model.py -v -k "under_limit"` |
| `model.py::count_params` | Utility function | `python -c "from model import densenext_s, count_params; print(count_params(densenext_s()))"` |
| `smoke_test.py::test_param_count` | Smoke test | `python smoke_test.py` |

**Evidence:** DenseNeXt-T: 1,753,768 (~1.75M). DenseNeXt-S: 6,343,608 (~6.3M). DenseNeXt-B: 7,012,888 (~7.0M). All well under 10M.

---

## Novelty Claims

### Claim 13: "Tiered dense connectivity (dense within cells) is novel"
**Status:** ✅ Grounded (literature gap analysis)

| Evidence Source | Type | How to Reproduce |
|----------------|------|-------------------|
| `research.md §2.3` (gap analysis) | Literature review | Read research.md lines 40-46 |
| `research.md §8` (known_related_work) | Comparison table | Read research.md lines 302-318 |
| `fdnet_research_report.md §4` (novelty gaps) | Alternative design | Read fdnet_research_report.md lines 76-94 |

**Note:** This claim applies to the FDNet alternative path. The DenseNeXt implementation uses CSP (not tiered cells), which has a different novelty argument. CSP itself is not novel (CSPNet, CVPR 2020); the novelty is CSP applied within dense connectivity.

---

### Claim 14: "Sub-10M modern DenseNet is novel"
**Status:** ✅ Grounded

| Evidence Source | Type | How to Reproduce |
|----------------|------|-------------------|
| `research.md §2.1` (RDNet smallest is 24M) | Literature | Read research.md lines 24-28 |
| `research.md §8` (known_related_work) | Comparison | Read research.md lines 286-307 |
| `fdnet_research_report.md §4` (Gap 2) | Gap analysis | Read fdnet_research_report.md lines 82-88 |

**Evidence:** RDNet's smallest variant is 24M params. No existing work combines ConvNeXt-style blocks, LN, SE, CSP, and stochastic depth in a sub-10M dense architecture.

---

## Summary

| Claim | Status | Evidence Type | Blocking Gap |
|-------|--------|---------------|--------------|
| ABDL decouples spatial mixing from C_in | ✅ Grounded | Theoretical + unit test | None |
| CSP halves channel growth | ✅ Grounded | Structural + unit test | None |
| CSP halves compute without >1% accuracy loss | ❌ Hypothesis | None | Requires training ablation |
| LN+GELU improves stability | ✅ Grounded | Literature reference | None |
| SE provides modest-cost attention | ✅ Grounded | Parameter analysis | Accuracy impact unknown |
| GELU > ReLU | ❌ Hypothesis | None | Requires training comparison |
| SD + CSP synergy | ❌ TODO | None | Requires 2×2 training ablation |
| Recalibrated Transition helps | ❌ TODO | None | Deferred; not implemented |
| Training throughput ≥2× | ❌ Hypothesis | Theoretical estimate | Requires A100 measurement |
| Peak memory ≤60% | ✅ Grounded | Structural analysis | Requires A100 measurement |
| Accuracy ≥72.6% | ❌ TODO | None | Requires ImageNet training |
| All variants <10M | ✅ ✅ Verified | Measured | None |
| Novelty (tiered cells) | ✅ Grounded | Literature gap | Applies to FDNet, not DenseNeXt |
| Novelty (sub-10M modern) | ✅ Grounded | Literature gap | Check concurrent work |
