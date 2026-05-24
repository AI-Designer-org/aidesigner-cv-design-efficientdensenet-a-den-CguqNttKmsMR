# FDNet: Fast DenseNet — Research Artifacts

## Contents

| File | Description |
|------|-------------|
| `fdnet_research_report.md` | Full research report with landscape synthesis, novelty gaps, proposed architecture (FDNet), complexity analysis, evaluation plan, and research lifecycle contract |
| `fdnet_architecture.png` | (Optional) Architecture diagram |
| `fdnet_params_estimate.md` | Detailed parameter and FLOPs estimation |

## Quick Summary

**Problem:** DenseNet is slow to train due to O(L²) memory and MAC scaling from dense connectivity.

**Proposed Solution:** **FDNet** — a sub-10M parameter DenseNet variant with:

1. **Tiered Dense Connectivity** — dense within local cells of K=3-4 layers, sparse between cells. Reduces memory from O(L²) to O(L·K).
2. **Hybrid Mixer Block** — ConvNeXt-style inverted bottleneck (LN + 1×1 expand ×4 + 3×3 DW + GELU + 1×1 project + GRN)
3. **Efficient Patchify Stem** — 4×4 conv stride 4 + LN
4. **LayerNorm throughout** — no BatchNorm running statistics, no sync-BN overhead

**Target:** ~2.2M params, ~1.2G FLOPs, ≥ 78% ImageNet Top-1, 2-3× faster training than DenseNet-121.

**Key Novelty:** Tiered dense connectivity is a novel middle ground between VoVNet's OSA (zero dense connections) and DenseNet/RDNet's full dense connectivity.

## Design Space

| Variant | Params | FLOPs | Target Accuracy |
|---------|--------|-------|-----------------|
| FDNet-T | ~2.2M | ~1.2G | ≥ 78% |
| FDNet-S | ~5.5M | ~2.8G | ≥ 80% |
| FDNet-B | ~9.8M | ~4.5G | ≥ 81% |
