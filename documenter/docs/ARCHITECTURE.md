# Architecture

## 1. Motivation

DenseNet (Huang et al., CVPR 2017) achieves strong parameter efficiency through dense connectivity — each layer receives feature maps from all preceding layers via concatenation. However, this design causes a fundamental training-throughput problem: every dense layer appends `k` new channels, so the input channel count grows linearly with depth (`C_in = C_0 + (l-1)·k`). Each subsequent convolution therefore becomes progressively more expensive. In DenseNet-121, a layer at depth ~100 has `C_in ≈ 3,200`, making its 3x3 conv process ~3.7M FLOPs — dominated by the input channel count.

Related work has addressed this from different angles. RDNet (Kim et al., ECCV 2024) modernizes DenseNet with LayerNorm, depthwise separable convolutions, and a wider+shallower design but retains full dense connectivity — its smallest variant is 24M parameters, still with `O(L^2)` memory scaling. VoVNet (Lee et al., 2019) eliminates dense connections entirely with One-Shot Aggregation (OSA), which is computationally efficient but abandons DenseNet's feature-reuse benefits. CSPNet (Wang et al., CVPR 2020) shows that cross-stage partial connections can reduce compute by 20-50% with minimal accuracy loss in ResNet-style architectures, but has not been applied to dense connectivity.

**The hypothesis this architecture tests:** A fixed-bottleneck Adaptive-Bottleneck Dense Layer (ABDL), where the intermediate dimension `B` is decoupled from `C_in`, combined with Cross-Stage Partial (CSP) aggregation (50/50 channel split), can reduce DenseNet's per-layer compute from `O(C_in·k)` to `O(C_in·B/k + constant)` while maintaining accuracy within 2% of DenseNet-121, at under 10M parameters.

## 2. At a glance

```
                    Input Image (B, 3, 224, 224)
                              │
                              ▼
                    ┌──────────────────────┐
                    │   DenseNeXt Stem     │
                    │  Conv 3x3 s=2        │  → 112x112
                    │  LayerNorm+GELU      │
                    │  Conv 3x3 s=2        │  → 56x56
                    │  LayerNorm+GELU      │
                    └──────────┬───────────┘
                               │  (B, 64, 56, 56)
                               ▼
          ┌─────────────────────────────────────┐
          │   Block 1 — DenseCSP               │
          │   k=32, B=128, L=4, csp_ratio=0.5  │
          │   [Split] → dense (×4) + skip →     │
          │   Concat → (B, 192, 56, 56)         │
          └──────────────────┬──────────────────┘
                             ▼
          Transition 1: LN→GELU→Conv1x1→GELU→AvgPool
                (192 → 96, 56x56 → 28x28)
                             ▼
          ┌─────────────────────────────────────┐
          │   Block 2 — DenseCSP               │
          │   k=48, B=192, L=8, csp_ratio=0.5  │
          │   [Split] → dense (×8) + skip →     │
          │   Concat → (B, 480, 28, 28)         │
          └──────────────────┬──────────────────┘
                             ▼
          Transition 2: LN→GELU→Conv1x1→GELU→AvgPool
                (480 → 240, 28x28 → 14x14)
                             ▼
          ┌──────────────────────────────────────────┐
          │   Block 3 — DenseCSP                    │
          │   k=64, B=256, L=16, csp_ratio=0.5      │
          │   [Split] → dense (×16) + skip →         │
          │   Concat → (B, 1,264, 14, 14)            │
          └──────────────────┬───────────────────────┘
                             ▼
          Transition 3: LN→GELU→Conv1x1→GELU→AvgPool
               (1,264 → 632, 14x14 → 7x7)
                             ▼
          ┌─────────────────────────────────────┐
          │   Block 4 — DenseCSP               │
          │   k=64, B=256, L=4, csp_ratio=0.5  │
          │   Concat → (B, 888, 7, 7)           │
          └──────────────────┬──────────────────┘
                             ▼
          Classification Head: LayerNorm → GAP → Linear
                         (B, 1000)
```

| Property | Value |
|---|---|
| Parameter count (DenseNeXt-S, default) | 6,343,608 (verified) |
| Parameter count (DenseNeXt-T) | 1,753,768 |
| Parameter count (DenseNeXt-B) | 7,012,888 |
| Time complexity (per dense layer) | O(B · C_in · H · W) — bottleneck expand, O(9 · B · H · W) — depthwise conv (fixed) |
| Space complexity (concatenation) | O(L · k) per block (vs O(L^2) in standard DenseNet) |
| Default growth rates | [32, 48, 64, 64] |
| Bottleneck dimensions | [128, 192, 256, 256] |
| Total FLOPs (224x224) | ~1.67 GMACs (estimated via fvcore) |
| Hardware target | A100-80GB (depthwise convs optimized on CC 8.0+) |

## 3. The core component

### 3.1 Intuition

**Adaptive-Bottleneck Dense Layer (ABDL).** In a standard DenseNet bottleneck layer, the input first expands to `4k` channels via a 1x1 conv, then a 3x3 conv operates on those `4k` channels. Since the input channel count `C_in` grows with depth, the 3x3 conv's cost grows linearly with depth too — the deepest layers are the most expensive.

ABDL flips this: instead of expanding channels before spatial mixing, it projects down to a **fixed** bottleneck dimension `B` first. The depthwise 3x3 convolution then operates at exactly `B` channels, regardless of how many channels entered the layer. `B` is a per-block hyperparameter (128–256) that stays constant. For a late dense layer with `C_in = 3,200`, the original DenseNet 3x3 conv costs ~3.7M FLOPs; ABDL's depthwise 3x3 costs ~4,600 FLOPs — an **800x reduction** in spatial mixing cost.

After spatial mixing, a squeeze-and-excitation block recalibrates the bottleneck features, then a 1x1 projection produces the `k` output channels for concatenation. A post-projection LayerNorm stabilizes the output distribution before it is concatenated with the layer's input.

**Cross-Stage Partial (CSP) Dense Block.** Even with ABDL, the bottleneck 1x1 conv's cost still scales with `C_in`. CSP halves this by splitting the block's input channels 50/50: one half enters the dense layers, the other bypasses via identity. After the dense layers produce their output, the two halves are concatenated back together. This means each ABDL within the block sees half the input channels, halving per-layer compute. The skip path also provides a direct gradient highway from block output back to input, mitigating vanishing gradients in deep blocks (especially Block 3 with 16 layers).

### 3.2 Equations

**ABDL forward pass.** Let `x` be the input tensor `(B, C_in, H, W)`. The layer produces output `y` with `C_out = C_in + k`:

```
z = LayerNorm(x)
z = GELU(z)
z = Conv1x1(z; C_in → B)         # bottleneck projection
z = GELU(z)
z = DWConv3x3(z; B → B)          # depthwise spatial mixing — O(9·B·H·W), fixed!
z = GELU(z)
z = SE(z; B, r=4)                # squeeze-and-excitation channel attention
z = Conv1x1(z; B → k)            # project to growth rate
z = LayerNorm(z)                  # post-projection stabilization
z = DropPath(z, p=drop_rate)     # stochastic depth (training only)
y = Concat(x, z)                  # dense connection along channel dim
```

**CSP block.** Let `X` be `(B, C, H, W)`. With `r = csp_ratio` (default 0.5):

```
X_dense = X[:, :r·C, :, :]       # first r·C channels → dense path
X_skip  = X[:, r·C:, :, :]       # remaining (1-r)·C channels → identity

# L dense layers, each appending k channels
for l in 1..L:
    X_dense = ABDL(X_dense, k, B, p_l)

Y = Concat(X_dense, X_skip)       # output: C + L·k channels
```

**Per-layer parameter count.** For an ABDL with input channels `C_in`, growth rate `k`, bottleneck `B`, SE ratio `r`:

```
P_ABDL = 2·C_in       (LN weight + bias)
       + C_in·B       (1x1 bottleneck weight)
       + 9·B          (DWConv 3x3, depthwise, no bias)
       + 2·B^2/r      (SE: two FC layers)
       + B·k           (1x1 projection weight)
       + 2·k           (post-projection LN weight + bias)
       + 1             (DropPath — no params)

Dominant term: C_in·B (bottleneck) and B·k (projection)
```

Compare to original DenseNet bottleneck:
```
P_DenseNet = 4k·C_in + 9·4k·k = 4k·C_in + 36k^2
```

**Key ratios.** For DenseNeXt-S Block 3 (B=256, k=64, C_in early=120, late=1080):
- ABDL bottleneck cost: 120·256 = 30,720 (early) to 1,080·256 = 276,480 (late)
- DenseNet cost: 4·64·120 = 30,720 (early) to 4·64·1,080 = 276,480 (late) — same bottleneck cost
- **ABDL 3x3 conv cost: 9·256 = 2,304 (constant)**
- **DenseNet 3x3 conv cost: 9·256·120 = 276,480 (early, since 4k = 256 = B) to 9·256·1,080 = 2,488,320 (late!)**

The advantage grows linearly with depth: at late layers, ABDL's spatial mixing is ~1,000x cheaper.

### 3.3 Reference implementation walk-through

From `backbone.py`, the `DenseNeXtLayer.forward` method:

```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    """x: (B, C_in, H, W) → (B, C_in + k, H, W) via dense concat."""
    B, C_in, H, W = x.shape

    # Pre-activation
    residual = self.norm(x)          # (B, C_in, H, W) — LayerNorm preserves shape
    out = self.gelu(residual)        # (B, C_in, H, W)

    # 1. Bottleneck: C_in → B (this is the only C_in-dependent conv)
    out = self.bottleneck(out)       # (B, B, H, W)
    out = self.gelu(out)

    # 2. Depthwise spatial mixing: O(9·B·H·W), independent of C_in!
    out = self.dwconv(out)           # (B, B, H, W)
    out = self.gelu(out)

    # 3. Channel attention
    out = self.se(out)               # (B, B, H, W) — sigmoid-gated

    # 4. Project to growth rate: B → k
    out = self.proj(out)             # (B, k, H, W)

    # 5. Post-projection norm
    out = self.out_norm(out)         # (B, k, H, W)

    # 6. Stochastic depth (training only)
    out = self.drop_path(out)        # (B, k, H, W)

    # Dense connection: concatenate along channel dim
    return torch.cat([x, out], dim=1) # (B, C_in + k, H, W)
```

**Shape evolution at each step** (Block 3, first layer, C_in=120, B=256, k=64):

| Step | Shape | Note |
|---|---|---|
| Input | (B, 120, 14, 14) | CSP split: dense part has 120ch |
| After norm | (B, 120, 14, 14) | LayerNorm preserves shape |
| Bottleneck 1x1 | (B, 256, 14, 14) | C_in=120 → B=256 |
| DWConv 3x3 | (B, 256, 14, 14) | Fixed cost: 9·256·14·14 FLOPs |
| SE block | (B, 256, 14, 14) | Channel gating, no shape change |
| Projection 1x1 | (B, 64, 14, 14) | B=256 → k=64 |
| Post-proj LN | (B, 64, 14, 14) | Stabilizes before concat |
| Concat | (B, 184, 14, 14) | 120 + 64 = 184 |

## 4. Tensor shape evolution

Complete shape trace for DenseNeXt-S (default config) with input `(B, 3, 224, 224)`:

| Stage | Shape | Channels | Spatial | Operation |
|---|---|---|---|---|
| Input | (B, 3, 224, 224) | 3 | 224x224 | — |
| Stem conv1 | (B, 32, 112, 112) | 32 | 112x112 | 3x3 stride-2 |
| Stem conv2 | (B, 64, 56, 56) | 64 | 56x56 | 3x3 stride-2 |
| Block 1 (CSP) | (B, 192, 56, 56) | 192 | 56x56 | 4 layers, k=32, split 32+32, dense=32+128=160, +skip=32 → 192 |
| Transition 1 | (B, 96, 28, 28) | 96 | 28x28 | 1x1 compr 192→96, AvgPool 2x2 |
| Block 2 (CSP) | (B, 480, 28, 28) | 480 | 28x28 | 8 layers, k=48, split 48+48, dense=48+384=432, +skip=48 → 480 |
| Transition 2 | (B, 240, 14, 14) | 240 | 14x14 | 1x1 compr 480→240, AvgPool 2x2 |
| Block 3 (CSP) | (B, 1,264, 14, 14) | 1,264 | 14x14 | 16 layers, k=64, split 120+120, dense=120+1024=1,144, +skip=120 → 1,264 |
| Transition 3 | (B, 632, 7, 7) | 632 | 7x7 | 1x1 compr 1,264→632, AvgPool 2x2 |
| Block 4 (CSP) | (B, 888, 7, 7) | 888 | 7x7 | 4 layers, k=64, split 316+316, dense=316+256=572, +skip=316 → 888 |
| Head LN | (B, 888, 7, 7) | 888 | 7x7 | LayerNorm (pre-pool normalization) |
| GAP | (B, 888) | 888 | 1x1 | Global average pool |
| FC | (B, 1000) | 1000 | — | Linear classification projection |

Note: CSP input splits are always 50/50 (`csp_ratio=0.5`). For Block 1 with C_in=64: dense_part=32, skip_part=32. After 4 layers with k=32: dense_out=32+128=160, concat(skip=32) → 192.

## 5. Design decisions

| Decision | Alternative considered | Why we chose this | Trade-off accepted |
|---|---|---|---|
| Fixed bottleneck B per block (128–256) | Standard DenseNet expansion (4k) | Decouples depthwise conv cost from C_in; B << 4k for late layers | Bottleneck expand conv still O(C_in·B); early layers where C_in < B waste capacity |
| CSP split 50/50 (csp_ratio=0.5) | No CSP (standard dense), 70/30, 80/20 | Halves per-layer compute; CSPNet shows ±0.5% accuracy for 50/50 split in ResNet-style | Dense path sees half channels — may reduce feature diversity; accuracy impact unknown for DenseNet |
| LayerNorm (per-sample, no batch deps) | BatchNorm (running stats, sync overhead) | No sync-BN communication in distributed training; stable at any batch size; simpler inference | LN slightly more expensive per-forward; eliminates batch-size-dependent behavior |
| GELU activation | ReLU | Smooth gradient near zero prevents dead neurons; standard in ConvNeXt/RDNet/transformers | Marginal compute cost (erf), fused into surrounding operations in cuDNN |
| SE placed after DWConv (at bottleneck B) | After projection (at k channels) | More degrees of freedom for recalibration at B=256 vs k=64 | Adds 2B²/r params per layer (~32K for B=256, r=4) |
| Post-projection LN before concat | No post-norm | Stabilizes concatenated feature distribution across layers | 2k params per layer (~128 for k=64) — negligible |
| Two-layer stride-2 3x3 conv stem | Patchify 4x4 stride-4, or 7x7+pool | Same RF as 7x7 but more non-linearity; gentler downsampling preserves detail for small models | Two convs vs one; slightly more params at equal stem channels |
| AvgPool in transitions (parameter-free) | Strided DWConv | Concentrates parameters in dense layers where they drive capacity | AvgPool discards information uniformly; DWConv could learn better downsampling |
| Stochastic depth (linear decay) | No SD, constant SD rate | Linear decay: shallow layers are critical, deep layers are redundant — matches empirical findings | Adds hyperparameter (max drop_rate); synergy with CSP unverified |
| No bias in conv layers | Default bias=True | ConvNeXt finding: bias removal has negligible accuracy impact but saves params/bandwidth | Marginal param savings (~1-2% of total) |

## 6. Domain-specific considerations (Computer Vision)

### Spatial inductive bias
DenseNeXt is fully convolutional with strong translation equivariance. Depthwise 3x3 convolutions provide local spatial mixing, and the 4-stage design (56→28→14→7) provides hierarchical multi-scale feature learning. No positional encoding or global attention is used.

### Scale / resolution handling
The architecture processes 224x224 inputs through a two-step stride-2 stem (224→112→56), then three transitions that halve spatial resolution (56→28→14→7). The stem's two 3x3 stride-2 convs provide gentler downsampling than a single patchify stem, preserving spatial detail for early-layer feature learning. Variable input resolutions (tested down to 128x128) are handled naturally due to fully convolutional structure.

### Dense vs. global attention
Dense concatenation within CSP blocks, not global attention. The CSP skip path preserves gradient flow without requiring attention mechanisms. This design is intentional: for sub-10M models, the parameter budget is too small for attention to be beneficial (attention's QKV projections consume channels that are better spent on conv capacity).

### Channel growth management
Unlike standard DenseNet where channels grow continuously (accumulating all prior layer outputs), the CSP split limits each dense layer's input to half the block's input channels. The skip channels are concatenated only at the block output, not fed into intermediate layers. This keeps the per-layer channel count within each block bounded by `(r · C_in) + (l-1) · k` rather than `C_in + (l-1) · k`.

## 7. Known limitations

### Validator-identified blocking gaps

- **No ImageNet accuracy or throughput numbers** — the core claims (accuracy ≥72.6%, throughput ≥2x DenseNet-121) are completely untested. All benchmarks run on randomly initialized models. See [BENCHMARKS.md](BENCHMARKS.md#research-quality-evaluation).

- **No RDNet-tiny or ConvNeXt-T comparison** — differentiation from the closest prior art (RDNet) is theoretical only, without empirical validation.

- **CSP ablation accuracy impact unknown** — the claim "CSP halves compute without >1% accuracy loss" requires a training ablation that has not been performed. The codebase defines the `no_csp` (csp_ratio=1.0) ablation configuration but no training results exist.

### Implementation risks (from architect analysis)

- **CSP degradation at 50/50 split** — If the dense path is starved of channels (especially Block 3 where dense_in=120 vs full 240), accuracy may drop more than 2%. Mitigation: increase `csp_ratio` to 0.7 or 0.8. Ablation sweep is defined in `run_ablations.py`.

- **SE parameter overhead at B=256, r=4** — SE adds ~32K params per layer in Block 3 (16 layers = 524K params total, ~8% of model). If SE's accuracy benefit is marginal, this is wasted capacity. Mitigation: use r=8 (4K params/layer), or remove SE entirely.

- **Depthwise conv throughput on non-A100 GPUs** — cuDNN depthwise convolution kernels are optimized on A100 (CC 8.0). On V100 (CC 7.0) or T4 (CC 7.5), throughput may be significantly lower. Mitigation: replace DWConv with standard 3x3 conv at bottleneck B (adds 9·B params per layer).

- **Concat memory in Block 3** — 16 dense layers at 14x14 resolution with cumulative channels (120 → 120+64 → ... → 120+1024) requires storing intermediate concat buffers. Mitigation: gradient checkpointing every 4 layers.

### Deferred / out-of-scope

- **Recalibrated Transition** (SE before compression) was hypothesized to reduce information loss at transition boundaries but has not been implemented. Current transitions use standard AvgPool. See `ARCHITECTURE.md` §10 ablation 8 in the architect document.

- **Stochastic depth + CSP synergy** — hypothesized to provide stronger regularization than standard dense blocks, but requires a 2x2 ablation (CSP on/off x SD on/off) that has not been performed.

- **No downstream task evaluation** — object detection or semantic segmentation fine-tuning are out of scope for this research iteration.
