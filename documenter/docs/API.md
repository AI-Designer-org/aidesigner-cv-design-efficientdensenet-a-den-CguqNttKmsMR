# API Reference

## `model.py` — Model assembly and configuration

### `class DenseNeXtConfig`

Configuration dataclass for the DenseNeXt architecture. Validates all fields in `__post_init__`.

**Fields:**

| Field | Type | Default | Rationale |
|---|---|---|---|
| `block_configs` | `List[Tuple[int,int,int]]` | `[(32,128,4), (48,192,8), (64,256,16), (64,256,4)]` | `(growth_rate k, bottleneck_dim B, num_layers L)` per block |
| `stem_channels` | `int` | `64` | Output channels of the two-layer stride-2 conv stem |
| `num_classes` | `int` | `1000` | Output classes (0 = backbone-only) |
| `csp_ratio` | `float` | `0.5` | Fraction of channels fed into dense layers (rest bypasses via skip) |
| `se_ratio` | `int` | `4` | SE reduction ratio in dense layers (0 = no SE) |
| `drop_rate` | `float` | `0.1` | Max stochastic depth probability (linearly decayed across layers) |
| `compression` | `float` | `0.5` | Channel compression factor at transition blocks |
| `use_bias` | `bool` | `False` | No bias in conv layers (ConvNeXt best practice) |
| `norm_type` | `str` | `"layernorm"` | Normalization type: `"layernorm"` or `"batchnorm"` |
| `activation` | `str` | `"gelu"` | Activation function: `"gelu"` or `"relu"` |
| `img_size` | `int` | `224` | Input image spatial size |
| `in_channels` | `int` | `3` | Number of input image channels |

**Methods:**

- `tiny() -> DenseNeXtConfig` — DenseNeXt-Tiny preset (~1.75M params, ~0.48G MACs)
- `small() -> DenseNeXtConfig` — DenseNeXt-Small preset (~6.3M params, ~1.67G MACs). Primary research target.
- `base() -> DenseNeXtConfig` — DenseNeXt-Base preset (~7.5M params, ~1.8G MACs). Highest capacity under 10M.

**Validation (`__post_init__`):**
- `csp_ratio` must be in (0, 1]
- `drop_rate` in [0, 1]
- `compression` in (0, 1]
- `norm_type` in `{"layernorm", "batchnorm"}`
- `activation` in `{"gelu", "relu"}`
- Each `(k, B, L)` in `block_configs`: `k >= 4`, `B >= k`, `L >= 1`

---

### `class DenseNeXt(nn.Module)`

Full DenseNeXt model. Assembles stem → [CSP-block + transition] × 3 → block4 → head.

**Constructor:** `DenseNeXt(cfg: DenseNeXtConfig)`

**Methods:**

- `forward(x: torch.Tensor, use_checkpoint: bool = False) -> torch.Tensor`
  - `x`: `(B, 3, H, W)` — input image, `H=W=cfg.img_size`
  - `use_checkpoint`: gradient checkpointing for memory reduction during training
  - Returns: `(B, num_classes)` logits, or `(B, C)` features if `num_classes == 0`
  - Shape invariants: `B >= 1`; `H, W >= 4` (due to two stride-2 convs)

**Attributes:**
- `stem: DenseNeXtStem` — input stem
- `blocks: nn.ModuleList` — 4 `DenseCSPBlock` instances
- `transitions: nn.ModuleList` — 3 `Transition` instances (between blocks 1-3)
- `head: DenseNeXtHead` — classification head

---

### `densenext_t(num_classes=1000, **kwargs) -> DenseNeXt`

Convenience function for DenseNeXt-Tiny. Accepts config overrides via `**kwargs`.

### `densenext_s(num_classes=1000, **kwargs) -> DenseNeXt`

Convenience function for DenseNeXt-Small (primary research target). Accepts config overrides via `**kwargs`.

### `densenext_b(num_classes=1000, **kwargs) -> DenseNeXt`

Convenience function for DenseNeXt-Base (highest capacity under 10M). Accepts config overrides via `**kwargs`.

### `count_params(model: nn.Module, verbose: bool = True) -> int`

Count total and trainable parameters.

- `model`: PyTorch model
- `verbose`: if True, print parameter counts
- Returns: total trainable parameters

---

## `backbone.py` — Core architectural blocks

### `class BaseOperator(ABC, nn.Module)`

Abstract base for the Adaptive-Bottleneck Dense Layer (ABDL). Subclasses must implement `forward` with the dense concatenation contract.

**`forward(x: torch.Tensor) -> torch.Tensor`**
- `x`: `(B, C_in, H, W)` → output `(B, C_out, H, W)` where `C_out = C_in + growth_rate`

---

### `class DenseNeXtLayer(BaseOperator)`

Adaptive-Bottleneck Dense Layer (ABDL) — the central innovation. Fixed bottleneck dimension `B` decouples depthwise conv cost from input channel count.

**Constructor:** `DenseNeXtLayer(in_channels, growth_rate, bottleneck_channels, se_ratio=4, drop_rate=0.0)`

- `in_channels`: C_in — input channels
- `growth_rate`: k — channels appended by this layer
- `bottleneck_channels`: B — fixed intermediate dimension (independent of C_in!)
- `se_ratio`: SE reduction ratio (0 = no SE)
- `drop_rate`: stochastic depth probability (0 = no dropout)

**`forward(x: torch.Tensor) -> torch.Tensor`**
- `x`: `(B, C_in, H, W)` — input features
- Returns: `(B, C_in + k, H, W)` — dense concatenation, residual NOT yet added (concat instead of add)
- Shape invariants: `H, W` preserved; `C_out = C_in + growth_rate`
- Training-only NaN guard: asserts no NaN in forward output

**Internal flow:**
```
LN → GELU → Conv1x1(C_in→B) → GELU → DWConv3x3(B→B) → GELU → SE(B) → Conv1x1(B→k) → LN → DropPath → Concat
```

---

### `class DenseCSPBlock(nn.Module)`

Cross-Stage Partial Dense Block. Splits input along channels; dense path processes `csp_ratio` fraction, skip path is identity. Output = concat(dense_out, skip_part).

**Constructor:** `DenseCSPBlock(in_channels, growth_rate, num_layers, bottleneck_channels, se_ratio=4, csp_ratio=0.5, drop_rate=0.0)`

- `in_channels`: C_in — input channels
- `growth_rate`: k — growth rate per dense layer
- `num_layers`: L — number of dense layers in this block
- `bottleneck_channels`: B — fixed bottleneck dim for all layers
- `se_ratio`: SE reduction ratio (default 4)
- `csp_ratio`: fraction of channels into dense path (default 0.5)
- `drop_rate`: max stochastic depth, linearly decayed across layers

**Attributes:**
- `dense_in_channels`: channels going into dense path (`= C_in * csp_ratio`)
- `skip_in_channels`: channels bypassing dense path (`= C_in - dense_in_channels`)
- `layers: nn.ModuleList` — L `DenseNeXtLayer` instances
- `out_channels`: total output channels (`= C_in + L * k`)

**`forward(x: torch.Tensor, use_checkpoint: bool = False) -> torch.Tensor`**
- `x`: `(B, C_in, H, W)` — input features
- `use_checkpoint`: gradient checkpointing for memory reduction
- Returns: `(B, C_in + L*k, H, W)` — concatenated output
- Shape invariants: `H, W` preserved; channel growth is `C_in + L*k` regardless of `csp_ratio`

---

### `class DenseNeXtStem(nn.Module)`

Two-layer stride-2 conv stem with pre-activation (LN+GELU). Maps 224x224 → 56x56.

**Constructor:** `DenseNeXtStem(stem_channels=64)`

**Attributes:**
- `out_channels`: stem output channels (= `stem_channels`)

**`forward(x: torch.Tensor) -> torch.Tensor`**
- `x`: `(B, 3, 224, 224)` — input image
- Returns: `(B, stem_channels, 56, 56)` — downsampled features
- Shape invariants: spatial reduction 224→112→56 via two stride-2 convs; intermediate channel = `max(32, stem_channels // 2)`

---

### `class Transition(nn.Module)`

Compression transition between dense blocks. LN → GELU → Conv1x1 → GELU → AvgPool2x2.

**Constructor:** `Transition(in_channels, out_channels)`

**`forward(x: torch.Tensor) -> torch.Tensor`**
- `x`: `(B, C_in, H, W)` — input features
- Returns: `(B, C_out, H/2, W/2)` — compressed and downsampled
- Shape invariants: spatial dims halved; channels reduced from C_in to C_out

---

## `head.py` — Classification head

### `class DenseNeXtHead(nn.Module)`

Classification head: LayerNorm (pre-pool) → Global AvgPool → Linear.

**Constructor:** `DenseNeXtHead(in_channels, num_classes=1000)`

- `in_channels`: C — number of input feature channels
- `num_classes`: output classes (0 = backbone-only, returns pooled features)

**`forward(x: torch.Tensor) -> torch.Tensor`**
- `x`: `(B, C, H, W)` — spatial features from last block
- Returns: `(B, num_classes)` if `num_classes > 0`, else `(B, C)` pooled features
- Shape invariants: global avg pool reduces (H, W) → (1, 1); LN applied before pooling

---

## `layers.py` — Primitive components

### `class LayerNorm2d(nn.Module)`

Channel-wise LayerNorm for 4D tensors (ConvNeXt-style). Batch-independent — no sync overhead, no running statistics.

**Constructor:** `LayerNorm2d(num_channels, eps=1e-6)`

**`forward(x: torch.Tensor) -> torch.Tensor`**
- `x`: `(B, C, H, W)` — input features
- Returns: `(B, C, H, W)` — normalized features (mean=0, std≈1 along channel dim)
- Computation: mean/var computed along channel dim; `weight` and `bias` are learnable `(C,)` vectors

---

### `class SEBlock(nn.Module)`

Squeeze-and-Excitation channel attention. Global AvgPool → FC(↓r) → GELU → FC(↑) → Sigmoid → Scale.

**Constructor:** `SEBlock(channels, r=4)`

- `channels`: C — input/output channels
- `r`: reduction ratio (higher = fewer gating params)

**`forward(x: torch.Tensor) -> torch.Tensor`**
- `x`: `(B, C, H, W)` — input features
- Returns: `(B, C, H, W)` — channel-gated features (same shape)
- Computation: global pool → MLP → sigmoid → element-wise multiply
- Shape invariants: no spatial or channel dimension changes

---

### `class DropPath(nn.Module)`

Stochastic Depth (DropPath) as an nn.Module. Per-sample path dropping with inverted scaling.

**Constructor:** `DropPath(drop_prob=0.0)`

**`forward(x: torch.Tensor) -> torch.Tensor`**
- `x`: any tensor, first dim is batch
- Returns: same shape as input (identity in eval mode or when drop_prob=0)
- Training: each sample independently keeps (prob=1-drop_prob) or drops (prob=drop_prob) its path; surviving paths are scaled by `1/(1-p)`

---

### `drop_path(x, drop_prob=0.0, training=True) -> torch.Tensor`

Functional API for DropPath. Same behavior as `DropPath` module.

- `x`: input tensor, any shape
- `drop_prob`: probability of dropping (0 = no-op)
- `training`: if False, identity function
- Returns: same shape as x with stochastic path dropping applied
