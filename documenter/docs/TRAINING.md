# Training & Reproduction

## Environment

| Component | Version |
|---|---|
| Python | 3.12+ |
| PyTorch | ≥2.0.0 |
| CUDA | 11.8+ (tested on A100-80GB recommended) |
| torchvision | ≥0.15.0 (for DenseNet-121 comparison only) |

Optional: `fvcore≥0.1.5` for MAC counting.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install pytest fvcore
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

> **Note:** Depthwise convolutions are well-optimized on A100 (compute capability 8.0+). On V100 or T4, measured throughput may be lower. See ARCHITECTURE.md risk analysis.

## Default hyperparameters

The following table is derived from `DenseNeXtConfig.small()`. All fields have validated ranges in `__post_init__`.

| Field | Default | Rationale |
|---|---|---|
| `block_configs` | `[(32,128,4), (48,192,8), (64,256,16), (64,256,4)]` | Increasing growth rate + bottleneck through stages; Block 3 is the capacity centerpiece (44% of params) |
| `stem_channels` | 64 | Two-layer stride-2 conv: 3→32→64; balances early detail vs compute |
| `num_classes` | 1000 | ImageNet-1K classification |
| `csp_ratio` | 0.5 | Equal split halves per-layer compute; CSPNet validated 50/50 for ResNet-style |
| `se_ratio` | 4 | SE reduction ratio — bottleneck: 2B²/r params per layer |
| `drop_rate` | 0.1 | Max stochastic depth probability, linearly decayed across layers |
| `compression` | 0.5 | Standard DenseNet compression factor (θ=0.5) |
| `use_bias` | False | ConvNeXt finding: bias removal reduces params without harming accuracy |
| `norm_type` | "layernorm" | Batch-independent; no sync overhead in distributed training |
| `activation` | "gelu" | Smooth gradient; prevents dead neurons; fuses with norm in cuDNN |
| `img_size` | 224 | Standard ImageNet resolution |
| `in_channels` | 3 | RGB images |

## Recommended training recipe

| Setting | Value | Notes |
|---|---|---|
| Optimizer | AdamW | β₁=0.9, β₂=0.999; decouples weight decay |
| Peak LR | 1e-3 | AdamW default for ImageNet-scale training |
| LR schedule | Cosine decay | Smooth convergence, no sharp drops |
| Warmup | 5 epochs linear | Prevents early training instability |
| Batch size | 1024 | Gradient accumulation as needed on single GPU |
| Weight decay | 0.05 | Excluded from bias/norm parameters |
| Grad clip | 1.0 | Global norm; prevents loss spikes |
| Precision | bfloat16 mixed | FP32 master weights; tested stable |
| Epochs | 300 | Standard modern recipe (ConvNeXt, RDNet) |
| Stochastic depth | 0.1 max, linear decay | Each layer's drop prob = drop_rate × (layer_idx / total_layers) |
| Gradient checkpointing | Every 4 layers in Block 3 | Reduces peak memory by recomputing intermediates |

### Augmentation pipeline

| Augmentation | Setting | Rationale |
|---|---|---|
| RandAugment | (2, 15) | Light-to-moderate augmentation for <10M model |
| Mixup | α=0.8 | Strong regularizer for small models |
| CutMix | α=1.0 | Complementary to Mixup |
| Label smoothing | ε=0.1 | Prevents overconfidence |
| EMA | 0.9999 | Improved generalization at test time |

### ImageNet training data flow

1. Random resize crop to 224x224
2. Random horizontal flip (p=0.5)
3. RandAugment (2, 15)
4. Normalize: mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
5. Mixup/CutMix applied in the training loop
6. Mixed precision (bfloat16) autocast

### Recipe rationale

- **AdamW over SGD**: All modern CNN architectures (ConvNeXt, RDNet, EfficientNetV2) use AdamW. It provides better generalization with the same compute budget, especially for small models.
- **Cosine LR + warmup**: Standard across all 2022+ architectures. Eliminates the need for LR grid search.
- **Strong augmentation cocktail**: For a 6.3M model training on 1.28M ImageNet images, strong regularization is critical to prevent overfitting. The DeiT recipe (RandAugment + Mixup/CutMix + Label Smoothing) is the standard.
- **Stochastic depth at 0.1**: The drop rate is small because the model is only 6.3M params; higher rates may cause underfitting. Linear decay across layers ensures shallow layers (which learn basic features) are dropped less often.

## Running the model

### Instantiation and forward test

```bash
# Primary research target: DenseNeXt-S (~6.3M params)
python -c "
from model import densenext_s, count_params
import torch

model = densenext_s(num_classes=1000)
count_params(model)

x = torch.randn(2, 3, 224, 224)
logits = model(x)
print(f'Output shape: {logits.shape}')  # (2, 1000)
"
```

### Smoke test

```bash
python smoke_test.py
```

Runs: component-level tests (LayerNorm2d, SEBlock, DropPath, ABDL, CSP block, Stem, Transition, Head), model-level tests (T/S/B forward + param count), integration tests (checkpoint consistency, backbone mode, training + backward, bf16, config validation).

### Full test suite

```bash
pytest test_model.py -v                    # 45+ tests
pytest test_model.py -v -k "gradient"      # gradient flow tests only
pytest test_model.py -v -k "numerics"      # numerical stability tests
pytest test_model.py -v -k "cv"            # CV invariance tests
pytest test_model.py -v -k "not bf16 and not fp16 and not memory"  # CPU-safe subset
```

### Ablation runner

```bash
python run_ablations.py                    # Run all 14 ablations
python run_ablations.py --list             # List available ablations
python run_ablations.py --ablation no_csp  # Single ablation
python run_ablations.py --quick            # Skip expensive benchmarks
```

Ablations report parameter counts, MACs (via fvcore), and synthetic benchmarks. Training results require a separate training run.

### Profiling

```bash
# MAC measurement + throughput (requires CUDA for meaningful GPU results)
python profile_model.py
python profile_model.py --variant tiny --device cpu
python profile_model.py --compare-densenet  # Requires torchvision
python profile_model.py --profile           # torch.profiler trace
```

## Expected behavior

> **No reference training run yet.** The following expectations are theoretical, based on the architecture analysis and comparisons with similar models.

| Condition | Expected result | Verified? |
|---|---|---|
| Forward pass (random weights) | (B, 1000) output, finite values | ✅ Verified |
| Parameter count < 10M | 6.34M (S), 1.75M (T), 7.01M (B) | ✅ Verified |
| Gradient flow to all params | Non-None, finite gradients | ✅ Verified |
| bfloat16 numerical stability | Finite output, no NaN/Inf | ✅ Verified |
| fp16 numerical stability | Finite output, no NaN/Inf | ✅ Verified |
| Gradient checkpointing | Same output shape, close values | ✅ Verified |
| ImageNet top-1 (300 epochs) | ≥72.6% | > TODO: unverified |
| Training throughput (A100, batch=128) | ≥2x DenseNet-121 | > TODO: unverified |
| Peak memory (A100, batch=128) | ≤60% of DenseNet-121 | > TODO: unverified |

## Gradient checkpointing usage

Pass `use_checkpoint=True` to the forward call during training:

```python
model = DenseNeXt(cfg).train()
logits = model(x, use_checkpoint=True)   # Saves memory, slower backward
loss = logits.mean()
loss.backward()
```

Checkpointing wraps each `DenseCSPBlock`'s dense layers in `torch.utils.checkpoint.checkpoint(use_reentrant=False)`. This recomputes intermediate activations during backward, reducing peak memory at the cost of ~15-20% slower backward pass.

## Hyperparameter tuning guide

| Scenario | Suggested change |
|---|---|
| Accuracy below 72.6% | Increase `csp_ratio` to 0.7 (spend more channels on dense path) |
| Accuracy still below threshold at 0.7 | Increase bottleneck B in Block 3 from 256 to 320 |
| Training loss not decreasing | Reduce `drop_rate` to 0.05; verify LR is not too low |
| Overfitting (train acc high, val low) | Increase `drop_rate` to 0.2; strengthen augmentation |
| Memory OOM | Enable `use_checkpoint=True`; reduce batch size |
| Low GPU utilization | Increase batch size; verify depthwise conv efficiency on target GPU |

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Loss NaN in first steps | bf16 float-sensitive op in LN or SE | Verify `LayerNorm2d` eps=1e-6; check no division by zero in SE |
| All parameter gradients near zero | Learning rate too low or gradient clipping too aggressive | Increase LR to 1e-3; set grad clip to 1.0 |
| Gradient checkpoint produces different forward output | RNG state difference in non-reentrant checkpoint | Set `torch.manual_seed` before each forward; expected difference < 1e-4 |
| DWConv throughput lower than expected | GPU lacks depthwise optimization | Check compute capability; replace DWConv with standard 3x3 (adds 9·B params) |
| CSP block output channels don't match expected | csp_ratio not set correctly | Verify `dense_in_channels + skip_in_channels + L*k = out_channels` |
| Linear layer out_features mismatch | num_classes mismatch between config and dataset | Verify `DenseNeXtConfig(num_classes=N)` |
| Stem fails on non-224 input | Two stride-2 convs require input dims ≥ 4 | Pad input or resize to at least 4x4 before stem |
