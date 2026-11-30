# ConcatViT v0.4.0 — Fused linear edition

A standalone floating-point, convolution-free Vision Transformer. The default
model replaces positional addition with direct feature concatenation, and
residual addition with a learned fused linear projection. No quantization,
ternary weights or dependency on Overflow-Net.

## Default architecture

MNIST: 28x28 image, patch size 4, width 128, positional width 16, four blocks,
four attention heads, FFN ratio 2.0, pre-LayerNorm and GELU.

```
image [B,1,28,28]
  -> reshape/permute [B,49,16]
  -> Linear(16,112) [B,49,112]
  -> prepend learned CLS [B,50,112]
  -> concatenate learned position [B,50,16] -> [B,50,128]
  -> repeat depth times:
       a = RawAttention(Norm1(x))             # QKV, SDPA, merge heads; no output projection
       x = Linear(256,128)(cat(x,a))          # attention output + residual fusion
       h = GELU(Linear(128,256)(Norm2(x)))    # hidden features
       x = Linear(384,128)(cat(x,h))          # inject original x AFTER GELU
  -> final Norm -> CLS -> Linear(128,10)
```

`RawAttention` uses PyTorch scaled dot-product attention. All projections use
`nn.Linear`. Patchification uses reshape/permute only, in row-major patch order
and channel/row/column order within each patch. RGB 4x4 patches have 48 inputs.
The default contains no explicit residual or positional addition, and no
convolution. Linear layers and attention still perform arithmetic internally.

## Architecture modes

- `--residual fused` (default): raw attention + one fusion, activated FFN hidden
  features + one fusion. Four linear layers per block.
- `--residual concat`: v0.3.0 full-width branch projection followed by concat
  and a separate compression projection. Six linear layers per block.
- `--residual add`: standard pre-norm ViT. Four linear layers per block.
- `--position concat` (default): 112 content + 16 position = 128, no extra projection.
- `--position add`: conventional full-width additive position embedding.
- `--position concat_project`: full-width content + position then linear fusion.
- `--norm layernorm|dyt|harddyt`: floating-point normalization alternatives.
- `--merge-init residual|identity|random`: default residual initialization in
  fused mode is `[I | W]`, where W and the bias have the usual branch linear
  initialization distribution. Identity mode uses `[I | 0]` and zero bias;
  random uses ordinary `nn.Linear` initialization. The older concat mode uses
  `[I | I]` for residual initialization. All merge weights are trainable.

Dropout: default 0. In fused mode nonzero dropout acts on attention probabilities,
raw attention outputs and activated FFN hidden features, not on the combined
residual output. Thus conversion from an older checkpoint preserves the
**evaluation** function, not necessarily training-mode dropout behavior.
A learned merge does not guarantee an exact identity gradient path.

## Parameter counts (MNIST, LayerNorm, dim 128, depth 4)

| Architecture | FFN ratio | Parameters | Linear layers |
|---|---:|---:|---:|
| Standard add/add | 2 | 540,170 | 18 |
| v0.3.0 concat/concat | 2 | 797,450 | 26 |
| v0.4.0 fused/concat | 2 | 665,354 | 18 |
| v0.4.0 fused/concat | 1.5 | 599,562 | 18 |
| v0.4.0 fused/concat | 1 | 533,770 | 18 |

Ignoring bias and normalization, a block with width D and hidden width H has
`4D^2 + 2DH` weights in standard mode, `8D^2 + 2DH` in late-concat mode,
and `6D^2 + 2DH` in fused mode. At H=D the fused block has the same projection
weight count as standard ViT at H=2D. These counts do not establish accuracy,
latency, or memory efficiency.

## Setup

```sh
uv sync --extra dev
uv run pytest -q
```

Use the appropriate PyTorch/torchvision wheel pair for your CUDA version if the
resolved wheels do not support your GPU. `--device auto` selects CUDA if
available; `--device cuda` fails rather than silently falling back. No uv lockfile
is included. Commands below are single lines for Windows cmd/PowerShell.

## Train: reproduce the 5-epoch experiment and extend depth

```sh
uv run concat-train --dataset mnist --download --epochs 5 --residual add --position add --out runs/baseline-e5
uv run concat-train --dataset mnist --epochs 5 --residual concat --position concat --out runs/late-concat-e5
uv run concat-train --dataset mnist --epochs 5 --residual fused --position concat --mlp-ratio 2 --out runs/fused-r2-e5
uv run concat-train --dataset mnist --epochs 5 --residual fused --position concat --mlp-ratio 1 --out runs/fused-r1-e5
uv run concat-train --dataset mnist --epochs 5 --residual fused --mlp-ratio 1 --depth 6 --out runs/fused-r1-d6-e5
uv run concat-train --dataset mnist --epochs 5 --residual fused --mlp-ratio 1 --depth 8 --out runs/fused-r1-d8-e5
uv run concat-train --dataset mnist --epochs 5 --residual fused --mlp-ratio 1 --depth 12 --out runs/fused-r1-d12-e5
uv run concat-train --dataset cifar10 --download --epochs 100 --out runs/cifar10-fused
```

Set `--data-root` to your existing dataset directory. Run `uv run concat-train
--help` for all options. Default seed 42, batch 128, AdamW, LR 0.0003, cosine
schedule, weight decay 0.01, gradient clipping 1.0. Validation is a fixed
seeded 10% training split. Test data is evaluated after selecting best validation
checkpoint. CIFAR-10 uses random crop and horizontal flip for training.
Each experiment should use a separate output directory. No exact cross-device
reproducibility guarantee.

## Reuse v0.3.0 trained checkpoints

Old checkpoints retain their recorded architecture and load without silently
changing to fused mode. v0.1.0 4D patch weights are flattened in the same pixel
order when loaded. The converter changes only residual architecture; position,
normalization, width, hidden width, depth and class count are preserved.

For late-concat, write the branch as `Wh + b` and the old merge as
`Ux + V(Wh+b) + c`. The new weight is `[U | VW]` and bias is `Vb+c`.
For additive ViT the new weight is `[I | W]` and bias is `b`.

```sh
uv run concat-fuse --checkpoint runs/concat/best.pt --out runs/fused-converted/best.pt
uv run concat-train --dataset mnist --epochs 10 --residual fused --position concat --mlp-ratio 2 --init-from runs/concat/best.pt --out runs/fused-finetuned
```

The first command performs an algebraic conversion without training. The second
converts automatically and starts a new optimizer/scheduler; it is fine-tuning,
not exact training resumption. Match all architecture dimensions and position
mode to the old checkpoint. A ratio-2 checkpoint cannot initialize a ratio-1
model directly. Dropout and merge-init may differ because they do not change
weight shapes. Evaluation logits match within ordinary floating-point rounding
error; accuracy on your real checkpoint must be checked. The converter retains
source checkpoint metadata (e.g. validation metrics); those metrics are not a
new evaluation of the fused model.

## Python API

```python
import torch
from concat_vit import ConcatViT, ViTConfig, fuse_model
from concat_vit.train import load_checkpoint

model = ConcatViT(ViTConfig(residual='fused', mlp_ratio=1))
assert model(torch.randn(8,1,28,28)).shape == (8,10)

old, _ = load_checkpoint('runs/concat/best.pt')
fused = fuse_model(old.eval())
```

## Outputs and inference

Each run writes config.json, history.json, best.pt, last.pt and result.json.
Checkpoints contain model configuration, weights, dataset and epoch; not
optimizer-resume snapshots. The trainer reports validation, loss and ETA.

```sh
uv run concat-predict --checkpoint runs/fused-r2-e5/best.pt --image digit.png
```

Input images are resized and normalized to [-1,1]. MNIST images should have
light foreground on a dark background, with centered content.

## Research methodology

Compare same-width standard, late-concat and fused architectures at equal
training budgets; separately compare standard ratio 2 and fused ratio 1 for
approximately matched parameter counts. Ablate position independently via
`--position add`. Run multiple seeds and compare accuracy, loss, gradient
stability, latency and peak memory. For depth studies keep width and FFN ratio
fixed initially, then match parameters separately. Exact identity shortcuts
are not guaranteed after training; deeper models must be tested. No accuracy
improvement or academic novelty is established by this implementation alone.

## Validation

79 CPU tests passed: all 27 residual/position/norm combinations, explicit
patch ordering, convolution-free profiler, default shapes, parameter counts,
conversion parity with random weights across normalization/FFN ratios,
legacy checkpoint loading, synthetic training, fine-tuning and 12-block
forward/backward. No real dataset training or CUDA validation performed here.
