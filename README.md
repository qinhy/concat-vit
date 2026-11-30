# ConcatViT v0.3.0

A standalone floating-point Vision Transformer exploring learned concatenation
and compression instead of additive residual and positional connections. No
quantization, ternary weights, custom arithmetic or dependency on Overflow-Net.

## Architecture

All learned projections, including patch embedding, use `nn.Linear`.
Patch extraction uses only reshape and permute, not convolution, unfold, or
im2col kernels. The attention, normalization and activation operations remain
standard nonlinear Transformer operations. No convolution is used in the model.
Patch order is row-major and within each patch the pixel order is channel,
row, column. For RGB 4x4 patches the input width is 48 rather than 16.
The default uses direct positional concatenation: 112 content channels plus 16 position channels. The previous modes remain available explicitly.

The checkpoint loader accepts legacy v0.1.0 patch weights by flattening their
four-dimensional weight tensor into the corresponding linear weight matrix.
Outputs are mathematically equivalent, with possible floating-point rounding
variation. No convolution is invoked to load or run a legacy checkpoint.


Default MNIST: image 28x28, patch 4x4, 49 patches + CLS, embedding 128,
4 blocks, 4 attention heads, FFN width 256. Standard PyTorch scaled dot-product
attention, GELU and pre-LayerNorm. Optional floating-point DyT and HardDyT.

```
image -> reshape/permute patches [B,49,16]
      -> Linear(16,112) -> [B,49,112]
      -> prepend CLS -> [B,50,112]
      -> concat learned positions [B,50,16] -> [B,50,128]
      -> repeat 4 times:
           a = Attention(Norm1(x))           # 128 channels
           x = Linear(256,128)(cat(x,a))     # full identity + full branch
           f = FFN(Norm2(x))                 # 128 channels
           x = Linear(256,128)(cat(x,f))
      -> final Norm -> CLS -> Linear(128,10)
```

The default merge weights start at `[I | I]`, with zero bias; this reproduces
addition up to floating-point rounding initially. They then train without
constraints. It is not an exact identity gradient path after training. The default position merge is direct concatenation with no fusion projection.
The optional concat_project control uses identity-initialized content weights.
There are no explicit residual or position element-wise sums in default mode;
ordinary linear layers and attention still perform additions internally.

## Setup (Windows / Linux / macOS)

```sh
uv sync --extra dev
uv run pytest -q
```

PyTorch installation depends on your system. For CUDA, install the appropriate
PyTorch/torchvision wheel pair using the official PyTorch installation guidance
if uv's resolved wheels do not support your GPU. `--device cuda` fails rather
than silently falling back; `--device auto` chooses CUDA if available.

## Train

```sh
uv run concat-train --dataset mnist --download --epochs 5 --out runs/concat
uv run concat-train --dataset mnist --epochs 5 --residual add --position add --out runs/baseline
uv run concat-train --dataset mnist --epochs 5 --residual concat --position add --out runs/residual_only
uv run concat-train --dataset mnist --epochs 5 --residual add --position concat_project --out runs/position_only
uv run concat-train --dataset mnist --epochs 5 --position concat --out runs/direct_pos
uv run concat-train --dataset mnist --epochs 5 --norm harddyt --out runs/harddyt
uv run concat-train --dataset cifar10 --download --epochs 100 --out runs/cifar10
```

Set `--data-root` to your existing dataset directory. All commands are single
lines for Windows cmd/PowerShell. Run `uv run concat-train --help` for all
arguments. Default seed 42, batch 128, AdamW, LR 0.0003, cosine schedule,
weight decay 0.01, gradient clipping 1.0. Validation is a fixed seeded 10% split
of the training dataset. Test data is evaluated only after best validation
checkpoint selection. CIFAR-10 uses random crop and horizontal flip in training.
No claim of exact cross-device reproducibility. Each experiment should use a
separate output directory; existing files there may be overwritten.

`--position concat_project`: full 128 content + 16 position -> 144 -> 128.
`--position concat` (default): 112 content + 16 position -> 128, no fusion projection.
`--position add`: conventional learned 128-dimensional position addition.
`--residual concat`: full-width concat and learned projection at both sublayers.
`--residual add`: ordinary pre-norm ViT.
`--merge-init residual|identity|random`: `[I|I]`, `[I|0]` or PyTorch default.
`--norm layernorm|dyt|harddyt`: all floating point.

For a full-width 128-dimensional positional vector as well, use `--pos-dim 128`
with `--position concat_project` (256 -> 128).

## Python API

```python
import torch
from concat_vit import ConcatViT, ViTConfig
model = ConcatViT(ViTConfig())
logits = model(torch.randn(8,1,28,28))
assert logits.shape == (8,10)
```

## Outputs

Each run writes config.json, history.json, best.pt, last.pt and result.json.
Checkpoints contain model configuration, weights, dataset and epoch; they are
inference checkpoints, not optimizer-resume snapshots.

```sh
uv run concat-predict --checkpoint runs/concat/best.pt --image digit.png
```

Input images are resized and normalized to [-1,1]. MNIST images should already
have MNIST-style light foreground on dark background and centered content.

## Research methodology

Run the four factorial combinations of additive vs concat residual and additive
vs direct-concat position with identical settings and multiple seeds (e.g.
42,43,44). The concat model has additional parameters; report both same-width
and approximately parameter-matched baselines (change baseline `--mlp-ratio`
or width and report resulting count). The default same-width comparison does
not isolate architecture from capacity. Compare accuracy, parameters, latency,
peak memory and training stability. Position concatenation also changes position
parameter dimension; use `--pos-dim 128` as a separate control. No accuracy
improvement or academic novelty is established by the implementation alone.

## Verification

32 CPU tests: all combinations of position/residual/norm forward/backward,
merge initialization, additive equivalence at initialization, position influence,
MNIST/CIFAR tensor shapes, config validation, synthetic training and checkpoint
reload, explicit patch ordering for grayscale/RGB, patch projection reference,
legacy checkpoint migration, convolution-free forward/backward profiler, and exact preservation of content and positional channels in the default embedding.
No real dataset training or CUDA validation performed in the release
environment. No lockfile is included.
