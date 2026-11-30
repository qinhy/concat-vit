"""Convolution-free floating-point ViT with explicit patchification and linear projections."""
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ViTConfig:
    image_size: int = 28
    in_channels: int = 1
    num_classes: int = 10
    patch_size: int = 4
    dim: int = 128
    depth: int = 4
    heads: int = 4
    mlp_ratio: float = 2.0
    dropout: float = 0.0
    residual: str = "fused"
    position: str = "concat"
    pos_dim: int = 16
    norm: str = "layernorm"
    alpha: float = 0.5
    merge_init: str = "residual"

    def __post_init__(self):
        if min(self.image_size, self.in_channels, self.num_classes, self.patch_size,
               self.dim, self.depth, self.heads, self.pos_dim) <= 0:
            raise ValueError("dimensions must be positive")
        if self.image_size % self.patch_size or self.dim % self.heads:
            raise ValueError("image_size must divide by patch_size; dim by heads")
        if self.residual not in {"fused", "concat", "add"}:
            raise ValueError("residual must be fused, concat or add")
        if self.position not in {"concat_project", "concat", "add"}:
            raise ValueError("invalid position mode")
        if self.position == "concat" and self.pos_dim >= self.dim:
            raise ValueError("direct concatenation requires 0 < pos_dim < dim")
        if self.norm not in {"layernorm", "dyt", "harddyt"}:
            raise ValueError("invalid norm")
        if self.merge_init not in {"residual", "identity", "random"}:
            raise ValueError("invalid merge initialization")
        if not 0 <= self.dropout < 1 or int(self.dim * self.mlp_ratio) < 1:
            raise ValueError("invalid dropout or MLP ratio")


class DyT(nn.Module):
    def __init__(self, dim, alpha=0.5, hard=False):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        self.hard = hard

    def forward(self, x):
        z = self.alpha * x
        return self.gamma * (z.clamp(-1, 1) if self.hard else z.tanh()) + self.beta


def make_norm(c):
    if c.norm == "layernorm":
        return nn.LayerNorm(c.dim)
    return DyT(c.dim, c.alpha, c.norm == "harddyt")


class ConcatMerge(nn.Module):
    """Preserve both full-width branches until learned compression."""
    def __init__(self, dim, init="residual"):
        super().__init__()
        self.proj = nn.Linear(2 * dim, dim)
        if init != "random":
            with torch.no_grad():
                self.proj.weight.zero_()
                self.proj.weight[:, :dim].copy_(torch.eye(dim))
                if init == "residual":
                    self.proj.weight[:, dim:].copy_(torch.eye(dim))
                elif init != "identity":
                    raise ValueError("invalid merge initialization")
                self.proj.bias.zero_()

    def forward(self, x, branch):
        return self.proj(torch.cat((x, branch), dim=-1))


class FusedMerge(nn.Module):
    """Fuse a full-width identity with a raw branch of arbitrary width."""
    def __init__(self, dim, branch_dim, init="residual"):
        super().__init__()
        self.proj = nn.Linear(dim + branch_dim, dim)
        if init not in {"residual", "identity", "random"}:
            raise ValueError("invalid merge initialization")
        if init != "random":
            with torch.no_grad():
                self.proj.weight[:, :dim].copy_(torch.eye(dim))
                if init == "residual":
                    # Same initialization distribution as a conventional output projection.
                    bound = branch_dim ** -0.5
                    self.proj.weight[:, dim:].uniform_(-bound, bound)
                    self.proj.bias.uniform_(-bound, bound)
                else:
                    self.proj.weight[:, dim:].zero_()
                    self.proj.bias.zero_()

    def forward(self, x, branch):
        return self.proj(torch.cat((x, branch), dim=-1))


class Attention(nn.Module):
    def __init__(self, c, output_projection=True):
        super().__init__()
        self.heads = c.heads
        self.head_dim = c.dim // c.heads
        self.qkv = nn.Linear(c.dim, 3 * c.dim)
        self.proj = nn.Linear(c.dim, c.dim) if output_projection else None
        self.dropout = c.dropout
        self.out_drop = nn.Dropout(c.dropout)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).reshape(b, n, d)
        return self.out_drop(self.proj(y) if self.proj is not None else y)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = make_norm(c), make_norm(c)
        self.attn = Attention(c)
        h = int(c.dim * c.mlp_ratio)
        self.ffn = nn.Sequential(nn.Linear(c.dim, h), nn.GELU(), nn.Dropout(c.dropout),
                                 nn.Linear(h, c.dim), nn.Dropout(c.dropout))
        self.merge1 = ConcatMerge(c.dim, c.merge_init) if c.residual == "concat" else None
        self.merge2 = ConcatMerge(c.dim, c.merge_init) if c.residual == "concat" else None

    def forward(self, x):
        a = self.attn(self.norm1(x))
        x = self.merge1(x, a) if self.merge1 is not None else x + a
        f = self.ffn(self.norm2(x))
        return self.merge2(x, f) if self.merge2 is not None else x + f


class FusedBlock(nn.Module):
    """Four projections: raw QKV, attention fusion, FFN expansion, FFN fusion."""
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = make_norm(c), make_norm(c)
        self.attn = Attention(c, output_projection=False)
        h = int(c.dim * c.mlp_ratio)
        self.ffn = nn.Sequential(nn.Linear(c.dim, h), nn.GELU(), nn.Dropout(c.dropout))
        self.merge1 = FusedMerge(c.dim, c.dim, c.merge_init)
        self.merge2 = FusedMerge(c.dim, h, c.merge_init)

    def forward(self, x):
        x = self.merge1(x, self.attn(self.norm1(x)))
        return self.merge2(x, self.ffn(self.norm2(x)))


class ConcatViT(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        c = self.config = config or ViTConfig()
        content_dim = c.dim - c.pos_dim if c.position == "concat" else c.dim
        self.patch = nn.Linear(c.in_channels * c.patch_size ** 2, content_dim)
        self.num_tokens = (c.image_size // c.patch_size) ** 2 + 1
        self.cls = nn.Parameter(torch.zeros(1, 1, content_dim))
        self.pos = nn.Parameter(torch.zeros(1, self.num_tokens, c.dim if c.position == "add" else c.pos_dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.pos_fusion = nn.Linear(c.dim + c.pos_dim, c.dim) if c.position == "concat_project" else None
        if self.pos_fusion is not None:
            # Preserve content initially, but let position influence output immediately.
            with torch.no_grad():
                self.pos_fusion.weight[:, :c.dim].copy_(torch.eye(c.dim))
                self.pos_fusion.bias.zero_()
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList((FusedBlock if c.residual == "fused" else Block)(c) for _ in range(c.depth))
        self.norm = make_norm(c)
        self.head = nn.Linear(c.dim, c.num_classes)

    def patchify(self, images):
        """[B,C,H,W] -> [B,N,C*P*P], row-major patches, channel-first pixels."""
        c = self.config
        if images.ndim != 4 or tuple(images.shape[1:]) != (c.in_channels, c.image_size, c.image_size):
            raise ValueError(f"expected [B,{c.in_channels},{c.image_size},{c.image_size}]")
        b, channels, height, width = images.shape
        p = c.patch_size
        return (images.reshape(b, channels, height // p, p, width // p, p)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(b, (height // p) * (width // p), channels * p * p))

    def embed(self, images):
        c = self.config
        x = self.patch(self.patchify(images))
        x = torch.cat((self.cls.expand(x.shape[0], -1, -1), x), dim=1)
        p = self.pos.expand(x.shape[0], -1, -1)
        if c.position == "add":
            x = x + p
        else:
            x = torch.cat((x, p), dim=-1)
            if self.pos_fusion is not None:
                x = self.pos_fusion(x)
        return self.drop(x)

    def forward_features(self, images):
        x = self.embed(images)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, images):
        return self.head(self.forward_features(images)[:, 0])
