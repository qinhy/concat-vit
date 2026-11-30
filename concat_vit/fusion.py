"""Algebraic inference conversion from additive or late-concat blocks to fused blocks."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import torch
from .model import ConcatViT


@torch.no_grad()
def fuse_model(source: ConcatViT) -> ConcatViT:
    """Return independent fused model with equivalent eval-mode function.

    Dropout is inactive in eval; training-mode behavior is not guaranteed
    equivalent. Position mode and all other dimensions are unchanged.
    """
    c = source.config
    ref = next(source.parameters())
    target = ConcatViT(replace(c, residual="fused")).to(device=ref.device, dtype=ref.dtype)
    if c.residual == "fused":
        target.load_state_dict(source.state_dict())
    else:
        # All shared parameters have identical names and dimensions.
        old = source.state_dict()
        new = target.state_dict()
        for name, value in old.items():
            if name in new and new[name].shape == value.shape:
                new[name] = value
        target.load_state_dict(new)
        for src, dst in zip(source.blocks, target.blocks):
            for branch, merge, fused in ((src.attn.proj, src.merge1, dst.merge1.proj),
                                          (src.ffn[3], src.merge2, dst.merge2.proj)):
                if merge is None:
                    left = torch.eye(c.dim, device=ref.device, dtype=ref.dtype)
                    right, bias = branch.weight, branch.bias
                else:
                    left, transform = merge.proj.weight.split(c.dim, dim=1)
                    right = transform @ branch.weight
                    bias = merge.proj.bias + transform @ branch.bias
                fused.weight.copy_(torch.cat((left, right), dim=1))
                fused.bias.copy_(bias)
    return target.train(source.training)


def main(argv=None):
    from .train import load_checkpoint
    p = argparse.ArgumentParser(description="Fuse trained ViT output/merge projections; preserves eval-mode function")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    src, ckpt = load_checkpoint(args.checkpoint)
    fused = fuse_model(src.eval())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**ckpt, "config": asdict(fused.config), "model": fused.state_dict(),
                "fused_from": str(args.checkpoint)}, out)
    print(f"Saved {out}; parameters: {sum(p.numel() for p in src.parameters()):,} -> {sum(p.numel() for p in fused.parameters()):,}")


if __name__ == "__main__":
    main()
