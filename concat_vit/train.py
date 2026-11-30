import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import time
import torch
from torch import nn
from .model import ConcatViT, ViTConfig
from .data import loaders


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = ConcatViT(ViTConfig(**ckpt["config"])).to(device)
    state = ckpt["model"]
    # v0.1.0 patch weights used [out, C, P, P]. Flatten in the same
    # channel-first pixel order as patchify, with no convolution operation.
    w = state["patch.weight"]
    if w.ndim == 4:
        c = model.config
        expected = (model.patch.out_features, c.in_channels, c.patch_size, c.patch_size)
        if tuple(w.shape) != expected:
            raise ValueError(f"unexpected legacy patch weight shape: {tuple(w.shape)}")
        state = dict(state)
        state["patch.weight"] = w.reshape(w.shape[0], -1)
        ckpt["model"] = state
    model.load_state_dict(state)
    return model, ckpt


def epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total = correct = 0
    loss_sum = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if optimizer is not None:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += y.numel()
            loss_sum += loss.detach().item() * y.numel()
            correct += (logits.detach().argmax(-1) == y).sum().item()
    return {"loss": loss_sum / total, "accuracy": correct / total, "samples": total}


def main(argv=None):
    p = argparse.ArgumentParser(description="Train floating-point ConcatViT or additive baseline")
    p.add_argument("--dataset", choices=["mnist", "cifar10", "synthetic"], default="mnist")
    p.add_argument("--data-root", default="data")
    p.add_argument("--download", action="store_true")
    p.add_argument("--out", default="runs/concatvit")
    p.add_argument("--init-from", help="Initialize from compatible checkpoint; automatically fuse add/concat blocks if requested")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0, help="CPU intra-op threads; 0 uses PyTorch default")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--patch-size", type=int, default=4)
    p.add_argument("--mlp-ratio", type=float, default=2.0)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--residual", choices=["fused", "concat", "add"], default="fused")
    p.add_argument("--position", choices=["concat_project", "concat", "add"], default="concat")
    p.add_argument("--pos-dim", type=int, default=16)
    p.add_argument("--norm", choices=["layernorm", "dyt", "harddyt"], default="layernorm")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--merge-init", choices=["residual", "identity", "random"], default="residual")
    a = p.parse_args(argv)
    if a.epochs < 1 or a.batch_size < 1 or a.lr <= 0:
        p.error("positive epochs, batch-size and lr required")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    size, ch, classes = (32,3,10) if a.dataset == "cifar10" else (28,1,2 if a.dataset == "synthetic" else 10)
    c = ViTConfig(image_size=size, in_channels=ch, num_classes=classes, patch_size=a.patch_size,
                  dim=a.dim, depth=a.depth, heads=a.heads, mlp_ratio=a.mlp_ratio, dropout=a.dropout,
                  residual=a.residual, position=a.position, pos_dim=a.pos_dim, norm=a.norm,
                  alpha=a.alpha, merge_init=a.merge_init)
    model = ConcatViT(c).to(device)
    if a.init_from:
        source, source_ckpt = load_checkpoint(a.init_from, device)
        if c.residual == "fused" and source.config.residual != "fused":
            from .fusion import fuse_model
            source = fuse_model(source)
        # Initialization choices affect fresh weights only; dropout is allowed to change.
        from dataclasses import replace
        if replace(source.config, merge_init=c.merge_init, dropout=c.dropout) != c:
            raise ValueError("--init-from requires matching model configuration (except merge_init, dropout, or conversion to fused)")
        model.load_state_dict(source.state_dict())
    train, val, test = loaders(a.dataset, a.data_root, a.batch_size, a.seed, a.workers, a.download, device.type == "cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = {"config": asdict(c), "args": vars(a), "parameters": sum(p.numel() for p in model.parameters())}
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)
    history = []; best = -1.0; start = time.monotonic()
    for e in range(1, a.epochs + 1):
        tr = epoch(model, train, device, opt)
        va = epoch(model, val, device)
        row = {"epoch": e, "train": tr, "val": va, "lr": opt.param_groups[0]["lr"]}
        history.append(row); sched.step()
        ckpt = {"config": asdict(c), "dataset": a.dataset, "model": model.state_dict(), "epoch": e, "validation": va}
        torch.save(ckpt, out / "last.pt")
        if va["accuracy"] > best:
            best = va["accuracy"]
            torch.save(ckpt, out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))
        elapsed = time.monotonic()-start
        print(f"epoch {e}/{a.epochs} train={tr['accuracy']:.4%} val={va['accuracy']:.4%} loss={va['loss']:.5f} elapsed={elapsed:.1f}s ETA={elapsed/e*(a.epochs-e):.1f}s", flush=True)
    model, ckpt = load_checkpoint(out / "best.pt", device)
    result = {**meta, "best_epoch": ckpt["epoch"], "validation_best": best, "test": epoch(model, test, device)}
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    main()
