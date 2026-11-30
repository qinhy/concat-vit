import argparse
import torch
from PIL import Image
from .data import transforms_for
from .train import load_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    a = p.parse_args()
    model, ckpt = load_checkpoint(a.checkpoint)
    if ckpt["dataset"] == "synthetic":
        p.error("synthetic smoke-test models are not image classifiers")
    c = model.config
    with Image.open(a.image) as im:
        im = im.convert("L" if c.in_channels == 1 else "RGB").resize((c.image_size, c.image_size), Image.Resampling.BILINEAR)
        x = transforms_for(ckpt["dataset"])(im).unsqueeze(0)
    model.eval()
    with torch.inference_mode():
        logits = model(x)[0]
    index = logits.argmax().item()
    labels = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"] if ckpt["dataset"] == "cifar10" else [str(i) for i in range(10)]
    print(f"class={index} label={labels[index]} logits={logits.tolist()}")


if __name__ == "__main__":
    main()
