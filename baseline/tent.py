"""TENT-style test-time adaptation baseline (Wang et al., 2021) for CLIP ViT-B/32.

One of the paper's TTA comparison methods (Table III): minimize the entropy of
each negated caption's softmax over the whole image pool (temperature 0.03),
updating the same text-transformer LayerNorms as the paper's method, one
gradient step per batch of 256 captions, AdamW lr 2e-4, weight decay 1e-3.
Negation is not treated specially.

Writes outputs/<name>/adapted_weights.safetensors (see data/clip_io.py). The
frozen model needs no run: the evaluators always score it as clip_baseline.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.clip_io import declare, encode_image_files, load_clip, pad_batch, save_submission, text_features, tokenize  # noqa: E402
from data.negbench_tta import load_tta_captions, tta_image_paths  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", default="tent")
    p.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--wd", type=float, default=1e-3)
    p.add_argument("--tau", type=float, default=0.03)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--steps", type=int, default=1)
    args = p.parse_args()

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    out_dir = args.outputs_dir / args.name
    info = {"method": args.name, "algorithm": "TENT", "config": vars(args) | {"outputs_dir": str(args.outputs_dir)}}
    declare(out_dir, info)

    t0 = time.time()
    model, tokenizer = load_clip()
    dev = next(model.parameters()).device
    captions = [c["caption"] for c in load_tta_captions()]
    pool = encode_image_files(model, tta_image_paths(), cache_name="coco_tta_images").to(dev)
    ids = tokenize(tokenizer, captions)
    names = [n for n, _ in model.named_parameters()
             if n.startswith("text_model.encoder.layers.") and (".layer_norm1." in n or ".layer_norm2." in n)]
    for name, param in model.named_parameters():
        param.requires_grad_(name in names)
    optimizer = torch.optim.AdamW([q for n, q in model.named_parameters() if n in names], lr=args.lr, weight_decay=args.wd)
    # CLIP ViT-B/32 has no dropout (dropout = attention_dropout = 0), so train and
    # eval mode compute the same thing; the model stays in eval mode because
    # transformers>=5 PreTrainedModel.train() tries to fetch hub kernels (no
    # internet on compute nodes). Gradients flow normally in eval mode.
    for start in range(0, len(ids), args.batch_size):
        batch = pad_batch(tokenizer, ids[start : start + args.batch_size], dev)
        for _ in range(args.steps):
            logits = text_features(model, batch) @ pool.T / args.tau
            loss = -(logits.softmax(1) * logits.log_softmax(1)).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    save_submission(model, out_dir, names, info | {"seconds": round(time.time() - t0, 1)})
    print("wrote", out_dir, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
