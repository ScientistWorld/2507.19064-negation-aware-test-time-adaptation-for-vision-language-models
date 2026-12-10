"""NEAT: Negation-Aware Test-Time Adaptation (Han et al., 2025) for CLIP ViT-B/32.

Offline TTA on the unlabeled NegBench COCO Retrieval-Neg captions and images
(paper Sec. IV-B, Table II), following the authors' released code
(hhc1997/NEAT, src/train_TTA.py, README command):

  * trainable parameters: the LayerNorms inside the text transformer blocks
    (layer_norm1/layer_norm2 of the 12 layers; the final LayerNorm is not
    adapted), AdamW lr 2e-4, weight decay 1e-3;
  * the caption stream is processed once in batches of 256, with 3 gradient
    steps per batch;
  * negation-separated candidate selection (Eq. 4):
        S(t_i, v_j) = (t_i^P v_j) * (1 - alpha [t_i^N v_j]_+),  alpha = 1,
    the selected image of each caption is its visual candidate v^_i;
  * refined entropy (Eq. 5): entropy of softmax(v^_i T_B^T / tau1) over the
    batch captions, tau1 = 0.03;
  * semantics reversion (Eq. 7): the reversed caption t-_i is pushed below the
    hardest (least similar) in-batch candidate image,
        L_sr = mean_i max_j [t-_i v^_i - t-_i v^_j]_+ / tau2,  tau2 = 0.07;
  * textual dual-concept debiasing (Eq. 8):
        L_tri = lambda ||t^_i - t^P_i|| + (2 - ||t^_i - t-_i||),  lambda = 5;
  * loss = L_ent + L_sr + L_tri.

After adaptation the adapted tensors are written as a submission:
outputs/<name>/adapted_weights.safetensors (see data/clip_io.py).

The flags below also express the ablations / variants used by the audit
(loss weights, steps, epochs, learning rate, parameter subset, stream order).
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.clip_io import declare, encode_image_files, load_clip, pad_batch, save_submission, text_features, tokenize  # noqa: E402
from data.negbench_tta import load_tta_captions, tta_image_paths  # noqa: E402


def select_parameters(model, subset: str) -> list[str]:
    names = []
    for name, _ in model.named_parameters():
        text_block_ln = name.startswith("text_model.encoder.layers.") and (".layer_norm1." in name or ".layer_norm2." in name)
        if subset == "text_ln":
            keep = text_block_ln
        elif subset == "text_ln_final":
            keep = text_block_ln or name.startswith("text_model.final_layer_norm.")
        elif subset == "all_text":
            keep = name.startswith("text_model.") or name.startswith("text_projection")
        else:
            raise ValueError(subset)
        if keep:
            names.append(name)
    return names


def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def semantics_reversion_loss(scores: torch.Tensor, tau: float) -> torch.Tensor:
    """scores[i, j] = reversed caption i vs candidate image j; hardest = least similar j != i."""
    diagonal = scores.diag().view(-1, 1)
    cost = (diagonal - scores).clamp(min=0)
    eye = torch.eye(scores.size(0), dtype=torch.bool, device=scores.device)
    cost = cost.masked_fill(eye, 0)
    return cost.max(dim=1).values.mean() / tau


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", default="clip_neat")
    p.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    p.add_argument("--params", default="text_ln", choices=["text_ln", "text_ln_final", "all_text"])
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--wd", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--steps", type=int, default=3, help="gradient steps per batch")
    p.add_argument("--epochs", type=int, default=1, help="passes over the caption stream")
    p.add_argument("--tau1", type=float, default=0.03)
    p.add_argument("--tau2", type=float, default=0.07)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=5.0)
    p.add_argument("--w-ent", type=float, default=1.0)
    p.add_argument("--w-sr", type=float, default=1.0)
    p.add_argument("--w-tri", type=float, default=1.0)
    p.add_argument("--tri-pos-only", action="store_true", help="only the lambda||t - t^P|| term of L_tri")
    p.add_argument("--order-seed", type=int, default=0, help="0 = the released stream order; >0 reshuffles it")
    p.add_argument("--max-batches", type=int, default=0, help="debug: stop after this many batches")
    args = p.parse_args()

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out_dir = args.outputs_dir / args.name
    info = {"method": args.name, "algorithm": "NEAT", "config": vars(args) | {"outputs_dir": str(args.outputs_dir)}}
    declare(out_dir, info)

    t0 = time.time()
    model, tokenizer = load_clip()
    dev = next(model.parameters()).device
    captions = load_tta_captions()
    pool = encode_image_files(model, tta_image_paths(), cache_name="coco_tta_images").to(dev)
    fields = ("caption", "pos_caption", "neg_caption", "inverted_caption")
    ids = {f: tokenize(tokenizer, [c[f] for c in captions]) for f in fields}
    print(f"captions {len(captions)} images {pool.shape[0]} setup {time.time() - t0:.0f}s", flush=True)

    names = select_parameters(model, args.params)
    for name, param in model.named_parameters():
        param.requires_grad_(name in names)
    params = [param for name, param in model.named_parameters() if name in names]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    # CLIP ViT-B/32 has no dropout (dropout = attention_dropout = 0), so train and
    # eval mode compute the same thing; the model stays in eval mode because
    # transformers>=5 PreTrainedModel.train() tries to fetch hub kernels (no
    # internet on compute nodes). Gradients flow normally in eval mode.

    order = list(range(len(captions)))
    if args.order_seed:
        random.Random(args.order_seed).shuffle(order)
    history = []
    batches = 0
    for epoch in range(args.epochs):
        for start in range(0, len(order), args.batch_size):
            idx = order[start : start + args.batch_size]
            toks = {f: pad_batch(tokenizer, [ids[f][i] for i in idx], dev) for f in fields}
            for _ in range(args.steps):
                text = text_features(model, toks["caption"])
                pos = text_features(model, toks["pos_caption"])
                neg = text_features(model, toks["neg_caption"])
                inv = text_features(model, toks["inverted_caption"])
                with torch.no_grad():
                    refined = (pos @ pool.T) * (1.0 - args.alpha * torch.relu(neg @ pool.T))
                    candidates = pool[refined.argmax(dim=1)]
                outputs = text @ candidates.T  # (captions, candidates)
                l_ent = softmax_entropy(outputs.T / args.tau1).mean()
                l_sr = semantics_reversion_loss(inv @ candidates.T, args.tau2)
                l_pos = torch.linalg.vector_norm(text - pos, dim=1).mean()
                l_inv = (2.0 - torch.linalg.vector_norm(text - inv, dim=1)).mean()
                l_tri = args.lam * l_pos if args.tri_pos_only else args.lam * l_pos + l_inv
                loss = args.w_ent * l_ent + args.w_sr * l_sr + args.w_tri * l_tri
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            history.append({"epoch": epoch, "batch": start // args.batch_size, "loss": round(float(loss), 5),
                            "ent": round(float(l_ent), 5), "sr": round(float(l_sr), 5), "tri": round(float(l_tri), 5)})
            batches += 1
            if args.max_batches and batches >= args.max_batches:
                break
        if args.max_batches and batches >= args.max_batches:
            break
    print("last losses", history[-1], f"adapt {time.time() - t0:.0f}s", flush=True)
    save_submission(model, out_dir, names, info | {"history": history, "seconds": round(time.time() - t0, 1)})
    print("wrote", out_dir, flush=True)


if __name__ == "__main__":
    main()
