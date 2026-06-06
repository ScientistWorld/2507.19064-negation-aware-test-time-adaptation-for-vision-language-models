"""NEAT test-time adaptation for CIFAR-10 negation prompts.

This implements the paper's core computation at a scaled benchmark size:
only text-encoder LayerNorm parameters are updated at test time using
negation-separated entropy refinement, semantic reversion learning, and
textual dual-concept debiasing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

from data.cifar_negation import (
    DATASET_ROOTS,
    candidate_prompts,
    load_cifar_split,
    make_examples,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _pooled(output) -> torch.Tensor:
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    return output[1]


def _encode_images(model: CLIPModel, processor: CLIPProcessor, images: list, batch_size: int, device: torch.device) -> torch.Tensor:
    feats = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            inputs = processor(images=batch, return_tensors="pt").to(device)
            output = model.vision_model(pixel_values=inputs["pixel_values"], return_dict=True)
            feat = model.visual_projection(_pooled(output))
            feats.append(F.normalize(feat, dim=-1).cpu())
    return torch.cat(feats, dim=0)


def _encode_texts(
    model: CLIPModel,
    processor: CLIPProcessor,
    texts: list[str],
    batch_size: int,
    device: torch.device,
    grad: bool = False,
) -> torch.Tensor:
    feats = []
    context = torch.enable_grad() if grad else torch.no_grad()
    with context:
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True).to(device)
            output = model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                return_dict=True,
            )
            feat = model.text_projection(_pooled(output))
            feats.append(F.normalize(feat, dim=-1))
    return torch.cat(feats, dim=0)


def _trainable_layer_norm_parameters(model: CLIPModel) -> tuple[list[torch.nn.Parameter], int, int]:
    total = sum(p.numel() for p in model.parameters())
    params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        param.requires_grad_(False)
        if name.startswith("text_model.") and ("layer_norm" in name or "final_layer_norm" in name):
            param.requires_grad_(True)
            params.append(param)
    trainable = sum(p.numel() for p in params)
    return params, trainable, total


def _batch_indices(n: int, batch_size: int) -> Iterable[torch.Tensor]:
    for start in range(0, n, batch_size):
        yield torch.arange(start, min(start + batch_size, n))


def adapt_neat(args: argparse.Namespace) -> dict:
    device = _device()
    model = CLIPModel.from_pretrained(args.model_dir, local_files_only=True).to(device)
    processor = CLIPProcessor.from_pretrained(args.model_dir, local_files_only=True)
    params, trainable, total = _trainable_layer_norm_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    data_root = args.data_root or DATASET_ROOTS[args.dataset]
    images, labels, class_names = load_cifar_split(data_root, dataset=args.dataset, split=args.split, limit=args.limit)
    examples = make_examples(labels, seed=args.seed, class_names=class_names)
    visual_pool = _encode_images(model, processor, images, args.image_batch_size, device).to(device)

    history = []
    for epoch in range(args.epochs):
        for idx in _batch_indices(len(examples), args.batch_size):
            batch = [examples[i] for i in idx.tolist()]
            nc = [ex.negation for ex in batch]
            pos = [ex.positive_component for ex in batch]
            neg = [ex.negative_component for ex in batch]
            rev = [ex.reversed_negation for ex in batch]

            nc_feat = _encode_texts(model, processor, nc, args.text_batch_size, device, grad=True)
            pos_feat = _encode_texts(model, processor, pos, args.text_batch_size, device, grad=True)
            neg_feat = _encode_texts(model, processor, neg, args.text_batch_size, device, grad=True)
            rev_feat = _encode_texts(model, processor, rev, args.text_batch_size, device, grad=True)

            with torch.no_grad():
                pos_sim = pos_feat.detach() @ visual_pool.T
                neg_sim = neg_feat.detach() @ visual_pool.T
                refined = pos_sim * (1.0 - args.alpha * torch.relu(neg_sim))
                selected = refined.argmax(dim=1)
                paired_visual = visual_pool[selected]
                rev_sim_all = rev_feat.detach() @ visual_pool.T
                rev_sim_all[torch.arange(len(batch), device=device), selected] = float("inf")
                hardest = rev_sim_all.argmin(dim=1)
                hard_visual = visual_pool[hardest]

            logits = paired_visual @ nc_feat.T / args.tau1
            prob = logits.softmax(dim=1)
            entropy = -(prob * prob.clamp_min(1e-8).log()).sum(dim=1).mean()

            paired_sim = (rev_feat * paired_visual).sum(dim=1)
            hard_sim = (rev_feat * hard_visual).sum(dim=1)
            reversion = F.softplus((paired_sim - hard_sim) / args.tau2).mean()

            triplet = (
                args.lambda_tri * torch.linalg.vector_norm(nc_feat - pos_feat, dim=1)
                + (2.0 - torch.linalg.vector_norm(nc_feat - rev_feat, dim=1))
            ).mean()
            loss = entropy + args.sr_weight * reversion + args.tri_weight * triplet

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(loss.detach().cpu()),
                    "entropy": float(entropy.detach().cpu()),
                    "reversion": float(reversion.detach().cpu()),
                    "triplet": float(triplet.detach().cpu()),
                }
            )
    return {
        "model": model,
        "processor": processor,
        "images": images,
        "labels": labels,
        "examples": examples,
        "class_names": class_names,
        "trainable_params": trainable,
        "total_params": total,
        "history": history,
        "device": device,
    }


def predict(args: argparse.Namespace, state: dict) -> dict:
    model: CLIPModel = state["model"]
    processor: CLIPProcessor = state["processor"]
    images = state["images"]
    examples = state["examples"]
    class_names = state["class_names"]
    device: torch.device = state["device"]

    image_features = _encode_images(model, processor, images, args.image_batch_size, device).to(device)
    records = []
    for i, ex in enumerate(examples):
        prompts = candidate_prompts(ex.label, ex.distractor, reversed_task=False, class_names=class_names)
        rev_prompts = candidate_prompts(ex.label, ex.distractor, reversed_task=True, class_names=class_names)
        all_prompts = prompts + rev_prompts + [ex.negation, ex.reversed_negation, ex.normal]
        text_features = _encode_texts(model, processor, all_prompts, args.text_batch_size, device, grad=False)
        image_feature = image_features[i : i + 1]
        sims = (image_feature @ text_features.T).squeeze(0)
        nc_pred = int(torch.argmax(sims[: len(class_names)]).cpu())
        rnc_pred = int(torch.argmax(sims[len(class_names) : 2 * len(class_names)]).cpu())
        records.append(
            {
                "index": ex.index,
                "label": ex.label,
                "distractor": ex.distractor,
                "nc_pred": nc_pred,
                "rnc_pred": rnc_pred,
                "nc_true_score": float(sims[ex.label].cpu()),
                "rnc_true_score": float(sims[len(class_names) + ex.label].cpu()),
                "pair_nc_score": float(sims[-3].cpu()),
                "pair_rnc_score": float(sims[-2].cpu()),
                "normal_score": float(sims[-1].cpu()),
            }
        )

    artifact = {
        "method": args.method_name,
        "experiment": f"{args.dataset}_template_negation",
        "dataset": args.dataset,
        "split": args.split,
        "seed": args.seed,
        "num_examples": len(records),
        "trainable_params": state["trainable_params"],
        "total_params": state["total_params"],
        "history": state["history"],
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2))
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=Path("data/downloads/clip-vit-base-patch32"))
    parser.add_argument("--output", type=Path, default=Path("outputs/neat_cifar10.json"))
    parser.add_argument("--split", default="test", choices=["test", "train"])
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--image-batch-size", type=int, default=256)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--tau1", type=float, default=0.03)
    parser.add_argument("--tau2", type=float, default=0.07)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--lambda-tri", type=float, default=5.0)
    parser.add_argument("--sr-weight", type=float, default=1.0)
    parser.add_argument("--tri-weight", type=float, default=0.1)
    parser.add_argument("--method-name", default="clip_neat")
    args = parser.parse_args()

    state = adapt_neat(args)
    predict(args, state)


if __name__ == "__main__":
    main()
