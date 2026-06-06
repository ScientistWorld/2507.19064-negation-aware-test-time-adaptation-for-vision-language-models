"""NEAT test-time adaptation for COCO NegBench retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import CLIPModel, CLIPProcessor

from data.clip_retrieval import encode_images, encode_texts, retrieval_topk
from data.coco_negbench import COCO_IMAGE_ROOT, NEGATED_CSV, NORMAL_CSV, flatten_captions, load_coco_retrieval, load_images


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _trainable_layer_norm_parameters(model: CLIPModel) -> tuple[list[torch.nn.Parameter], int, int]:
    total = sum(p.numel() for p in model.parameters())
    params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        param.requires_grad_(False)
        if name.startswith("text_model.") and ("layer_norm" in name or "final_layer_norm" in name):
            param.requires_grad_(True)
            params.append(param)
    return params, sum(p.numel() for p in params), total


def _flatten_components(examples, field: str) -> list[str]:
    texts: list[str] = []
    for example in examples:
        texts.extend(getattr(example, field))
    return texts


def adapt(args: argparse.Namespace) -> tuple[CLIPModel, CLIPProcessor, dict]:
    device = _device()
    model = CLIPModel.from_pretrained(args.model_dir, local_files_only=True).to(device)
    processor = CLIPProcessor.from_pretrained(args.model_dir, local_files_only=True)
    params, trainable, total = _trainable_layer_norm_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    examples = load_coco_retrieval(args.negated_csv, args.image_root, args.limit, require_components=True)
    images = load_images(examples)
    captions, _ = flatten_captions(examples, "captions")
    pos_captions = _flatten_components(examples, "pos_captions")
    neg_captions = _flatten_components(examples, "neg_captions")
    inv_captions = _flatten_components(examples, "inverted_captions")
    visual_pool = encode_images(model, processor, images, args.image_batch_size, device).to(device)

    history = []
    n_text = len(captions)
    for epoch in range(args.epochs):
        for start in range(0, n_text, args.batch_size):
            stop = min(start + args.batch_size, n_text)
            batch = slice(start, stop)
            text_feat = encode_texts(model, processor, captions[batch], args.text_batch_size, device, grad=True)
            pos_feat = encode_texts(model, processor, pos_captions[batch], args.text_batch_size, device, grad=True)
            neg_feat = encode_texts(model, processor, neg_captions[batch], args.text_batch_size, device, grad=True)
            inv_feat = encode_texts(model, processor, inv_captions[batch], args.text_batch_size, device, grad=True)

            with torch.no_grad():
                pos_scores = pos_feat.detach() @ visual_pool.T
                neg_scores = neg_feat.detach() @ visual_pool.T
                refined_scores = pos_scores * (1.0 - args.alpha * torch.relu(neg_scores))
                selected = refined_scores.argmax(dim=1)
                paired_visual = visual_pool[selected]
                inv_scores = inv_feat.detach() @ visual_pool.T
                inv_scores[torch.arange(inv_scores.size(0), device=device), selected] = float("inf")
                hardest = inv_scores.argmin(dim=1)
                hard_visual = visual_pool[hardest]

            entropy_logits = paired_visual @ text_feat.T / args.tau1
            prob = entropy_logits.softmax(dim=1)
            loss_entropy = -(prob * prob.clamp_min(1e-8).log()).sum(dim=1).mean()
            paired_sim = (inv_feat * paired_visual).sum(dim=1)
            hard_sim = (inv_feat * hard_visual).sum(dim=1)
            loss_sr = torch.nn.functional.softplus((paired_sim - hard_sim) / args.tau2).mean()
            loss_tri = (
                args.lambda_tri * torch.linalg.vector_norm(text_feat - pos_feat, dim=1)
                + (2.0 - torch.linalg.vector_norm(text_feat - inv_feat, dim=1))
            ).mean()
            loss = loss_entropy + loss_sr + loss_tri

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(loss.detach().cpu()),
                    "entropy": float(loss_entropy.detach().cpu()),
                    "semantic_reversion": float(loss_sr.detach().cpu()),
                    "textual_debiasing": float(loss_tri.detach().cpu()),
                }
            )
    state = {"trainable_params": trainable, "total_params": total, "history": history}
    return model, processor, state


def score_retrieval(args: argparse.Namespace, model: CLIPModel, processor: CLIPProcessor, csv_path: Path, require_components: bool) -> tuple[dict, int, int, list[int]]:
    device = _device()
    examples = load_coco_retrieval(csv_path, args.image_root, args.limit, require_components=require_components)
    images = load_images(examples)
    captions, text_to_image = flatten_captions(examples, "captions")
    image_features = encode_images(model, processor, images, args.image_batch_size, device).to(device)
    text_features = encode_texts(model, processor, captions, args.text_batch_size, device, grad=False).to(device)
    scores = text_features @ image_features.T
    return retrieval_topk(scores, text_to_image, args.topk), len(examples), len(captions), [len(example.captions) for example in examples]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("data/downloads/clip-vit-base-patch32"))
    parser.add_argument("--image-root", type=Path, default=COCO_IMAGE_ROOT)
    parser.add_argument("--negated-csv", type=Path, default=NEGATED_CSV)
    parser.add_argument("--normal-csv", type=Path, default=NORMAL_CSV)
    parser.add_argument("--output", type=Path, default=Path("outputs/neat_coco_retrieval.json"))
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--image-batch-size", type=int, default=128)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--tau1", type=float, default=0.03)
    parser.add_argument("--tau2", type=float, default=0.07)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--lambda-tri", type=float, default=5.0)
    args = parser.parse_args()

    model, processor, state = adapt(args)
    neg_retrieval, n_images, n_texts, caption_counts = score_retrieval(args, model, processor, args.negated_csv, True)
    normal_retrieval, _, _, _ = score_retrieval(args, model, processor, args.normal_csv, False)
    artifact = {
        "method": "clip_neat",
        "experiment": "coco_retrieval_neg",
        "dataset": "coco",
        "image_root": str(args.image_root),
        "num_images": n_images,
        "num_texts": n_texts,
        "caption_counts": caption_counts,
        "trainable_params": state["trainable_params"],
        "total_params": state["total_params"],
        "history": state["history"],
        "retrieval": neg_retrieval,
        "normal_retrieval": normal_retrieval,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
