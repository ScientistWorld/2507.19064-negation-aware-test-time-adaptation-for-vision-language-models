"""Frozen CLIP baseline for COCO NegBench retrieval artifacts."""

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


def build_artifact(args: argparse.Namespace, csv_path: Path, experiment: str, require_components: bool) -> dict:
    device = _device()
    model = CLIPModel.from_pretrained(args.model_dir, local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.model_dir, local_files_only=True)
    examples = load_coco_retrieval(csv_path, args.image_root, args.limit, require_components=require_components)
    images = load_images(examples)
    captions, text_to_image = flatten_captions(examples, "captions")
    image_features = encode_images(model, processor, images, args.image_batch_size, device).to(device)
    text_features = encode_texts(model, processor, captions, args.text_batch_size, device, grad=False).to(device)
    scores = text_features @ image_features.T
    artifact = {
        "method": "clip_baseline",
        "experiment": experiment,
        "dataset": "coco",
        "image_root": str(args.image_root),
        "num_images": len(examples),
        "num_texts": len(captions),
        "caption_counts": [len(example.captions) for example in examples],
        "trainable_params": 0,
        "total_params": sum(p.numel() for p in model.parameters()),
        "retrieval": retrieval_topk(scores, text_to_image, args.topk),
    }
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("data/downloads/clip-vit-base-patch32"))
    parser.add_argument("--image-root", type=Path, default=COCO_IMAGE_ROOT)
    parser.add_argument("--negated-csv", type=Path, default=NEGATED_CSV)
    parser.add_argument("--normal-csv", type=Path, default=NORMAL_CSV)
    parser.add_argument("--output", type=Path, default=Path("outputs/clip_baseline_coco_retrieval.json"))
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--image-batch-size", type=int, default=128)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--topk", type=int, default=10)
    args = parser.parse_args()

    artifact = build_artifact(args, args.negated_csv, "coco_retrieval_neg", True)
    normal = build_artifact(args, args.normal_csv, "coco_retrieval_normal", False)
    artifact["normal_retrieval"] = normal["retrieval"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
