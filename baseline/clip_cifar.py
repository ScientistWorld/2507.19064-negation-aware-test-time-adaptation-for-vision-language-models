"""Frozen CLIP baseline for the CIFAR-10 negation benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

from data.cifar_negation import CLASS_NAMES, candidate_prompts, load_cifar10_split, make_examples


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _pooled(output) -> torch.Tensor:
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    return output[1]


def _encode_image(model: CLIPModel, processor: CLIPProcessor, image, device: torch.device) -> torch.Tensor:
    with torch.no_grad():
        inputs = processor(images=[image], return_tensors="pt").to(device)
        output = model.vision_model(pixel_values=inputs["pixel_values"], return_dict=True)
        return F.normalize(model.visual_projection(_pooled(output)), dim=-1)


def _encode_text(model: CLIPModel, processor: CLIPProcessor, texts: list[str], device: torch.device) -> torch.Tensor:
    with torch.no_grad():
        inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
        output = model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            return_dict=True,
        )
        return F.normalize(model.text_projection(_pooled(output)), dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/downloads/cifar-10-batches-py"))
    parser.add_argument("--model-dir", type=Path, default=Path("data/downloads/clip-vit-base-patch32"))
    parser.add_argument("--output", type=Path, default=Path("outputs/clip_baseline_cifar10.json"))
    parser.add_argument("--split", default="test", choices=["test", "train"])
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = _device()
    model = CLIPModel.from_pretrained(args.model_dir, local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.model_dir, local_files_only=True)
    total = sum(p.numel() for p in model.parameters())

    images, labels = load_cifar10_split(args.data_root, split=args.split, limit=args.limit)
    examples = make_examples(labels, seed=args.seed)
    records = []
    for image, ex in zip(images, examples):
        prompts = candidate_prompts(ex.label, ex.distractor, reversed_task=False)
        rev_prompts = candidate_prompts(ex.label, ex.distractor, reversed_task=True)
        all_prompts = prompts + rev_prompts + [ex.negation, ex.reversed_negation, ex.normal]
        image_feat = _encode_image(model, processor, image, device)
        text_feat = _encode_text(model, processor, all_prompts, device)
        sims = (image_feat @ text_feat.T).squeeze(0)
        records.append(
            {
                "index": ex.index,
                "label": ex.label,
                "distractor": ex.distractor,
                "nc_pred": int(torch.argmax(sims[: len(CLASS_NAMES)]).cpu()),
                "rnc_pred": int(torch.argmax(sims[len(CLASS_NAMES) : 2 * len(CLASS_NAMES)]).cpu()),
                "nc_true_score": float(sims[ex.label].cpu()),
                "rnc_true_score": float(sims[len(CLASS_NAMES) + ex.label].cpu()),
                "pair_nc_score": float(sims[-3].cpu()),
                "pair_rnc_score": float(sims[-2].cpu()),
                "normal_score": float(sims[-1].cpu()),
            }
        )

    artifact = {
        "method": "clip_baseline",
        "experiment": "cifar10_template_negation",
        "split": args.split,
        "num_examples": len(records),
        "trainable_params": 0,
        "total_params": total,
        "history": [],
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
