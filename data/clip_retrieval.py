"""Shared CLIP encoding helpers for retrieval artifacts."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor


def pooled(output) -> torch.Tensor:
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    return output[1]


def encode_images(model: CLIPModel, processor: CLIPProcessor, images: list, batch_size: int, device: torch.device) -> torch.Tensor:
    feats = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            inputs = processor(images=images[start : start + batch_size], return_tensors="pt").to(device)
            output = model.vision_model(pixel_values=inputs["pixel_values"], return_dict=True)
            feats.append(F.normalize(model.visual_projection(pooled(output)), dim=-1).cpu())
    return torch.cat(feats)


def encode_texts(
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
            inputs = processor(text=texts[start : start + batch_size], return_tensors="pt", padding=True, truncation=True).to(device)
            output = model.text_model(input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"), return_dict=True)
            feats.append(F.normalize(model.text_projection(pooled(output)), dim=-1))
    return torch.cat(feats)


def retrieval_topk(scores: torch.Tensor, text_to_image: list[int], topk: int) -> dict:
    n_text, n_image = scores.shape
    k_images = min(topk, n_image)
    k_texts = min(topk, n_text)
    t2i_top = torch.topk(scores, k=k_images, dim=1).indices.cpu().tolist()
    i2t_top = torch.topk(scores.T, k=k_texts, dim=1).indices.cpu().tolist()
    img_to_text = [[] for _ in range(n_image)]
    for text_index, image_index in enumerate(text_to_image):
        img_to_text[image_index].append(text_index)
    return {
        "text_to_image": text_to_image,
        "image_to_text": img_to_text,
        "t2i_top": t2i_top,
        "i2t_top": i2t_top,
    }
