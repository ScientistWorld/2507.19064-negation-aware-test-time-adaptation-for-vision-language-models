"""CLIP ViT-B/32 helpers for methods and baselines.

The image preprocessing and text encoding below match what the evaluators do
(resize the short side to 224 with bicubic resampling, center-crop 224, CLIP
mean/std normalization; CLIP tokenizer with truncation to 77 tokens; pooled
text/image output through the projection, L2-normalized), so a method adapts on
the same features the evaluator scores.

Submission contract (read by eval/*/evaluate.py):
  outputs/<method>/adapted_weights.safetensors   tensors named as in
      CLIPModel.named_parameters(); each overwrites the pretrained value.
  outputs/<method>/method.json                   optional notes; written at the
      start of a run so a run that crashes is still scored (as failed).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MODEL_DIR = Path("data/downloads/clip-vit-base-patch32")
CACHE_DIR = Path("data/downloads/cache")
MEAN = np.asarray((0.48145466, 0.4578275, 0.40821073), dtype=np.float32)
STD = np.asarray((0.26862954, 0.26130258, 0.27577711), dtype=np.float32)
WEIGHTS_FILE = "adapted_weights.safetensors"


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_clip(model_dir: Path = MODEL_DIR, dev: torch.device | None = None):
    from transformers import AutoTokenizer, CLIPModel

    model = CLIPModel.from_pretrained(str(model_dir), local_files_only=True).float()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    return model.to(dev or device()).eval(), tokenizer


def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    w, h = image.size
    if w <= h:
        nw, nh = 224, int(224 * h / w)
    else:
        nw, nh = int(224 * w / h), 224
    image = image.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - 224) // 2, (nh - 224) // 2
    image = image.crop((left, top, left + 224, top + 224))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return ((arr - MEAN) / STD).transpose(2, 0, 1)


@torch.no_grad()
def encode_pil_images(model, images: Iterable[Image.Image], batch_size: int = 256) -> torch.Tensor:
    dev = next(model.parameters()).device
    feats, batch = [], []

    def flush():
        pixels = torch.from_numpy(np.stack(batch)).to(dev)
        out = model.vision_model(pixel_values=pixels)
        feats.append(F.normalize(model.visual_projection(out.pooler_output).float(), dim=-1).cpu())
        batch.clear()

    for image in images:
        batch.append(preprocess_image(image))
        if len(batch) == batch_size:
            flush()
    if batch:
        flush()
    return torch.cat(feats)


def encode_image_files(model, paths: Sequence[Path], cache_name: str | None = None) -> torch.Tensor:
    """Frozen-encoder features of image files, optionally cached under data/downloads/cache/."""
    key = hashlib.sha256("\n".join(str(Path(p).name) for p in paths).encode()).hexdigest()[:16]
    cache = CACHE_DIR / f"{cache_name}_{key}.pt" if cache_name else None
    if cache is not None and cache.exists():
        return torch.load(cache, weights_only=True)
    def load(p):
        with Image.open(p) as im:
            return im.convert("RGB")

    feats = encode_pil_images(model, (load(p) for p in paths))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(feats, cache)
    return feats


def tokenize(tokenizer, texts: Sequence[str]) -> list[list[int]]:
    """Token ids (truncated to 77) without padding; pad per batch with pad_batch()."""
    return tokenizer(list(texts), truncation=True, max_length=77)["input_ids"]


def pad_batch(tokenizer, ids: Sequence[Sequence[int]], dev: torch.device) -> dict:
    width = max(len(x) for x in ids)
    pad = tokenizer.pad_token_id
    input_ids = torch.full((len(ids), width), pad, dtype=torch.long)
    mask = torch.zeros((len(ids), width), dtype=torch.long)
    for i, row in enumerate(ids):
        input_ids[i, : len(row)] = torch.tensor(row, dtype=torch.long)
        mask[i, : len(row)] = 1
    return {"input_ids": input_ids.to(dev), "attention_mask": mask.to(dev)}


def text_features(model, batch: dict) -> torch.Tensor:
    out = model.text_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    return F.normalize(model.text_projection(out.pooler_output).float(), dim=-1)


@torch.no_grad()
def encode_texts(model, tokenizer, texts: Sequence[str], batch_size: int = 512) -> torch.Tensor:
    dev = next(model.parameters()).device
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    feats = torch.empty(len(texts), model.config.projection_dim)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True, max_length=77, return_tensors="pt")
        batch = {"input_ids": enc["input_ids"].to(dev), "attention_mask": enc["attention_mask"].to(dev)}
        feats[idx] = text_features(model, batch).cpu()
    return feats


def declare(out_dir: Path, info: dict) -> None:
    """Mark outputs/<method>/ as a run; if no weights follow, the run is scored as failed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = out_dir / WEIGHTS_FILE
    if weights.exists():
        weights.unlink()
    (out_dir / "method.json").write_text(json.dumps({**info, "status": "running"}, indent=2))


def save_submission(model, out_dir: Path, names: Iterable[str], info: dict) -> None:
    from safetensors.torch import save_file

    params = dict(model.named_parameters())
    tensors = {n: params[n].detach().float().cpu().contiguous() for n in names}
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / WEIGHTS_FILE))
    (out_dir / "method.json").write_text(json.dumps({**info, "status": "done"}, indent=2))
