"""Unlabeled COCO Retrieval-Neg adaptation data (method-visible).

data/negbench_tta/coco_tta_captions.jsonl holds every negated caption of the
NegBench COCO Retrieval-Neg release (25,014 captions, 5,000 val2017 images),
with the LLM-parsed components the release provides:
  caption           the negated query, e.g. "A man sits on his surfboard on the beach, with no car in sight."
  pos_caption       its affirmative part ("A man sits on his surfboard on the beach")
  neg_caption       the negated concept restated affirmatively ("car present in sight")
  inverted_caption  the caption with present and absent concepts swapped
The captions are in a fixed shuffled order and carry no image id: which image a
caption describes is the answer the benchmark scores.

data/negbench_tta/coco_tta_images.txt lists the 5,000 image files (sorted) in
data/downloads/coco-val2017/.
"""

from __future__ import annotations

import json
from pathlib import Path

TTA_DIR = Path("data/negbench_tta")
COCO_DIR = Path("data/downloads/coco-val2017")


def load_tta_captions(path: Path = TTA_DIR / "coco_tta_captions.jsonl") -> list[dict]:
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def tta_image_paths(image_root: Path = COCO_DIR, listing: Path = TTA_DIR / "coco_tta_images.txt") -> list[Path]:
    names = [line.strip() for line in Path(listing).read_text().splitlines() if line.strip()]
    return [Path(image_root) / name for name in names]
