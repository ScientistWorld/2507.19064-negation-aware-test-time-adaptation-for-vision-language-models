"""COCO NegBench retrieval data utilities.

The released NEAT repository includes the LLM-processed COCO retrieval CSVs
used by the paper. This module keeps loading and path rewriting outside the
method implementation so evaluation can be reused by alternate methods.
"""

from __future__ import annotations

import argparse
import ast
import csv
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


NEGATED_CSV = Path("data/negbench/COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true_logic_inversion.csv")
NORMAL_CSV = Path("data/negbench/COCO_val_retrieval.csv")
COCO_IMAGE_ROOT = Path("data/downloads/coco-val2017")


@dataclass(frozen=True)
class COCORetrievalExample:
    index: int
    image_id: int
    image_path: Path
    captions: list[str]
    pos_captions: list[str]
    neg_captions: list[str]
    inverted_captions: list[str]


def _parse_list(value: str) -> list[str]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected list-valued CSV cell, got {type(parsed)!r}")
    return [str(item) for item in parsed]


def _local_image_path(raw_path: str, image_root: Path) -> Path:
    return Path(image_root) / Path(raw_path).name


def load_coco_retrieval(
    csv_path: Path,
    image_root: Path = COCO_IMAGE_ROOT,
    limit: int | None = None,
    require_components: bool = True,
) -> list[COCORetrievalExample]:
    """Load COCO retrieval rows from a NegBench-format CSV."""
    rows: list[COCORetrievalExample] = []
    with Path(csv_path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            if limit is not None and index >= limit:
                break
            captions = _parse_list(row["captions"])
            if require_components:
                pos = _parse_list(row["pos_captions"])
                neg = _parse_list(row["neg_captions"])
                inv = _parse_list(row["inverted_captions"])
            else:
                pos = captions
                neg = ["" for _ in captions]
                inv = captions
            rows.append(
                COCORetrievalExample(
                    index=index,
                    image_id=int(row["image_id"]),
                    image_path=_local_image_path(row["filepath"], image_root),
                    captions=captions,
                    pos_captions=pos,
                    neg_captions=neg,
                    inverted_captions=inv,
                )
            )
    return rows


def load_images(examples: list[COCORetrievalExample]) -> list[Image.Image]:
    images = []
    for example in examples:
        if not example.image_path.exists():
            raise FileNotFoundError(f"Missing COCO image: {example.image_path}")
        images.append(Image.open(example.image_path).convert("RGB"))
    return images


def flatten_captions(examples: list[COCORetrievalExample], field: str = "captions") -> tuple[list[str], list[int]]:
    texts: list[str] = []
    text_to_image: list[int] = []
    for image_index, example in enumerate(examples):
        captions = getattr(example, field)
        for caption in captions:
            texts.append(caption)
            text_to_image.append(image_index)
    return texts, text_to_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=NEGATED_CSV)
    parser.add_argument("--image-root", type=Path, default=COCO_IMAGE_ROOT)
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args()
    examples = load_coco_retrieval(args.csv, args.image_root, args.limit)
    print(f"loaded {len(examples)} COCO retrieval rows")
    print(examples[0])


if __name__ == "__main__":
    main()
