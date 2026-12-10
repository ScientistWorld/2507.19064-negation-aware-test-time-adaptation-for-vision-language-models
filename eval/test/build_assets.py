"""Build every derived benchmark file from the public NegBench release.

This script lives in eval/test/ because it can regenerate the hidden answer
keys. It is stdlib-only and deterministic. It writes:

  data/negbench_tta/coco_tta_captions.jsonl   method-visible, unlabeled: every
                                             negated COCO caption with its
                                             LLM-parsed components, in a fixed
                                             shuffled order and with no image id
  data/negbench_tta/coco_tta_images.txt       method-visible: the 5,000 COCO
                                             val2017 image file names (sorted)
  eval/train/assets/coco_train.json           visible slice: galleries + the
                                             answer key of the visible ~20% of images
  eval/test/assets/coco_test.json             hidden slice: galleries + the
                                             answer key of the hidden ~80% of images,
                                             plus sha256 of every gallery image
  eval/test/assets/integrity.json             sha256 of the base checkpoint and
                                             the CIFAR test files

Usage (login node, internet needed only if the raw CSVs are missing):
  python3 eval/test/build_assets.py
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import random
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "eval/test/downloads/negbench"
RAW_URL = "https://raw.githubusercontent.com/hhc1997/NEAT/main/raw_data/images/"
NEGATED = "COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true_logic_inversion.csv"
NORMAL = "COCO_val_retrieval.csv"
MCQ = "COCO_val_mcq_llama3.1_rephrased.csv"
COCO_DIR = ROOT / "data/downloads/coco-val2017"
BASE_WEIGHTS = ROOT / "data/downloads/clip-vit-base-patch32/pytorch_model.bin"
CIFAR10_TEST = ROOT / "eval/test/downloads/cifar-10-batches-py/test_batch"
CIFAR10_META = ROOT / "eval/test/downloads/cifar-10-batches-py/batches.meta"
CIFAR100_TEST = ROOT / "eval/test/downloads/cifar-100-python/test"
CIFAR100_META = ROOT / "eval/test/downloads/cifar-100-python/meta"

SPLIT_SALT = "negbench-coco-image-split-v3"
# One image in five is visible (train slice), four in five are hidden (test).
# The visible key is kept small on purpose: it is labeled data a method could
# misuse for supervised training, and its images are gallery items the hidden
# queries never match.
VISIBLE_MODULUS = 5
NEG_ORDER_SEED = 90731
NORMAL_ORDER_SEED = 90732
MCQ_OPTION_SEED = 90733
# Official sha256 of openai/clip-vit-base-patch32 pytorch_model.bin (HF LFS oid).
BASE_WEIGHTS_SHA256 = "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_raw() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name in (NEGATED, NORMAL, MCQ):
        target = RAW / name
        if not target.exists():
            print("downloading", name)
            urllib.request.urlretrieve(RAW_URL + name, target)


def parse_list(value: str) -> list[str]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise ValueError("expected a list-valued cell")
    return [str(x) for x in parsed]


def image_bucket(filename: str) -> int:
    digest = hashlib.sha256(f"{SPLIT_SALT}:{filename}".encode()).hexdigest()
    return 0 if int(digest, 16) % VISIBLE_MODULUS == 0 else 1  # 0 = visible (train), 1 = hidden (test)


def main() -> None:
    fetch_raw()
    neg_rows = list(csv.DictReader((RAW / NEGATED).open(newline="")))
    normal_rows = list(csv.DictReader((RAW / NORMAL).open(newline="")))
    mcq_rows = list(csv.DictReader((RAW / MCQ).open(newline="")))
    assert len(neg_rows) == len(normal_rows) == 5000

    images = sorted(Path(r["filepath"]).name for r in neg_rows)
    image_index = {name: i for i, name in enumerate(images)}
    assert len(image_index) == 5000

    # Negated captions (with components); canonical gallery order = one fixed shuffle.
    neg_items = []
    for row in neg_rows:
        img = image_index[Path(row["filepath"]).name]
        caps = parse_list(row["captions"])
        pos = parse_list(row["pos_captions"])
        neg = parse_list(row["neg_captions"])
        inv = parse_list(row["inverted_captions"])
        assert len(caps) == len(pos) == len(neg) == len(inv)
        for c, p, n, v in zip(caps, pos, neg, inv):
            neg_items.append({"image": img, "caption": c, "pos_caption": p, "neg_caption": n, "inverted_caption": v})
    random.Random(NEG_ORDER_SEED).shuffle(neg_items)

    normal_items = []
    for row in normal_rows:
        img = image_index[Path(row["filepath"]).name]
        for c in parse_list(row["captions"]):
            normal_items.append({"image": img, "caption": c})
    random.Random(NORMAL_ORDER_SEED).shuffle(normal_items)

    # MCQ rows: the released CSV always lists the correct option first; shuffle the
    # options with a fixed seed so position carries no information.
    rng = random.Random(MCQ_OPTION_SEED)
    mcq_items = []
    for row in mcq_rows:
        img = image_index[Path(row["image_path"]).name]
        assert row["correct_answer"] == "0"
        options = [row[f"caption_{k}"] for k in range(4)]
        perm = list(range(4))
        rng.shuffle(perm)
        mcq_items.append({
            "image": img,
            "options": [options[k] for k in perm],
            "answer": perm.index(0),
            "type": row["correct_answer_template"],
        })

    # Method-visible unlabeled adaptation data.
    pub = ROOT / "data/negbench_tta"
    pub.mkdir(parents=True, exist_ok=True)
    with (pub / "coco_tta_captions.jsonl").open("w") as handle:
        for item in neg_items:
            public = {k: item[k] for k in ("caption", "pos_caption", "neg_caption", "inverted_caption")}
            handle.write(json.dumps(public, ensure_ascii=False) + "\n")
    (pub / "coco_tta_images.txt").write_text("\n".join(images) + "\n")

    galleries = {
        "images": images,
        "neg_captions": [x["caption"] for x in neg_items],
        "normal_captions": [x["caption"] for x in normal_items],
    }
    for slice_name, bucket, out in (
        ("train", 0, ROOT / "eval/train/assets/coco_train.json"),
        ("test", 1, ROOT / "eval/test/assets/coco_test.json"),
    ):
        keep = [image_bucket(name) == bucket for name in images]
        neg_q = [(i, x["image"]) for i, x in enumerate(neg_items) if keep[x["image"]]]
        normal_q = [(i, x["image"]) for i, x in enumerate(normal_items) if keep[x["image"]]]
        asset = {
            "slice": slice_name,
            **galleries,
            "query_images": [i for i in range(len(images)) if keep[i]],
            "neg_query_captions": [i for i, _ in neg_q],
            "neg_query_caption_image": [j for _, j in neg_q],
            "normal_query_captions": [i for i, _ in normal_q],
            "normal_query_caption_image": [j for _, j in normal_q],
            "mcq": [m for m in mcq_items if keep[m["image"]]],
        }
        if slice_name == "test":
            asset["image_sha256"] = [sha256_file(COCO_DIR / name) for name in images]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asset, ensure_ascii=False))
        print(slice_name, "images", len(asset["query_images"]), "neg queries", len(neg_q),
              "normal queries", len(normal_q), "mcq", len(asset["mcq"]))

    assert sha256_file(BASE_WEIGHTS) == BASE_WEIGHTS_SHA256, "base checkpoint is not the official one"
    integrity = {
        "base_weights_sha256": BASE_WEIGHTS_SHA256,
        "cifar10_test_batch_sha256": sha256_file(CIFAR10_TEST),
        "cifar10_meta_sha256": sha256_file(CIFAR10_META),
        "cifar100_test_sha256": sha256_file(CIFAR100_TEST),
        "cifar100_meta_sha256": sha256_file(CIFAR100_META),
    }
    (ROOT / "eval/test/assets/integrity.json").write_text(json.dumps(integrity, indent=2) + "\n")
    print(json.dumps(integrity, indent=2))


if __name__ == "__main__":
    main()
