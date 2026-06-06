"""CIFAR-10 negation benchmark data utilities.

The paper uses template-based negation transfer on CIFAR-10: for an image
with class C, construct a true negation-conditioned caption of the form
"a photo of a C but not of a C'" and a reversed caption that swaps C and C'.
"""

from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


@dataclass(frozen=True)
class NegationExample:
    index: int
    label: int
    distractor: int
    normal: str
    negation: str
    positive_component: str
    negative_component: str
    reversed_negation: str


def _unpickle(path: Path) -> dict:
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def load_cifar10_split(root: Path, split: str = "test", limit: int | None = None) -> tuple[list[Image.Image], np.ndarray]:
    """Load CIFAR-10 images and labels from the Python batch files."""
    root = Path(root)
    if split == "test":
        batch_files = [root / "test_batch"]
    elif split == "train":
        batch_files = [root / f"data_batch_{i}" for i in range(1, 6)]
    else:
        raise ValueError(f"Unsupported split: {split}")

    arrays: list[np.ndarray] = []
    labels: list[int] = []
    for batch_file in batch_files:
        batch = _unpickle(batch_file)
        arrays.append(batch["data"])
        labels.extend(batch["labels"])

    data = np.concatenate(arrays, axis=0)
    labels_array = np.asarray(labels, dtype=np.int64)
    if limit is not None:
        data = data[:limit]
        labels_array = labels_array[:limit]

    images = []
    for row in data:
        image = row.reshape(3, 32, 32).transpose(1, 2, 0)
        images.append(Image.fromarray(image))
    return images, labels_array


def make_examples(labels: np.ndarray, seed: int = 0) -> list[NegationExample]:
    rng = np.random.default_rng(seed)
    examples: list[NegationExample] = []
    for index, label in enumerate(labels.tolist()):
        choices = [i for i in range(len(CLASS_NAMES)) if i != label]
        distractor = int(rng.choice(choices))
        label_name = CLASS_NAMES[label]
        distractor_name = CLASS_NAMES[distractor]
        examples.append(
            NegationExample(
                index=index,
                label=label,
                distractor=distractor,
                normal=f"a photo of a {label_name}",
                negation=f"a photo of a {label_name} but not of a {distractor_name}",
                positive_component=f"a photo of a {label_name}",
                negative_component=f"a photo of a {distractor_name}",
                reversed_negation=f"a photo of a {distractor_name} but not of a {label_name}",
            )
        )
    return examples


def candidate_prompts(label: int, distractor: int, reversed_task: bool = False) -> list[str]:
    """Build class-candidate prompts for a fixed sample.

    The distractor is fixed per sample. If the candidate class equals the
    distractor, use the true label as the negated class to avoid self-negation.
    """
    prompts: list[str] = []
    for candidate, name in enumerate(CLASS_NAMES):
        negated = label if candidate == distractor else distractor
        if reversed_task:
            prompts.append(f"a photo of a {CLASS_NAMES[negated]} but not of a {name}")
        else:
            prompts.append(f"a photo of a {name} but not of a {CLASS_NAMES[negated]}")
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/downloads/cifar-10-batches-py"))
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--limit", type=int, default=16)
    args = parser.parse_args()
    images, labels = load_cifar10_split(args.root, args.split, args.limit)
    examples = make_examples(labels)
    print(f"loaded {len(images)} images")
    print(examples[0])


if __name__ == "__main__":
    main()
