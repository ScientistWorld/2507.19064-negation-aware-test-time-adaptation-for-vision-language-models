"""CIFAR template-negation benchmark data utilities.

The paper uses template-based negation transfer on CIFAR datasets: for an image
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

DATASET_ROOTS = {
    "cifar10": Path("data/downloads/cifar-10-batches-py"),
    "cifar100": Path("data/downloads/cifar-100-python"),
}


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


def load_class_names(dataset: str, root: Path) -> list[str]:
    """Load class names for a CIFAR template benchmark."""
    if dataset == "cifar10":
        return CLASS_NAMES
    if dataset == "cifar100":
        meta = _unpickle(Path(root) / "meta")
        return [name.replace("_", " ") for name in meta["fine_label_names"]]
    raise ValueError(f"Unsupported dataset: {dataset}")


def load_cifar_split(
    root: Path,
    dataset: str = "cifar10",
    split: str = "test",
    limit: int | None = None,
) -> tuple[list[Image.Image], np.ndarray, list[str]]:
    """Load CIFAR-10 or CIFAR-100 images, labels, and class names."""
    root = Path(root)
    class_names = load_class_names(dataset, root)
    if dataset == "cifar10":
        if split == "test":
            batch_files = [root / "test_batch"]
        elif split == "train":
            batch_files = [root / f"data_batch_{i}" for i in range(1, 6)]
        else:
            raise ValueError(f"Unsupported split: {split}")
        label_key = "labels"
    elif dataset == "cifar100":
        if split in {"test", "train"}:
            batch_files = [root / split]
        else:
            raise ValueError(f"Unsupported split: {split}")
        label_key = "fine_labels"
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    arrays: list[np.ndarray] = []
    labels: list[int] = []
    for batch_file in batch_files:
        batch = _unpickle(batch_file)
        arrays.append(batch["data"])
        labels.extend(batch[label_key])

    data = np.concatenate(arrays, axis=0)
    labels_array = np.asarray(labels, dtype=np.int64)
    if limit is not None:
        data = data[:limit]
        labels_array = labels_array[:limit]

    images = []
    for row in data:
        image = row.reshape(3, 32, 32).transpose(1, 2, 0)
        images.append(Image.fromarray(image))
    return images, labels_array, class_names


def load_cifar10_split(root: Path, split: str = "test", limit: int | None = None) -> tuple[list[Image.Image], np.ndarray]:
    """Backward-compatible CIFAR-10 loader."""
    images, labels, _ = load_cifar_split(root, "cifar10", split, limit)
    return images, labels


def make_examples(labels: np.ndarray, seed: int = 0, class_names: list[str] | None = None) -> list[NegationExample]:
    if class_names is None:
        class_names = CLASS_NAMES
    rng = np.random.default_rng(seed)
    examples: list[NegationExample] = []
    for index, label in enumerate(labels.tolist()):
        choices = [i for i in range(len(class_names)) if i != label]
        distractor = int(rng.choice(choices))
        label_name = class_names[label]
        distractor_name = class_names[distractor]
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


def candidate_prompts(
    label: int,
    distractor: int,
    reversed_task: bool = False,
    class_names: list[str] | None = None,
) -> list[str]:
    """Build class-candidate prompts for a fixed sample.

    The distractor is fixed per sample. If the candidate class equals the
    distractor, use the true label as the negated class to avoid self-negation.
    """
    if class_names is None:
        class_names = CLASS_NAMES
    prompts: list[str] = []
    for candidate, name in enumerate(class_names):
        negated = label if candidate == distractor else distractor
        if reversed_task:
            prompts.append(f"a photo of a {class_names[negated]} but not of a {name}")
        else:
            prompts.append(f"a photo of a {name} but not of a {class_names[negated]}")
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--limit", type=int, default=16)
    args = parser.parse_args()
    root = args.root or DATASET_ROOTS[args.dataset]
    images, labels, class_names = load_cifar_split(root, args.dataset, args.split, args.limit)
    examples = make_examples(labels, class_names=class_names)
    print(f"loaded {len(images)} images")
    print(examples[0])


if __name__ == "__main__":
    main()
