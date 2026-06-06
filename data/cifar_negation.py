"""CIFAR template-negation benchmark data utilities.

The paper uses template-based negation transfer on CIFAR datasets: for an image
with class C, construct a true negation-conditioned caption of the form
"a photo of a C but not of a C'" and a reversed caption that swaps C and C'.
"""

from __future__ import annotations

import argparse
import pickle
import pickletools
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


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


def _load_label_list_from_pickle(path: Path, label_key: str) -> list[int]:
    """Extract CIFAR labels without reconstructing the adjacent NumPy image array."""
    labels: list[int] | None = None
    waiting_for_list = False
    collecting = False
    with path.open("rb") as handle:
        for opcode, arg, _ in pickletools.genops(handle):
            if collecting and opcode.name in {"SHORT_BINSTRING", "BINSTRING", "BINUNICODE", "SHORT_BINUNICODE"}:
                return labels or []
            if opcode.name in {"SHORT_BINSTRING", "BINSTRING", "BINUNICODE", "SHORT_BINUNICODE"} and arg == label_key:
                waiting_for_list = True
                continue
            if waiting_for_list and opcode.name == "EMPTY_LIST":
                labels = []
                waiting_for_list = False
                collecting = True
                continue
            if collecting and opcode.name in {"BININT1", "BININT2", "BININT", "INT", "LONG"}:
                labels.append(int(arg))
                continue
    if labels is not None:
        return labels
    raise ValueError(f"Could not extract {label_key!r} from {path}")


def load_class_names(dataset: str, root: Path) -> list[str]:
    """Load class names for a CIFAR template benchmark."""
    if dataset == "cifar10":
        return CLASS_NAMES
    if dataset == "cifar100":
        meta = _unpickle(Path(root) / "meta")
        return [name.replace("_", " ") for name in meta["fine_label_names"]]
    raise ValueError(f"Unsupported dataset: {dataset}")


def _batch_files_and_label_key(root: Path, dataset: str, split: str) -> tuple[list[Path], str]:
    if dataset == "cifar10":
        if split == "test":
            return [root / "test_batch"], "labels"
        if split == "train":
            return [root / f"data_batch_{i}" for i in range(1, 6)], "labels"
        raise ValueError(f"Unsupported split: {split}")
    if dataset == "cifar100":
        if split in {"test", "train"}:
            return [root / split], "fine_labels"
        raise ValueError(f"Unsupported split: {split}")
    raise ValueError(f"Unsupported dataset: {dataset}")


def load_cifar_labels(
    root: Path,
    dataset: str = "cifar10",
    split: str = "test",
    limit: int | None = None,
) -> tuple[list[int], list[str]]:
    """Load CIFAR labels and class names without image-processing dependencies."""
    root = Path(root)
    class_names = load_class_names(dataset, root)
    batch_files, label_key = _batch_files_and_label_key(root, dataset, split)
    labels: list[int] = []
    for batch_file in batch_files:
        labels.extend(_load_label_list_from_pickle(batch_file, label_key))
    if limit is not None:
        labels = labels[:limit]
    return labels, class_names


def load_cifar_split(
    root: Path,
    dataset: str = "cifar10",
    split: str = "test",
    limit: int | None = None,
) -> tuple[list[Any], Any, list[str]]:
    """Load CIFAR-10 or CIFAR-100 images, labels, and class names."""
    import numpy as np
    from PIL import Image

    root = Path(root)
    class_names = load_class_names(dataset, root)
    batch_files, label_key = _batch_files_and_label_key(root, dataset, split)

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


def load_cifar10_split(root: Path, split: str = "test", limit: int | None = None) -> tuple[list[Any], Any]:
    """Backward-compatible CIFAR-10 loader."""
    images, labels, _ = load_cifar_split(root, "cifar10", split, limit)
    return images, labels


def make_examples(labels: Sequence[int], seed: int = 0, class_names: list[str] | None = None) -> list[NegationExample]:
    if class_names is None:
        class_names = CLASS_NAMES
    rng = random.Random(seed)
    examples: list[NegationExample] = []
    for index, raw_label in enumerate(labels):
        label = int(raw_label)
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
