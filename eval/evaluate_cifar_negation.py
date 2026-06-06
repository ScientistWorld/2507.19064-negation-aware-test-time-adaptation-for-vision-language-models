"""Evaluate negation artifacts without importing method code."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
from pathlib import Path


METHOD_NAME = {
    "clip_baseline": "clip_baseline",
    "clip_neat": "clip_neat",
}
NEGATED_CSV = Path("data/negbench/COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true_logic_inversion.csv")
NORMAL_CSV = Path("data/negbench/COCO_val_retrieval.csv")


def _score_cifar_artifact(artifact: dict) -> dict[str, float]:
    records = artifact["records"]
    n = len(records)
    if n == 0:
        raise ValueError("artifact has no records")

    labels = _cifar_labels_by_index(artifact)
    nc_correct = sum(int(row["nc_pred"] == labels[int(row["index"])]) for row in records)
    rnc_target_errors = sum(int(row["rnc_pred"] == labels[int(row["index"])]) for row in records)
    class_count = _class_count(artifact, records, labels)
    trainable = float(artifact.get("trainable_params", 0))
    total = float(artifact.get("total_params", 1))
    return {
        "nc_top1_accuracy": 100.0 * nc_correct / n,
        "nc_macro_accuracy": _macro_accuracy(records, class_count, labels),
        "nc_prediction_entropy": _prediction_entropy(records, class_count),
        "rnc_target_error_rate": 100.0 * rnc_target_errors / n,
        "trainable_param_percent": 100.0 * trainable / total,
    }


def _cifar_labels_by_index(artifact: dict) -> dict[int, int]:
    from data.cifar_negation import DATASET_ROOTS, load_cifar_split, make_examples

    dataset = artifact.get("dataset", "cifar10")
    split = artifact.get("split", "test")
    max_index = max(int(row["index"]) for row in artifact["records"])
    root = DATASET_ROOTS[dataset]
    _, labels, class_names = load_cifar_split(root, dataset=dataset, split=split, limit=max_index + 1)
    examples = make_examples(labels, seed=int(artifact.get("seed", 0)), class_names=class_names)
    return {example.index: int(example.label) for example in examples}


def _class_count(artifact: dict, records: list[dict], labels_by_index: dict[int, int]) -> int:
    dataset = artifact.get("dataset")
    if dataset == "cifar10":
        return 10
    if dataset == "cifar100":
        return 100
    labels = [labels_by_index[int(row["index"])] for row in records]
    preds = [int(row["nc_pred"]) for row in records]
    return max(labels + preds) + 1


def _macro_accuracy(records: list[dict], class_count: int, labels_by_index: dict[int, int] | None = None) -> float:
    recalls = []
    for label in range(class_count):
        rows = [
            row
            for row in records
            if (labels_by_index[int(row["index"])] if labels_by_index is not None else int(row["label"])) == label
        ]
        if rows:
            correct = sum(
                int(row["nc_pred"] == (labels_by_index[int(row["index"])] if labels_by_index is not None else row["label"]))
                for row in rows
            )
            recalls.append(correct / len(rows))
    if not recalls:
        raise ValueError("no labels available for macro accuracy")
    return 100.0 * sum(recalls) / len(recalls)


def _prediction_entropy(records: list[dict], class_count: int) -> float:
    counts: dict[int, int] = {}
    for row in records:
        prediction = int(row["nc_pred"])
        counts[prediction] = counts.get(prediction, 0) + 1
    entropy = 0.0
    total = len(records)
    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log(probability)
    return 100.0 * entropy / math.log(class_count)


def _recall_from_topk(top_lists: list[list[int]], targets: list[int] | list[list[int]], k: int) -> float:
    correct = 0
    for top, target in zip(top_lists, targets):
        top_k = set(top[:k])
        if isinstance(target, list):
            correct += int(bool(top_k.intersection(target)))
        else:
            correct += int(target in top_k)
    return 100.0 * correct / len(top_lists)


def _score_retrieval_block(block: dict, prefix: str = "") -> dict[str, float]:
    text_to_image = block["text_to_image"]
    image_to_text = block["image_to_text"]
    metrics = {}
    for k in (1, 5, 10):
        metrics[f"{prefix}t2i_r@{k}"] = _recall_from_topk(block["t2i_top"], text_to_image, k)
        metrics[f"{prefix}i2t_r@{k}"] = _recall_from_topk(block["i2t_top"], image_to_text, k)
    metrics[f"{prefix}rsum"] = sum(metrics[f"{prefix}{direction}_r@{k}"] for direction in ("t2i", "i2t") for k in (1, 5, 10))
    t2i_mean = sum(metrics[f"{prefix}t2i_r@{k}"] for k in (1, 5, 10)) / 3.0
    i2t_mean = sum(metrics[f"{prefix}i2t_r@{k}"] for k in (1, 5, 10)) / 3.0
    metrics[f"{prefix}directional_recall_gap"] = abs(t2i_mean - i2t_mean)
    return metrics


def _score_coco_artifact(artifact: dict) -> dict[str, float]:
    trainable = float(artifact.get("trainable_params", 0))
    total = float(artifact.get("total_params", 1))
    neg_targets = _coco_targets(NEGATED_CSV, artifact, require_components=True)
    retrieval = dict(artifact["retrieval"])
    retrieval.update(neg_targets)
    metrics = _score_retrieval_block(retrieval)
    if "normal_retrieval" in artifact:
        normal_targets = _coco_targets(NORMAL_CSV, artifact, require_components=False)
        normal_retrieval = dict(artifact["normal_retrieval"])
        normal_retrieval.update(normal_targets)
        metrics.update(_score_retrieval_block(normal_retrieval, prefix="normal_"))
    metrics["trainable_param_percent"] = 100.0 * trainable / total
    return metrics


def _coco_targets(csv_path: Path, artifact: dict, require_components: bool) -> dict:
    text_to_image: list[int] = []
    with Path(csv_path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        for image_index, row in enumerate(reader):
            if image_index >= int(artifact["num_images"]):
                break
            captions = ast.literal_eval(row["captions"])
            if not isinstance(captions, list):
                raise ValueError(f"Expected list-valued captions in {csv_path}")
            text_to_image.extend([image_index] * len(captions))
    image_count = int(artifact["num_images"])
    image_to_text = [[] for _ in range(image_count)]
    for text_index, image_index in enumerate(text_to_image):
        image_to_text[image_index].append(text_index)
    return {"text_to_image": text_to_image, "image_to_text": image_to_text}


def score_artifact(path: Path) -> tuple[str, dict[str, float]]:
    artifact = json.loads(path.read_text())
    if "records" in artifact:
        metrics = _score_cifar_artifact(artifact)
    elif "retrieval" in artifact:
        metrics = _score_coco_artifact(artifact)
    else:
        raise ValueError(f"{path} is not a recognized artifact format")
    return METHOD_NAME.get(artifact["method"], artifact["method"]), metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", nargs="*", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    artifacts = args.artifacts
    if not artifacts:
        canonical = [
            Path("outputs/clip_baseline_cifar10.json"),
            Path("outputs/neat_cifar10.json"),
            Path("outputs/clip_baseline_cifar100.json"),
            Path("outputs/neat_cifar100.json"),
            Path("outputs/clip_baseline_coco_retrieval.json"),
            Path("outputs/neat_coco_retrieval.json"),
        ]
        artifacts = [path for path in canonical if path.exists()]
    if not artifacts:
        raise SystemExit("No artifacts supplied and no canonical artifacts found under outputs/")

    experiments = {}
    for artifact in artifacts:
        experiment = json.loads(artifact.read_text())["experiment"]
        method, metrics = score_artifact(artifact)
        experiments.setdefault(experiment, {"results": {}})["results"][method] = metrics

    scores = {"experiments": experiments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
