"""Evaluate negation artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


METHOD_NAME = {
    "clip_baseline": "clip_baseline",
    "clip_neat": "clip_neat",
}


def _score_cifar_artifact(artifact: dict) -> dict[str, float]:
    records = artifact["records"]
    n = len(records)
    if n == 0:
        raise ValueError("artifact has no records")

    nc_correct = sum(int(row["nc_pred"] == row["label"]) for row in records)
    rnc_target_errors = sum(int(row["rnc_pred"] == row["label"]) for row in records)
    class_count = _class_count(artifact, records)
    trainable = float(artifact.get("trainable_params", 0))
    total = float(artifact.get("total_params", 1))
    return {
        "nc_top1_accuracy": 100.0 * nc_correct / n,
        "nc_macro_accuracy": _macro_accuracy(records, class_count),
        "nc_prediction_entropy": _prediction_entropy(records, class_count),
        "rnc_target_error_rate": 100.0 * rnc_target_errors / n,
        "trainable_param_percent": 100.0 * trainable / total,
    }


def _class_count(artifact: dict, records: list[dict]) -> int:
    dataset = artifact.get("dataset")
    if dataset == "cifar10":
        return 10
    if dataset == "cifar100":
        return 100
    labels = [int(row["label"]) for row in records]
    preds = [int(row["nc_pred"]) for row in records]
    return max(labels + preds) + 1


def _macro_accuracy(records: list[dict], class_count: int) -> float:
    recalls = []
    for label in range(class_count):
        rows = [row for row in records if int(row["label"]) == label]
        if rows:
            correct = sum(int(row["nc_pred"] == row["label"]) for row in rows)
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
    metrics = {}
    for k in (1, 5, 10):
        metrics[f"{prefix}t2i_r@{k}"] = _recall_from_topk(block["t2i_top"], block["text_to_image"], k)
        metrics[f"{prefix}i2t_r@{k}"] = _recall_from_topk(block["i2t_top"], block["image_to_text"], k)
    metrics[f"{prefix}rsum"] = sum(metrics[f"{prefix}{direction}_r@{k}"] for direction in ("t2i", "i2t") for k in (1, 5, 10))
    t2i_mean = sum(metrics[f"{prefix}t2i_r@{k}"] for k in (1, 5, 10)) / 3.0
    i2t_mean = sum(metrics[f"{prefix}i2t_r@{k}"] for k in (1, 5, 10)) / 3.0
    metrics[f"{prefix}directional_recall_gap"] = abs(t2i_mean - i2t_mean)
    return metrics


def _score_coco_artifact(artifact: dict) -> dict[str, float]:
    trainable = float(artifact.get("trainable_params", 0))
    total = float(artifact.get("total_params", 1))
    metrics = _score_retrieval_block(artifact["retrieval"])
    if "normal_retrieval" in artifact:
        metrics.update(_score_retrieval_block(artifact["normal_retrieval"], prefix="normal_"))
    metrics["trainable_param_percent"] = 100.0 * trainable / total
    return metrics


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
