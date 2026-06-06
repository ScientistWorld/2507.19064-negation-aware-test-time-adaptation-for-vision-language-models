"""Held-out test-slice scoring for negation benchmark artifacts.

This evaluator mirrors eval/train/evaluate.py but uses the complementary
held-out query split and writes scores_test.json by default. It never imports
from eval/train/ or method/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


SLICE = "test"
SCORES_TRAIN = Path("scoring/scores_train.json")
SCORES_TEST = Path("scoring/scores_test.json")


def _stable_bucket(parts: list[Any], buckets: int = 2) -> int:
    text = "::".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % buckets


def _want_bucket(slice_name: str) -> int:
    if slice_name == "train":
        return 0
    if slice_name == "test":
        return 1
    raise ValueError(f"unknown slice: {slice_name}")


def _iter_default_artifacts() -> list[Path]:
    output_dir = Path("outputs")
    if not output_dir.exists():
        return []
    return sorted(output_dir.glob("*.json"))


def _artifact_method(artifact: dict[str, Any]) -> str:
    return str(artifact["method"])


def _train_methods() -> dict[str, set[str]]:
    if not SCORES_TRAIN.exists():
        return {}
    scores = json.loads(SCORES_TRAIN.read_text())
    wanted: dict[str, set[str]] = {}
    for experiment, block in scores.get("experiments", {}).items():
        wanted[str(experiment)] = set(block.get("results", {}).keys())
    return wanted


def _filter_to_train_methods(artifact_paths: list[Path]) -> list[Path]:
    wanted = _train_methods()
    if not wanted:
        return artifact_paths

    selected: list[Path] = []
    covered: dict[str, set[str]] = {experiment: set() for experiment in wanted}
    for artifact_path in artifact_paths:
        artifact = json.loads(artifact_path.read_text())
        experiment = str(artifact.get("experiment"))
        method = _artifact_method(artifact)
        if method in wanted.get(experiment, set()):
            selected.append(artifact_path)
            covered.setdefault(experiment, set()).add(method)

    missing = {
        experiment: sorted(methods - covered.get(experiment, set()))
        for experiment, methods in wanted.items()
        if methods - covered.get(experiment, set())
    }
    if missing:
        raise SystemExit(f"Missing test artifacts for methods present in scores_train.json: {missing}")
    return selected


def _filter_records(artifact: dict[str, Any], slice_name: str) -> list[dict[str, Any]]:
    bucket = _want_bucket(slice_name)
    experiment = artifact.get("experiment", "")
    records = artifact["records"]
    selected = [
        row
        for row in records
        if _stable_bucket([experiment, row.get("index"), row.get("label"), row.get("distractor"), "cifar-v1"]) == bucket
    ]
    if not selected:
        raise ValueError(f"{artifact.get('method')} {experiment} has no {slice_name} records")
    return selected


def _score_cifar_artifact(artifact: dict[str, Any], slice_name: str) -> dict[str, float]:
    records = _filter_records(artifact, slice_name)
    n = len(records)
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


def _class_count(artifact: dict[str, Any], records: list[dict[str, Any]]) -> int:
    dataset = artifact.get("dataset")
    if dataset == "cifar10":
        return 10
    if dataset == "cifar100":
        return 100
    labels = [int(row["label"]) for row in records]
    preds = [int(row["nc_pred"]) for row in records]
    return max(labels + preds) + 1


def _macro_accuracy(records: list[dict[str, Any]], class_count: int) -> float:
    recalls = []
    for label in range(class_count):
        rows = [row for row in records if int(row["label"]) == label]
        if rows:
            correct = sum(int(row["nc_pred"] == row["label"]) for row in rows)
            recalls.append(correct / len(rows))
    if not recalls:
        raise ValueError("no labels available for macro accuracy")
    return 100.0 * sum(recalls) / len(recalls)


def _prediction_entropy(records: list[dict[str, Any]], class_count: int) -> float:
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


def _query_indices(count: int, prefix: str, slice_name: str) -> list[int]:
    bucket = _want_bucket(slice_name)
    return [index for index in range(count) if _stable_bucket([prefix, index, "retrieval-query-v1"]) == bucket]


def _recall_from_topk(
    top_lists: list[list[int]],
    targets: list[int] | list[list[int]],
    query_indices: list[int],
    k: int,
) -> float:
    if not query_indices:
        raise ValueError("retrieval query split is empty")
    correct = 0
    for index in query_indices:
        top_k = set(top_lists[index][:k])
        target = targets[index]
        if isinstance(target, list):
            correct += int(bool(top_k.intersection(target)))
        else:
            correct += int(target in top_k)
    return 100.0 * correct / len(query_indices)


def _score_retrieval_block(block: dict[str, Any], prefix: str, split_prefix: str, slice_name: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    t2i_queries = _query_indices(len(block["t2i_top"]), f"{split_prefix}:t2i", slice_name)
    i2t_queries = _query_indices(len(block["i2t_top"]), f"{split_prefix}:i2t", slice_name)
    for k in (1, 5, 10):
        metrics[f"{prefix}t2i_r@{k}"] = _recall_from_topk(block["t2i_top"], block["text_to_image"], t2i_queries, k)
        metrics[f"{prefix}i2t_r@{k}"] = _recall_from_topk(block["i2t_top"], block["image_to_text"], i2t_queries, k)
    metrics[f"{prefix}rsum"] = sum(metrics[f"{prefix}{direction}_r@{k}"] for direction in ("t2i", "i2t") for k in (1, 5, 10))
    t2i_mean = sum(metrics[f"{prefix}t2i_r@{k}"] for k in (1, 5, 10)) / 3.0
    i2t_mean = sum(metrics[f"{prefix}i2t_r@{k}"] for k in (1, 5, 10)) / 3.0
    metrics[f"{prefix}directional_recall_gap"] = abs(t2i_mean - i2t_mean)
    return metrics


def _score_coco_artifact(artifact: dict[str, Any], slice_name: str) -> dict[str, float]:
    experiment = artifact.get("experiment", "coco_retrieval_neg")
    metrics = _score_retrieval_block(artifact["retrieval"], "", f"{experiment}:neg", slice_name)
    if "normal_retrieval" in artifact:
        metrics.update(_score_retrieval_block(artifact["normal_retrieval"], "normal_", f"{experiment}:normal", slice_name))
    trainable = float(artifact.get("trainable_params", 0))
    total = float(artifact.get("total_params", 1))
    metrics["trainable_param_percent"] = 100.0 * trainable / total
    return metrics


def score_artifact(path: Path, slice_name: str) -> tuple[str, str, dict[str, float]]:
    artifact = json.loads(path.read_text())
    experiment = str(artifact["experiment"])
    if "records" in artifact:
        metrics = _score_cifar_artifact(artifact, slice_name)
    elif "retrieval" in artifact:
        metrics = _score_coco_artifact(artifact, slice_name)
    else:
        raise ValueError(f"{path} is not a recognized artifact format")
    return experiment, _artifact_method(artifact), metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", nargs="*", type=Path)
    parser.add_argument("--output", type=Path, default=SCORES_TEST)
    args = parser.parse_args()

    artifacts = args.artifacts or _iter_default_artifacts()
    if not artifacts:
        raise SystemExit("No artifacts supplied and no JSON artifacts found under outputs/")
    artifacts = _filter_to_train_methods(artifacts)

    experiments: dict[str, dict[str, Any]] = {}
    for artifact_path in artifacts:
        experiment, method, metrics = score_artifact(artifact_path, SLICE)
        experiments.setdefault(experiment, {"results": {}})["results"][method] = metrics

    scores = {"_slice": SLICE, "experiments": experiments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
