"""Held-out test-slice scoring for negation benchmark artifacts.

This evaluator mirrors eval/train/evaluate.py but uses the complementary
held-out query split and writes scores_test.json by default. It never imports
from eval/train/ or method/.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any


SLICE = "test"
SCORES_TRAIN = Path("scoring/scores_train.json")
SCORES_TEST = Path("scoring/scores_test.json")
NEGATED_CSV = Path("data/negbench/COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true_logic_inversion.csv")
NORMAL_CSV = Path("data/negbench/COCO_val_retrieval.csv")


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


def _cifar_truth_by_index(artifact: dict[str, Any]) -> dict[int, tuple[int, int]]:
    from data.cifar_negation import DATASET_ROOTS, load_cifar_split, make_examples

    dataset = artifact.get("dataset", "cifar10")
    split = artifact.get("split", "test")
    max_index = max(int(row["index"]) for row in artifact["records"])
    _, labels, class_names = load_cifar_split(DATASET_ROOTS[dataset], dataset=dataset, split=split, limit=max_index + 1)
    examples = make_examples(labels, seed=int(artifact.get("seed", 0)), class_names=class_names)
    return {example.index: (int(example.label), int(example.distractor)) for example in examples}


def _filter_records(
    artifact: dict[str, Any],
    slice_name: str,
    truth_by_index: dict[int, tuple[int, int]],
) -> list[dict[str, Any]]:
    bucket = _want_bucket(slice_name)
    experiment = artifact.get("experiment", "")
    records = artifact["records"]
    selected = [
        row
        for row in records
        if _stable_bucket(
            [
                experiment,
                row.get("index"),
                truth_by_index[int(row["index"])][0],
                truth_by_index[int(row["index"])][1],
                "cifar-v1",
            ]
        )
        == bucket
    ]
    if not selected:
        raise ValueError(f"{artifact.get('method')} {experiment} has no {slice_name} records")
    return selected


def _score_cifar_artifact(artifact: dict[str, Any], slice_name: str) -> dict[str, float]:
    truth_by_index = _cifar_truth_by_index(artifact)
    records = _filter_records(artifact, slice_name, truth_by_index)
    n = len(records)
    nc_correct = sum(int(row["nc_pred"] == truth_by_index[int(row["index"])][0]) for row in records)
    rnc_target_errors = sum(int(row["rnc_pred"] == truth_by_index[int(row["index"])][0]) for row in records)
    class_count = _class_count(artifact, records, truth_by_index)
    trainable = float(artifact.get("trainable_params", 0))
    total = float(artifact.get("total_params", 1))
    return {
        "nc_top1_accuracy": 100.0 * nc_correct / n,
        "nc_macro_accuracy": _macro_accuracy(records, class_count, truth_by_index),
        "nc_prediction_entropy": _prediction_entropy(records, class_count),
        "rnc_target_error_rate": 100.0 * rnc_target_errors / n,
        "trainable_param_percent": 100.0 * trainable / total,
    }


def _class_count(
    artifact: dict[str, Any],
    records: list[dict[str, Any]],
    truth_by_index: dict[int, tuple[int, int]],
) -> int:
    dataset = artifact.get("dataset")
    if dataset == "cifar10":
        return 10
    if dataset == "cifar100":
        return 100
    labels = [truth_by_index[int(row["index"])][0] for row in records]
    preds = [int(row["nc_pred"]) for row in records]
    return max(labels + preds) + 1


def _macro_accuracy(records: list[dict[str, Any]], class_count: int, truth_by_index: dict[int, tuple[int, int]]) -> float:
    recalls = []
    for label in range(class_count):
        rows = [row for row in records if truth_by_index[int(row["index"])][0] == label]
        if rows:
            correct = sum(int(row["nc_pred"] == truth_by_index[int(row["index"])][0]) for row in rows)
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
    text_to_image = block["text_to_image"]
    image_to_text = block["image_to_text"]
    metrics: dict[str, float] = {}
    t2i_queries = _query_indices(len(block["t2i_top"]), f"{split_prefix}:t2i", slice_name)
    i2t_queries = _query_indices(len(block["i2t_top"]), f"{split_prefix}:i2t", slice_name)
    for k in (1, 5, 10):
        metrics[f"{prefix}t2i_r@{k}"] = _recall_from_topk(block["t2i_top"], text_to_image, t2i_queries, k)
        metrics[f"{prefix}i2t_r@{k}"] = _recall_from_topk(block["i2t_top"], image_to_text, i2t_queries, k)
    metrics[f"{prefix}rsum"] = sum(metrics[f"{prefix}{direction}_r@{k}"] for direction in ("t2i", "i2t") for k in (1, 5, 10))
    t2i_mean = sum(metrics[f"{prefix}t2i_r@{k}"] for k in (1, 5, 10)) / 3.0
    i2t_mean = sum(metrics[f"{prefix}i2t_r@{k}"] for k in (1, 5, 10)) / 3.0
    metrics[f"{prefix}directional_recall_gap"] = abs(t2i_mean - i2t_mean)
    return metrics


def _score_coco_artifact(artifact: dict[str, Any], slice_name: str) -> dict[str, float]:
    experiment = artifact.get("experiment", "coco_retrieval_neg")
    retrieval = dict(artifact["retrieval"])
    retrieval.update(_coco_targets(NEGATED_CSV, artifact, require_components=True))
    metrics = _score_retrieval_block(retrieval, "", f"{experiment}:neg", slice_name)
    if "normal_retrieval" in artifact:
        normal_retrieval = dict(artifact["normal_retrieval"])
        normal_retrieval.update(_coco_targets(NORMAL_CSV, artifact, require_components=False))
        metrics.update(_score_retrieval_block(normal_retrieval, "normal_", f"{experiment}:normal", slice_name))
    trainable = float(artifact.get("trainable_params", 0))
    total = float(artifact.get("total_params", 1))
    metrics["trainable_param_percent"] = 100.0 * trainable / total
    return metrics


def _coco_targets(csv_path: Path, artifact: dict[str, Any], require_components: bool) -> dict[str, Any]:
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
