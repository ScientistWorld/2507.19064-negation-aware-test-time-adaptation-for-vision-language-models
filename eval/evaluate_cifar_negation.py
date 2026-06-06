"""Evaluate CIFAR-10 negation artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


METHOD_NAME = {
    "clip_baseline": "clip_baseline",
    "clip_neat": "clip_neat",
}


def score_artifact(path: Path) -> tuple[str, dict[str, float]]:
    artifact = json.loads(path.read_text())
    records = artifact["records"]
    n = len(records)
    if n == 0:
        raise ValueError(f"{path} has no records")

    nc_correct = sum(int(row["nc_pred"] == row["label"]) for row in records)
    rnc_target_errors = sum(int(row["rnc_pred"] == row["label"]) for row in records)
    trainable = float(artifact.get("trainable_params", 0))
    total = float(artifact.get("total_params", 1))
    metrics = {
        "nc_top1_accuracy": 100.0 * nc_correct / n,
        "rnc_target_error_rate": 100.0 * rnc_target_errors / n,
        "trainable_param_percent": 100.0 * trainable / total,
    }
    return METHOD_NAME.get(artifact["method"], artifact["method"]), metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", nargs="*", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    artifacts = args.artifacts
    if not artifacts:
        artifacts = sorted(Path("outputs").glob("*cifar10.json"))
    if not artifacts:
        raise SystemExit("No artifacts supplied and none found under outputs/*cifar10.json")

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
