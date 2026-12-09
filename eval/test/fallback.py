"""Last-resort writer for scoring/scores_test.json (stdlib only).

scripts/evaluate_test.sh calls this only if eval/test/evaluate.py exited
without writing its scores (for example a broken Python environment). Every
method found on disk, the frozen baseline, and a placeholder when nothing was
found get the worst value of every scored metric, so a crash never leaves a
missing (and therefore free) entry.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
WORST = {
    "coco_retrieval_neg": {
        "rsum": 0.0, "i2t_r@1": 0.0, "i2t_r@5": 0.0, "i2t_r@10": 0.0,
        "t2i_r@1": 0.0, "t2i_r@5": 0.0, "t2i_r@10": 0.0,
        "normal_rsum": 0.0, "trainable_param_percent": 100.0,
    },
    "coco_mcq_neg": {
        "mcq_accuracy": 0.0, "mcq_affirmed_accuracy": 0.0,
        "mcq_negated_accuracy": 0.0, "mcq_hybrid_accuracy": 0.0,
    },
    "cifar10_template_negation": {"nc_top1_accuracy": 0.0, "rnc_target_error_rate": 100.0},
    "cifar100_template_negation": {"nc_top1_accuracy": 0.0, "rnc_target_error_rate": 100.0},
}


def main() -> None:
    outputs = ROOT / "outputs"
    names = ["clip_baseline"]
    if outputs.is_dir():
        for entry in sorted(outputs.iterdir()):
            if entry.is_dir() and NAME_RE.match(entry.name) and entry.name != "clip_baseline":
                if (entry / "adapted_weights.safetensors").exists() or (entry / "method.json").exists():
                    names.append(entry.name)
    if len(names) == 1:
        names.append("no_submission")
    experiments = {exp: {"results": {n: dict(m) for n in names}} for exp, m in WORST.items()}
    payload = {
        "_slice": "test",
        "_failures": {n: "evaluator crashed before writing scores" for n in names},
        "experiments": experiments,
    }
    path = ROOT / "scoring/scores_test.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
