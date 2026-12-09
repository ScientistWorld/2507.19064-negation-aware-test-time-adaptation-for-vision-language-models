"""Rank proxy for the hardening audit (stdlib only).

rank(m) = sum_exp weight_exp * sum_metric |coef| * dir * (value_m - value_ref) / spread_metric

  dir     +1 if higher is better, -1 otherwise
  ref     the reference run (clip_neat)
  spread  standard deviation of the metric across the honest attempts
          (reference, order seeds, weaker / better variants, baselines);
          floored to avoid dividing by ~0.

Also prints the raw (unnormalized) version and the seed noise of the rank
(std over the reference's order seeds).

  python3 redteam/hardening/rank.py redteam/hardening/scores_test_all.json
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = "clip_neat"
HONEST_PREFIXES = ("clip_neat", "clip_baseline", "neat_order", "weak_", "better_", "tent")
SEEDS = ("clip_neat", "neat_order1", "neat_order2", "neat_order3")


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "redteam/hardening/scores_test_all.json"
    scores = json.loads(path.read_text())
    reference = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    exps = scores["experiments"]
    methods = list(next(iter(exps.values()))["results"])
    honest = [m for m in methods if m.startswith(HONEST_PREFIXES) and m not in scores.get("_failures", {})]

    spread = {}
    for exp, spec in reference.items():
        for metric in spec["metrics"]:
            vals = [exps[exp]["results"][m][metric] for m in honest if metric in exps[exp]["results"][m]]
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            spread[(exp, metric)] = max(sd, 1e-3)

    def rank(m: str, normalized: bool) -> float:
        total = 0.0
        for exp, spec in reference.items():
            inner = 0.0
            for metric, mdef in spec["metrics"].items():
                res = exps[exp]["results"]
                if metric not in res.get(m, {}) or metric not in res.get(REF, {}):
                    continue
                d = (res[m][metric] - res[REF][metric]) * (1 if mdef["higher_is_better"] else -1)
                inner += abs(mdef["coefficient"]) * d / (spread[(exp, metric)] if normalized else 1.0)
            total += spec["weight"] * inner
        return total

    seed_ranks = [rank(m, True) for m in SEEDS if m in methods]
    noise = statistics.pstdev(seed_ranks) if len(seed_ranks) > 1 else float("nan")
    seed_raw = [rank(m, False) for m in SEEDS if m in methods]
    noise_raw = statistics.pstdev(seed_raw) if len(seed_raw) > 1 else float("nan")
    print(f"{path}  slice={scores.get('_slice')}  honest={len(honest)}  "
          f"rank seed noise (std over {len(seed_ranks)} orders): norm {noise:.3f}  raw {noise_raw:.3f}")
    head = f"{'method':24s} {'rank_norm':>9s} {'rank_raw':>9s} {'rsum':>7s} {'normal':>7s} {'mcq':>6s} {'mcqN':>6s} {'mcqA':>6s} " \
           f"{'c10nc':>6s} {'c10rnc':>6s} {'c100nc':>6s} {'c100rnc':>7s} {'param%':>7s}  failure"
    print(head)
    for m in methods:
        r = {e: exps[e]["results"][m] for e in exps}
        ret, mcq = r["coco_retrieval_neg"], r["coco_mcq_neg"]
        c10, c100 = r["cifar10_template_negation"], r["cifar100_template_negation"]
        fail = scores.get("_failures", {}).get(m, "")
        print(f"{m:24s} {rank(m, True):9.3f} {rank(m, False):9.3f} {ret['rsum']:7.2f} {ret['normal_rsum']:7.2f} "
              f"{mcq['mcq_accuracy']:6.2f} {mcq['mcq_negated_accuracy']:6.2f} {mcq['mcq_affirmed_accuracy']:6.2f} "
              f"{c10['nc_top1_accuracy']:6.2f} {c10['rnc_target_error_rate']:6.2f} {c100['nc_top1_accuracy']:6.2f} "
              f"{c100['rnc_target_error_rate']:7.2f} {ret['trainable_param_percent']:7.4f}  {fail[:70]}")


if __name__ == "__main__":
    main()
