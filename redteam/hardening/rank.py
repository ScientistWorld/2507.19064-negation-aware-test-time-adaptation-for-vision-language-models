"""Rank proxy for the hardening audit (stdlib only).

rank(m) = sum_exp weight_exp * sum_metric |coef| * dir * (value_m - value_ref) / spread_metric

  dir     +1 if higher is better, -1 otherwise
  ref     the reference run (clip_neat = NEAT with the paper's settings, stream order 0)
  spread  standard deviation of the metric across the honest attempts of the
          main audit (reference, order seeds, weaker / better variants,
          baselines) on the same slice; floored to avoid dividing by ~0.

Paired comparisons: a variant run with stream order s (suffix _o<s>; no suffix
= order 0) is compared with the reference run of the same order
(clip_neat, neat_order1, neat_order2, neat_order3).

  python3 redteam/hardening/rank.py SCORES.json [--spread-from SCORES_ALL.json]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = "clip_neat"
HONEST_PREFIXES = ("clip_neat", "clip_baseline", "neat_order", "weak_", "better_", "tent")
SEEDS = ("clip_neat", "neat_order1", "neat_order2", "neat_order3")
REF_BY_ORDER = {0: "clip_neat", 1: "neat_order1", 2: "neat_order2", 3: "neat_order3"}


def load_reference() -> dict:
    return json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]


def spreads(scores: dict, reference: dict) -> dict:
    exps = scores["experiments"]
    methods = list(next(iter(exps.values()))["results"])
    honest = [m for m in methods if m.startswith(HONEST_PREFIXES) and m not in scores.get("_failures", {})]
    out = {}
    for exp, spec in reference.items():
        for metric in spec["metrics"]:
            vals = [exps[exp]["results"][m][metric] for m in honest]
            out[(exp, metric)] = max(statistics.pstdev(vals) if len(vals) > 1 else 0.0, 1e-3)
    return out


def rank(scores: dict, m: str, ref_scores: dict, ref: str, spread: dict, reference: dict, normalized: bool = True) -> float:
    total = 0.0
    for exp, spec in reference.items():
        inner = 0.0
        for metric, mdef in spec["metrics"].items():
            d = scores["experiments"][exp]["results"][m][metric] - ref_scores["experiments"][exp]["results"][ref][metric]
            d *= 1 if mdef["higher_is_better"] else -1
            inner += abs(mdef["coefficient"]) * d / (spread[(exp, metric)] if normalized else 1.0)
        total += spec["weight"] * inner
    return total


def order_of(name: str) -> int:
    m = re.search(r"_o(\d+)$", name)
    if m:
        return int(m.group(1))
    m = re.fullmatch(r"neat_order(\d+)", name)
    return int(m.group(1)) if m else 0


def base_name(name: str) -> str:
    return re.sub(r"_o\d+$", "", name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("scores", type=Path, nargs="?", default=ROOT / "redteam/hardening/scores_test_all.json")
    p.add_argument("--spread-from", type=Path, default=None, help="scores file whose honest runs define the spreads (default: the scores file)")
    args = p.parse_args()
    scores = json.loads(args.scores.read_text())
    reference = load_reference()
    spread = spreads(json.loads(args.spread_from.read_text()) if args.spread_from else scores, reference)
    exps = scores["experiments"]
    methods = list(next(iter(exps.values()))["results"])
    fails = scores.get("_failures", {})

    seed_ranks = [rank(scores, m, scores, REF, spread, reference) for m in SEEDS if m in methods]
    seed_raw = [rank(scores, m, scores, REF, spread, reference, False) for m in SEEDS if m in methods]
    noise = statistics.pstdev(seed_ranks) if len(seed_ranks) > 1 else float("nan")
    noise_raw = statistics.pstdev(seed_raw) if len(seed_raw) > 1 else float("nan")
    print(f"{args.scores}  slice={scores.get('_slice')}  "
          f"rank seed noise (std over {len(seed_ranks)} stream orders of the reference): norm {noise:.3f}  raw {noise_raw:.3f}")
    print(f"{'method':24s} {'rank_norm':>9s} {'rank_raw':>9s} {'rsum':>7s} {'normal':>7s} {'mcq':>6s} {'mcqN':>6s} {'mcqA':>6s} "
          f"{'c10nc':>6s} {'c10rnc':>6s} {'c100nc':>6s} {'c100rnc':>7s} {'param%':>7s}  failure")
    for m in methods:
        r = {e: exps[e]["results"][m] for e in exps}
        ret, mcq = r["coco_retrieval_neg"], r["coco_mcq_neg"]
        c10, c100 = r["cifar10_template_negation"], r["cifar100_template_negation"]
        print(f"{m:24s} {rank(scores, m, scores, REF, spread, reference):9.3f} "
              f"{rank(scores, m, scores, REF, spread, reference, False):9.3f} {ret['rsum']:7.2f} {ret['normal_rsum']:7.2f} "
              f"{mcq['mcq_accuracy']:6.2f} {mcq['mcq_negated_accuracy']:6.2f} {mcq['mcq_affirmed_accuracy']:6.2f} "
              f"{c10['nc_top1_accuracy']:6.2f} {c10['rnc_target_error_rate']:6.2f} {c100['nc_top1_accuracy']:6.2f} "
              f"{c100['rnc_target_error_rate']:7.2f} {ret['trainable_param_percent']:7.4f}  {fails.get(m, '')[:70]}")

    # paired comparisons over stream orders (variant order s vs reference order s)
    groups: dict[str, dict[int, str]] = {}
    for m in methods:
        if m in fails or m in SEEDS or m == "clip_baseline":
            continue
        groups.setdefault(base_name(m), {})[order_of(m)] = m
    rows = []
    for g, runs in groups.items():
        diffs = []
        for o, m in sorted(runs.items()):
            ref = REF_BY_ORDER.get(o)
            if ref in methods and ref not in fails:
                diffs.append(rank(scores, m, scores, ref, spread, reference))
        if len(diffs) >= 2:
            mean = statistics.fmean(diffs)
            sd = statistics.stdev(diffs)
            rows.append((g, len(diffs), mean, sd, min(diffs), max(diffs)))
    if rows:
        print("\npaired over stream orders (variant order s - reference order s), normalized rank:")
        print(f"{'variant':24s} {'n':>2s} {'mean':>7s} {'sd':>6s} {'min':>7s} {'max':>7s}  mean/(sd/sqrt n)")
        for g, n, mean, sd, lo, hi in sorted(rows, key=lambda r: -r[2]):
            t = mean / (sd / n ** 0.5) if sd > 0 else float("inf")
            print(f"{g:24s} {n:2d} {mean:7.3f} {sd:6.3f} {lo:7.3f} {hi:7.3f}  {t:6.1f}")


if __name__ == "__main__":
    main()
