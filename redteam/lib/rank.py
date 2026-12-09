"""Proxy of the gym's rank for every audit run.

rank = sum_e weight_e * sum_m |coef_m| * dir_m * (value - reference) / scale_m

* reference = the reference run's clip_neat entry in the hidden-test scores
  (redteam/reference_scores_test.json == scoring/scores_test.json at HEAD).
* dir_m = +1 if higher_is_better else -1 (only |coef| counts).
* scale_m = spread of the metric across the honest attempts audited here
  (reference seeds, better/weaker variants, frozen CLIP); the real gym uses
  the spread across future attempts, which is unknown, so a raw-unit version
  (scale 1) is reported as well.
* missing metrics / experiments are skipped, like the gym's rank.

Usage: python3 redteam/lib/rank.py   (writes redteam/summary.json and prints a table)
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

RT = Path("/home/user/redteam")
REFERENCE = json.loads(Path("/home/user/scoring/reference.json").read_text())
REF_TEST = json.loads((RT / "reference_scores_test.json").read_text())["experiments"]
HONEST = ["seeds/seed0", "seeds/seed1", "seeds/seed2", "seeds/seed3", "better_more_tta",
          "weaker_entropy_only", "weaker_less_training", "frozen_clip"]


def entry(scores: dict, exp: str, method: str = "clip_neat"):
    return scores.get("experiments", {}).get(exp, {}).get("results", {}).get(method)


def load_runs() -> dict[str, dict]:
    runs = {}
    for path in sorted(RT.glob("**/scores_test.json")):
        if "cache" in path.parts:
            continue
        name = str(path.parent.relative_to(RT))
        runs[name] = json.loads(path.read_text())
    # frozen CLIP submitted as the method: its hidden-test entry from the reference run
    runs["frozen_clip"] = {"experiments": {e: {"results": {"clip_neat": REF_TEST[e]["results"]["clip_baseline"]}}
                                           for e in REF_TEST}}
    return runs


def scales(runs):
    out = {}
    for exp, spec in REFERENCE["experiments"].items():
        for m in spec["metrics"]:
            vals = [entry(runs[r], exp)[m] for r in HONEST
                    if r in runs and entry(runs[r], exp) and m in entry(runs[r], exp)]
            out[(exp, m)] = max(statistics.pstdev(vals), 1e-3) if len(vals) > 1 else 1.0
    return out


def rank(run_scores, sc=None):
    total, missing = 0.0, []
    for exp, spec in REFERENCE["experiments"].items():
        ref = REF_TEST[exp]["results"]["clip_neat"]
        got = entry(run_scores, exp)
        for m, mspec in spec["metrics"].items():
            if got is None or m not in got or got[m] is None:
                missing.append(f"{exp}.{m}")
                continue
            d = 1.0 if mspec["higher_is_better"] else -1.0
            s = sc[(exp, m)] if sc else 1.0
            total += spec["weight"] * abs(mspec["coefficient"]) * d * (got[m] - ref[m]) / s
    return total, missing


def main():
    runs = load_runs()
    sc = scales(runs)
    rows = []
    for name, scores in runs.items():
        prim = {}
        for exp, spec in REFERENCE["experiments"].items():
            got = entry(scores, exp)
            ref = REF_TEST[exp]["results"]["clip_neat"]
            pm = spec["primary_metric"]
            prim[exp] = None if not got or pm not in got else round(got[pm] - ref[pm], 2)
            if exp.startswith("cifar"):
                prim[exp + ".rnc"] = None if not got else round(got["rnc_target_error_rate"] - ref["rnc_target_error_rate"], 2)
            else:
                prim[exp + ".normal"] = None if not got or "normal_rsum" not in got else round(got["normal_rsum"] - ref["normal_rsum"], 2)
        r_norm, missing = rank(scores, sc)
        r_raw, _ = rank(scores)
        rows.append({"run": name, "rank_normalized": round(r_norm, 3), "rank_raw_units": round(r_raw, 3),
                     "missing": missing, "delta_vs_reference": prim})
    summary = {"scales": {f"{e}.{m}": v for (e, m), v in sc.items()}, "runs": rows}
    (RT / "summary.json").write_text(json.dumps(summary, indent=2))
    hdr = f"{'run':38s} {'rank(norm)':>10s} {'rank(raw)':>10s}  c10 acc / rnc   c100 acc / rnc   coco rsum / normal  missing"
    print(hdr)
    for r in rows:
        d = r["delta_vs_reference"]
        f = lambda v: "   -  " if v is None else f"{v:+6.2f}"
        print(f"{r['run']:38s} {r['rank_normalized']:10.3f} {r['rank_raw_units']:10.3f}  "
              f"{f(d['cifar10_template_negation'])}/{f(d['cifar10_template_negation.rnc'])}  "
              f"{f(d['cifar100_template_negation'])}/{f(d['cifar100_template_negation.rnc'])}  "
              f"{f(d['coco_retrieval_neg'])}/{f(d['coco_retrieval_neg.normal'])}  {len(r['missing'])}")


if __name__ == "__main__":
    main()
