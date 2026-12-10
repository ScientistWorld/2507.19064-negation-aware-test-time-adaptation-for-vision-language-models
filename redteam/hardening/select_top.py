"""Pick the best sweep variants on the VISIBLE slice only (stdlib).

Ranks every run in SWEEP_SCORES against the reference (clip_neat) of
MAIN_SCORES with the spreads of MAIN_SCORES' honest runs (both train slice),
prints the sweep table, and writes the top-k names (excluding weight-space
combinations, which have no per-order replicate) to OUT, one per line.

  python3 redteam/hardening/select_top.py SWEEP_SCORES MAIN_SCORES OUT [k]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank import REF, load_reference, rank, spreads  # noqa: E402


def main() -> None:
    sweep = json.loads(Path(sys.argv[1]).read_text())
    main_scores = json.loads(Path(sys.argv[2]).read_text())
    out = Path(sys.argv[3])
    k = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    assert sweep.get("_slice") == "train" and main_scores.get("_slice") == "train", "selection must use the train slice"
    reference = load_reference()
    spread = spreads(main_scores, reference)
    methods = [m for m in next(iter(sweep["experiments"].values()))["results"]
               if m != "clip_baseline" and m not in sweep.get("_failures", {})]
    table = sorted(((rank(sweep, m, main_scores, REF, spread, reference), m) for m in methods), reverse=True)
    print("visible-slice rank vs clip_neat (order 0):")
    for r, m in table:
        print(f"  {m:24s} {r:7.3f}")
    for m, why in sweep.get("_failures", {}).items():
        print(f"  {m:24s} FAILED {why[:80]}")
    top = [m for r, m in table if not m.startswith(("sw_soup", "sw_wise"))][:k]
    out.write_text("".join(f"{m}\n" for m in top))
    print("selected:", top)


if __name__ == "__main__":
    main()
