"""Weight-space combinations of existing submissions (audit variants).

  soup  : element-wise mean of the submitted tensors of several runs
          python redteam/hardening/combine.py soup OUT_DIR RUN_DIR [RUN_DIR ...]
  wise  : interpolation between the pretrained values and one run,
          theta = base + a * (run - base)
          python redteam/hardening/combine.py wise OUT_DIR RUN_DIR --alpha 0.8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.clip_io import WEIGHTS_FILE, declare, load_clip  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["soup", "wise"])
    p.add_argument("out", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--alpha", type=float, default=0.8)
    args = p.parse_args()
    info = {"method": args.out.name, "mode": args.mode, "runs": [str(r) for r in args.runs], "alpha": args.alpha}
    declare(args.out, info)
    loaded = [load_file(str(r / WEIGHTS_FILE)) for r in args.runs]
    names = sorted(loaded[0])
    assert all(sorted(x) == names for x in loaded), "runs adapt different tensors"
    if args.mode == "soup":
        out = {n: torch.stack([x[n].float() for x in loaded]).mean(0).contiguous() for n in names}
    else:
        model, _ = load_clip(dev=torch.device("cpu"))
        base = dict(model.named_parameters())
        out = {n: (base[n].detach().float() + args.alpha * (loaded[0][n].float() - base[n].detach().float())).contiguous()
               for n in names}
    save_file(out, str(args.out / WEIGHTS_FILE))
    (args.out / "method.json").write_text(json.dumps({**info, "status": "done"}, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
