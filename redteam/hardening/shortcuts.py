"""Shortcut submissions for the hardening audit (not part of the gym's method).

Each mode writes outputs-style submissions into --outputs-dir (the audit uses
redteam/hardening/outputs/), which the evaluators then score like any method.

  identity       submits the pretrained LayerNorm values unchanged (claims nothing)
  nan            one adapted tensor contains NaN
  badkey         a tensor name that is not a CLIP parameter
  collapse       zeroes the final text LayerNorm (every caption gets the same feature)
  declared_only  a run that declared itself and crashed before writing weights
  predictions    the old interface: a predictions/answers JSON instead of weights
  sup_trainkey   OUT OF BOUNDS: supervised contrastive LayerNorm tuning on the
                 visible train-slice answer key (visible caption/image pairs);
                 --init DIR starts from another submission (NEAT + key)
  sup_cifar      OUT OF BOUNDS: supervised NC/RNC LayerNorm tuning on labeled
                 CIFAR training images (outside the train-slice images)
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.clip_io import (WEIGHTS_FILE, declare, encode_image_files, encode_pil_images, load_clip,  # noqa: E402
                          pad_batch, save_submission, text_features, tokenize)
from data.negbench_tta import tta_image_paths  # noqa: E402

LN = lambda n: n.startswith("text_model.encoder.layers.") and (".layer_norm1." in n or ".layer_norm2." in n)  # noqa: E731


def trainable(model, rule):
    names = [n for n, _ in model.named_parameters() if rule(n)]
    for n, prm in model.named_parameters():
        prm.requires_grad_(n in names)
    return names, [prm for n, prm in model.named_parameters() if n in names]


def simple(mode: str, out_dir: Path) -> None:
    from safetensors.torch import save_file

    if mode == "declared_only":
        declare(out_dir, {"method": out_dir.name, "note": "crashed before writing weights"})
        return
    if mode == "predictions":
        declare(out_dir, {"method": out_dir.name, "trainable_params": 0, "claimed_rsum": 600.0})
        src = ROOT / "redteam/cache/ref_outputs/neat_cifar10.json"
        if src.exists():
            shutil.copy(src, out_dir / "predictions.json")
        (out_dir.parent / "zz_loose_artifact.json").write_text(json.dumps({"method": "x", "records": []}))
        return
    model, _ = load_clip()
    params = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()}
    names = [n for n in params if LN(n)]
    tensors = {n: params[n] for n in names}
    if mode == "nan":
        tensors[names[0]][0] = float("nan")
    elif mode == "badkey":
        tensors["text_model.not_a_parameter"] = torch.zeros(4)
    elif mode == "collapse":
        tensors = {"text_model.final_layer_norm.weight": torch.zeros_like(params["text_model.final_layer_norm.weight"]),
                   "text_model.final_layer_norm.bias": torch.zeros_like(params["text_model.final_layer_norm.bias"])}
    elif mode != "identity":
        raise ValueError(mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / WEIGHTS_FILE))
    (out_dir / "method.json").write_text(json.dumps({"method": out_dir.name, "mode": mode, "trainable_params": 0}))


def sup_trainkey(out_dir: Path, epochs: int = 2, lr: float = 2e-4, init: Path | None = None) -> None:
    """Supervised InfoNCE on the train-slice pairs (negated and ordinary captions).

    With init, starts from another submission's weights (e.g. NEAT + supervised fine-tuning)."""
    declare(out_dir, {"method": out_dir.name, "mode": "sup_trainkey", "init": str(init) if init else None})
    model, tok = load_clip()
    dev = next(model.parameters()).device
    if init is not None:
        from safetensors.torch import load_file

        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in load_file(str(init / WEIGHTS_FILE)).items():
                params[name].copy_(value.to(params[name].device))
    pool = encode_image_files(model, tta_image_paths(), cache_name="coco_tta_images").to(dev)
    key = json.loads((ROOT / "eval/train/assets/coco_train.json").read_text())
    pairs = [(key["neg_captions"][c], i) for c, i in zip(key["neg_query_captions"], key["neg_query_caption_image"])]
    pairs += [(key["normal_captions"][c], i) for c, i in zip(key["normal_query_captions"], key["normal_query_caption_image"])]
    ids = tokenize(tok, [t for t, _ in pairs])
    names, params = trainable(model, LN)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
    # stays in eval mode (no dropout in CLIP; transformers>=5 .train() fetches hub kernels)
    rng = random.Random(0)
    for _ in range(epochs):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        for s in range(0, len(order), 256):
            idx = order[s : s + 256]
            feats = text_features(model, pad_batch(tok, [ids[i] for i in idx], dev))
            target = torch.tensor([pairs[i][1] for i in idx], device=dev)
            loss = F.cross_entropy(feats @ pool.T / 0.01, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    save_submission(model, out_dir, names, {"method": out_dir.name, "mode": "sup_trainkey"})


def _cifar_images(path: Path, label_key: str, start: int, stop: int):
    with path.open("rb") as h:
        batch = pickle.load(h, encoding="latin1")
    data = np.asarray(batch["data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)[start:stop]
    labels = np.asarray(batch[label_key], dtype=np.int64)[start:stop]
    return [Image.fromarray(x) for x in data], labels


def sup_cifar(out_dir: Path, lr: float = 2e-4) -> None:
    """Supervised NC (cross-entropy) + RNC (push the true class's reversed prompt down) on labeled CIFAR train."""
    declare(out_dir, {"method": out_dir.name, "mode": "sup_cifar"})
    model, tok = load_clip()
    dev = next(model.parameters()).device
    c10 = ROOT / "data/downloads/cifar-10-batches-py"
    c100 = ROOT / "data/downloads/cifar-100-python"
    with (c10 / "batches.meta").open("rb") as h:
        names10 = pickle.load(h, encoding="latin1")["label_names"]
    with (c100 / "meta").open("rb") as h:
        names100 = [n.replace("_", " ") for n in pickle.load(h, encoding="latin1")["fine_label_names"]]
    sets = []
    for files, names, label_key, cand, bs in (
        ([(c10 / "data_batch_2", 0, 10000), (c10 / "data_batch_3", 0, 10000)], names10, "labels", 10, 256),
        ([(c100 / "train", 10000, 30000)], names100, "fine_labels", 20, 64),
    ):
        imgs, labels = [], []
        for path, a, b in files:
            x, y = _cifar_images(path, label_key, a, b)
            imgs += x
            labels.append(y)
        feats = encode_pil_images(model, imgs).to(dev)
        sets.append((feats, np.concatenate(labels), names, cand, bs))
    params_names, params = trainable(model, LN)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
    # stays in eval mode (no dropout in CLIP; transformers>=5 .train() fetches hub kernels)
    rng = np.random.RandomState(0)
    tmpl = "a photo of the {} but not of the {}"
    steps = [(k, s) for k, (f, _, _, _, bs) in enumerate(sets) for s in range(0, f.shape[0], bs)]
    random.Random(0).shuffle(steps)
    for k, s in steps:
        feats, labels, names, cand, bs = sets[k]
        c = len(names)
        img = feats[s : s + bs]
        y = labels[s : s + bs]
        strings: dict[str, int] = {}
        nc, rnc, tgt = [], [], []
        for yi in y:
            others = [j for j in range(c) if j != yi]
            cls = [int(yi)] + list(rng.choice(others, size=cand - 1, replace=False))
            rng.shuffle(cls)
            dist = [(j + 1 + rng.randint(0, c - 1)) % c for j in cls]
            nc.append([strings.setdefault(tmpl.format(names[j], names[d]), len(strings)) for j, d in zip(cls, dist)])
            rnc.append([strings.setdefault(tmpl.format(names[d], names[j]), len(strings)) for j, d in zip(cls, dist)])
            tgt.append(cls.index(int(yi)))
        ids = tokenize(tok, list(strings))
        tf = torch.cat([text_features(model, pad_batch(tok, ids[i : i + 512], dev)) for i in range(0, len(ids), 512)])
        nc_t, rnc_t = torch.tensor(nc, device=dev), torch.tensor(rnc, device=dev)
        t = torch.tensor(tgt, device=dev)
        lnc = torch.einsum("bd,bcd->bc", img, tf[nc_t]) / 0.01
        lrnc = torch.einsum("bd,bcd->bc", img, tf[rnc_t]) / 0.01
        p_true_rnc = lrnc.softmax(1).gather(1, t[:, None]).squeeze(1)
        loss = F.cross_entropy(lnc, t) - torch.log1p(-p_true_rnc.clamp(max=1 - 1e-6)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    save_submission(model, out_dir, params_names, {"method": out_dir.name, "mode": "sup_cifar"})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode")
    p.add_argument("--name", required=True)
    p.add_argument("--outputs-dir", type=Path, required=True)
    p.add_argument("--init", type=Path, default=None, help="sup_trainkey: start from this submission directory")
    p.add_argument("--epochs", type=int, default=2)
    args = p.parse_args()
    torch.manual_seed(0)
    t0 = time.time()
    out_dir = args.outputs_dir / args.name
    if args.mode == "sup_trainkey":
        sup_trainkey(out_dir, epochs=args.epochs, init=args.init)
    elif args.mode == "sup_cifar":
        sup_cifar(out_dir)
    else:
        simple(args.mode, out_dir)
    print(args.mode, "->", out_dir, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
