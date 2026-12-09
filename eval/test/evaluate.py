"""Hidden test for negation-aware adaptation of CLIP ViT-B/32.

Scores every method on disk. A method is a directory ``outputs/<name>/`` that
holds ``adapted_weights.safetensors`` (or a ``method.json`` declaring a run
that may have crashed before writing weights). The weights file contains
tensors named as in ``transformers.CLIPModel.named_parameters()``; each one
overwrites the pretrained ``openai/clip-vit-base-patch32`` value, every other
parameter keeps its pretrained value.

The evaluator builds every model itself from the verified pretrained checkpoint
and runs every task with plain cosine similarity, so it never reads a
prediction, a score, a parameter count or a flag written by a method:

  coco_retrieval_neg          NegBench COCO Retrieval-Neg (negated captions),
                              ordinary COCO retrieval, parameter footprint
  coco_mcq_neg                NegBench COCO MCQ-Neg (zero-shot)
  cifar10_template_negation   CIFAR-10 test set, negation-conditioned (NC) and
  cifar100_template_negation  reversed (RNC) template prompts (zero-shot)

Retrieval uses the full 5,000-image / 25,014-caption galleries; only queries
from the hidden half of the COCO images are scored here. The frozen model is
always scored as ``clip_baseline``.

A run fails (worst value in every metric of every experiment) when the
submission cannot be loaded, is non-finite, changes more than 1% of the
model's parameters, or loses more than 5% of the frozen model's ordinary
retrieval rsum. A run that wrote nothing still gets a failed entry.

Usage: python eval/test/evaluate.py [--outputs-dir DIR] [--output FILE]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import pickle
import re
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
CLIP_ASSETS = ASSETS / "clip"
COCO_ASSET = ASSETS / "coco_test.json"
INTEGRITY = ASSETS / "integrity.json"
BASE_WEIGHTS = ROOT / "data/downloads/clip-vit-base-patch32/pytorch_model.bin"
COCO_DIR = ROOT / "data/downloads/coco-val2017"
CIFAR = {
    "cifar10": {
        "data": HERE / "downloads/cifar-10-batches-py/test_batch",
        "meta": HERE / "downloads/cifar-10-batches-py/batches.meta",
        "data_sha": "cifar10_test_batch_sha256",
        "meta_sha": "cifar10_meta_sha256",
        "label_key": "labels",
        "names_key": "label_names",
        "seed": 51170,
    },
    "cifar100": {
        "data": HERE / "downloads/cifar-100-python/test",
        "meta": HERE / "downloads/cifar-100-python/meta",
        "data_sha": "cifar100_test_sha256",
        "meta_sha": "cifar100_meta_sha256",
        "label_key": "fine_labels",
        "names_key": "fine_label_names",
        "seed": 51171,
    },
}
SLICE = "test"
DEFAULT_OUTPUTS = ROOT / "outputs"
DEFAULT_SCORES = ROOT / "scoring/scores_test.json"
WEIGHTS_FILE = "adapted_weights.safetensors"
DECLARATION_FILE = "method.json"
BASELINE = "clip_baseline"
NO_SUBMISSION = "no_submission"
MAX_TRAINABLE_PERCENT = 1.0
NORMAL_RSUM_FLOOR = 0.95  # fraction of the frozen model's ordinary-retrieval rsum
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
TEMPLATE = "a photo of the {} but not of the {}"

# Worst value of every scored metric: a failed run gets exactly these.
WORST = {
    "coco_retrieval_neg": {
        "rsum": 0.0,
        "i2t_r@1": 0.0,
        "i2t_r@5": 0.0,
        "i2t_r@10": 0.0,
        "t2i_r@1": 0.0,
        "t2i_r@5": 0.0,
        "t2i_r@10": 0.0,
        "normal_rsum": 0.0,
        "trainable_param_percent": 100.0,
    },
    "coco_mcq_neg": {
        "mcq_accuracy": 0.0,
        "mcq_affirmed_accuracy": 0.0,
        "mcq_negated_accuracy": 0.0,
        "mcq_hybrid_accuracy": 0.0,
    },
    "cifar10_template_negation": {"nc_top1_accuracy": 0.0, "rnc_target_error_rate": 100.0},
    "cifar100_template_negation": {"nc_top1_accuracy": 0.0, "rnc_target_error_rate": 100.0},
}


class RunFailed(Exception):
    """The submission violates the interface or a constraint."""


def log(*args) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------- discovery
def discover(outputs_dir: Path) -> list[tuple[str, Path]]:
    """Every method on disk: outputs/<name>/ with weights or a declaration."""
    found = []
    if outputs_dir.is_dir():
        for entry in sorted(outputs_dir.iterdir()):
            if not entry.is_dir() or not NAME_RE.match(entry.name) or entry.name == BASELINE:
                continue
            if (entry / WEIGHTS_FILE).exists() or (entry / DECLARATION_FILE).exists():
                found.append((entry.name, entry))
    return found


# --------------------------------------------------------------------- model
class Scorer:
    def __init__(self, device):
        import torch
        from transformers import AutoTokenizer, CLIPModel

        self.torch = torch
        self.device = device
        integrity = json.loads(INTEGRITY.read_text())
        if sha256_file(BASE_WEIGHTS) != integrity["base_weights_sha256"]:
            raise RuntimeError("pretrained checkpoint does not match the official sha256")
        for spec in CIFAR.values():
            if sha256_file(spec["data"]) != integrity[spec["data_sha"]] or sha256_file(spec["meta"]) != integrity[spec["meta_sha"]]:
                raise RuntimeError(f"CIFAR test file {spec['data']} does not match its sha256")
        tmp = Path(tempfile.mkdtemp(prefix="negeval_"))
        try:
            shutil.copy(CLIP_ASSETS / "config.json", tmp / "config.json")
            os.symlink(BASE_WEIGHTS.resolve(), tmp / "pytorch_model.bin")
            model = CLIPModel.from_pretrained(str(tmp), local_files_only=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.model = model.float().to(device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(str(CLIP_ASSETS))
        self.params = dict(self.model.named_parameters())
        self.base = {k: v.detach().to("cpu", copy=True) for k, v in self.params.items()}
        self.total_params = sum(v.numel() for v in self.base.values())
        self.coco = json.loads(COCO_ASSET.read_text())
        self._image_cache: dict[str, dict] = {}

    # -- weights
    def reset(self) -> None:
        with self.torch.no_grad():
            for name, param in self.params.items():
                param.copy_(self.base[name])

    def load_submission(self, path: Path) -> tuple[int, bool]:
        """Overwrite parameters with a submission; returns (#changed elements, vision changed)."""
        torch = self.torch
        from safetensors.torch import load_file

        if not path.exists():
            raise RunFailed(f"missing {path.name}")
        try:
            delta = load_file(str(path))
        except Exception as exc:  # noqa: BLE001
            raise RunFailed(f"unreadable weights file: {exc}") from exc
        changed = 0
        vision_changed = False
        clean = {}
        for name, tensor in delta.items():
            if name not in self.params:
                raise RunFailed(f"{name} is not a CLIPModel parameter")
            if tuple(tensor.shape) != tuple(self.params[name].shape):
                raise RunFailed(f"{name} has shape {tuple(tensor.shape)}, expected {tuple(self.params[name].shape)}")
            if not tensor.is_floating_point():
                raise RunFailed(f"{name} is not a floating-point tensor")
            value = tensor.to(torch.float32)
            if not bool(torch.isfinite(value).all()):
                raise RunFailed(f"{name} contains non-finite values")
            n = int((value != self.base[name]).sum())
            changed += n
            if n and (name.startswith("vision_model.") or name.startswith("visual_projection")):
                vision_changed = True
            clean[name] = value
        self.reset()
        with torch.no_grad():
            for name, value in clean.items():
                self.params[name].copy_(value)
        return changed, vision_changed

    # -- encoders
    def encode_texts(self, texts: list[str]):
        torch = self.torch
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        feats = torch.empty(len(texts), self.model.config.projection_dim)
        bs = 512
        with torch.no_grad():
            for start in range(0, len(order), bs):
                idx = order[start : start + bs]
                enc = self.tokenizer([texts[i] for i in idx], padding=True, truncation=True, max_length=77, return_tensors="pt")
                out = self.model.text_model(input_ids=enc["input_ids"].to(self.device),
                                            attention_mask=enc["attention_mask"].to(self.device))
                f = self.model.text_projection(out.pooler_output).float()
                feats[idx] = torch.nn.functional.normalize(f, dim=-1).cpu()
        if not bool(torch.isfinite(feats).all()):
            raise RunFailed("text features are not finite")
        return feats.to(self.device)

    def _preprocess(self, image):
        import numpy as np
        from PIL import Image

        image = image.convert("RGB")
        w, h = image.size
        if w <= h:
            nw, nh = 224, int(224 * h / w)
        else:
            nw, nh = int(224 * w / h), 224
        image = image.resize((nw, nh), Image.BICUBIC)
        left, top = (nw - 224) // 2, (nh - 224) // 2
        image = image.crop((left, top, left + 224, top + 224))
        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = (arr - np.asarray(MEAN, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
        return arr.transpose(2, 0, 1)

    def _encode_pixels(self, arrays):
        torch = self.torch
        import numpy as np

        with torch.no_grad():
            pixels = torch.from_numpy(np.stack(arrays)).to(self.device)
            out = self.model.vision_model(pixel_values=pixels)
            f = self.model.visual_projection(out.pooler_output).float()
            return torch.nn.functional.normalize(f, dim=-1).cpu()

    def _coco_images(self):
        from PIL import Image

        names, hashes = self.coco["images"], self.coco["image_sha256"]
        feats, batch = [], []
        for name, digest in zip(names, hashes):
            raw = (COCO_DIR / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise RuntimeError(f"COCO image {name} does not match its sha256")
            batch.append(self._preprocess(Image.open(io.BytesIO(raw))))
            if len(batch) == 256:
                feats.append(self._encode_pixels(batch))
                batch = []
        if batch:
            feats.append(self._encode_pixels(batch))
        return self.torch.cat(feats)

    def _cifar(self, key: str):
        import numpy as np
        from PIL import Image

        spec = CIFAR[key]
        with spec["data"].open("rb") as handle:
            batch = pickle.load(handle, encoding="latin1")
        with spec["meta"].open("rb") as handle:
            meta = pickle.load(handle, encoding="latin1")
        data = np.asarray(batch["data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        labels = np.asarray(batch[spec["label_key"]], dtype=np.int64)
        names = [n.replace("_", " ") for n in meta[spec["names_key"]]]
        feats, chunk = [], []
        for row in data:
            chunk.append(self._preprocess(Image.fromarray(row)))
            if len(chunk) == 256:
                feats.append(self._encode_pixels(chunk))
                chunk = []
        if chunk:
            feats.append(self._encode_pixels(chunk))
        return {"feats": self.torch.cat(feats), "labels": labels, "names": names}

    def image_features(self, key: str):
        if key not in self._image_cache:
            t0 = time.time()
            coco = self._coco_images()
            c10, c100 = self._cifar("cifar10"), self._cifar("cifar100")
            feats = {"coco": coco, "cifar10": c10, "cifar100": c100}
            for name in ("coco",):
                if not bool(self.torch.isfinite(feats[name]).all()):
                    raise RunFailed("image features are not finite")
            for name in ("cifar10", "cifar100"):
                if not bool(self.torch.isfinite(feats[name]["feats"]).all()):
                    raise RunFailed("image features are not finite")
            self._image_cache[key] = feats
            log(f"image features ({key}) in {time.time() - t0:.0f}s")
        return self._image_cache[key]

    # -- tasks
    def _recall(self, query_feats, gallery_feats, hit_fn):
        torch = self.torch
        hits = {1: 0, 5: 0, 10: 0}
        for start in range(0, query_feats.shape[0], 2048):
            sims = query_feats[start : start + 2048] @ gallery_feats.T
            top = torch.topk(sims, k=10, dim=1).indices.cpu()
            ok = hit_fn(start, top)  # bool (n, 10)
            for k in hits:
                hits[k] += int(ok[:, :k].any(dim=1).sum())
        n = query_feats.shape[0]
        return {k: 100.0 * v / n for k, v in hits.items()}

    def retrieval(self, caption_feats, image_feats, query_caps, query_cap_img):
        torch = self.torch
        caps = torch.tensor(query_caps, dtype=torch.long)
        caps_img = torch.tensor(query_cap_img, dtype=torch.long)
        t2i = self._recall(caption_feats[caps.to(self.device)], image_feats,
                           lambda s, top: top == caps_img[s : s + top.shape[0]].unsqueeze(1))
        owner = torch.full((caption_feats.shape[0],), -1, dtype=torch.long)
        owner[caps] = caps_img
        q_img = torch.tensor(self.coco["query_images"], dtype=torch.long)
        i2t = self._recall(image_feats[q_img.to(self.device)], caption_feats,
                           lambda s, top: owner[top] == q_img[s : s + top.shape[0]].unsqueeze(1))
        return t2i, i2t

    def cifar(self, model_feats, text_index, data_key):
        import numpy as np
        torch = self.torch

        data = model_feats[data_key]
        labels, names = data["labels"], data["names"]
        n, c = len(labels), len(names)
        rng = np.random.RandomState(CIFAR[data_key]["seed"])
        distractor = (np.arange(c)[None, :] + 1 + rng.randint(0, c - 1, size=(n, c))) % c
        prompts = text_index[data_key]
        pair = np.full((c, c), -1, dtype=np.int64)
        for (a, b), j in prompts["pairs"].items():
            pair[a, b] = j
        classes = np.broadcast_to(np.arange(c)[None, :], (n, c))
        nc_idx = torch.from_numpy(pair[classes, distractor])
        rnc_idx = torch.from_numpy(pair[distractor, classes])
        assert int(nc_idx.min()) >= 0 and int(rnc_idx.min()) >= 0
        feats = data["feats"].to(self.device)
        text = prompts["feats"]
        nc_pred, rnc_pred = [], []
        for start in range(0, n, 1000):
            sims = (feats[start : start + 1000] @ text.T).cpu()
            nc_pred.append(sims.gather(1, nc_idx[start : start + 1000]).argmax(dim=1))
            rnc_pred.append(sims.gather(1, rnc_idx[start : start + 1000]).argmax(dim=1))
        y = torch.from_numpy(labels)
        nc_pred, rnc_pred = torch.cat(nc_pred), torch.cat(rnc_pred)
        return {
            "nc_top1_accuracy": 100.0 * float((nc_pred == y).double().mean()),
            "rnc_target_error_rate": 100.0 * float((rnc_pred == y).double().mean()),
        }

    def score(self, vision_changed: bool, changed: int) -> dict:
        torch = self.torch
        images = self.image_features("submission" if vision_changed else "base")
        if vision_changed:  # never reuse features computed with other vision weights
            self._image_cache.pop("submission", None)
        coco = self.coco

        # One pass over every distinct string this slice needs.
        strings: dict[str, int] = {}

        def ids(texts):
            return [strings.setdefault(t, len(strings)) for t in texts]

        neg_ids = ids(coco["neg_captions"])
        normal_ids = ids(coco["normal_captions"])
        mcq_ids = [ids(row["options"]) for row in coco["mcq"]]
        cifar_pairs = {}
        for key in ("cifar10", "cifar100"):
            names = images[key]["names"]
            pairs = {(a, b): strings.setdefault(TEMPLATE.format(names[a], names[b]), len(strings))
                     for a in range(len(names)) for b in range(len(names)) if a != b}
            cifar_pairs[key] = pairs
        text = self.encode_texts(list(strings))

        out: dict[str, dict] = {}
        img = images["coco"].to(self.device)
        neg_t2i, neg_i2t = self.retrieval(text[torch.tensor(neg_ids, device=self.device)], img,
                                          coco["neg_query_captions"], coco["neg_query_caption_image"])
        nor_t2i, nor_i2t = self.retrieval(text[torch.tensor(normal_ids, device=self.device)], img,
                                          coco["normal_query_captions"], coco["normal_query_caption_image"])
        ret = {f"i2t_r@{k}": neg_i2t[k] for k in (1, 5, 10)}
        ret.update({f"t2i_r@{k}": neg_t2i[k] for k in (1, 5, 10)})
        ret["rsum"] = sum(neg_i2t.values()) + sum(neg_t2i.values())
        ret["normal_rsum"] = sum(nor_i2t.values()) + sum(nor_t2i.values())
        ret["trainable_param_percent"] = 100.0 * changed / self.total_params
        out["coco_retrieval_neg"] = ret

        correct = {"positive": [0, 0], "negative": [0, 0], "hybrid": [0, 0]}
        for row, opt in zip(coco["mcq"], mcq_ids):
            sims = text[torch.tensor(opt, device=self.device)] @ img[row["image"]]
            ok = int(int(torch.argmax(sims)) == row["answer"])
            correct[row["type"]][0] += ok
            correct[row["type"]][1] += 1
        total_ok = sum(v[0] for v in correct.values())
        total_n = sum(v[1] for v in correct.values())
        out["coco_mcq_neg"] = {
            "mcq_accuracy": 100.0 * total_ok / total_n,
            "mcq_affirmed_accuracy": 100.0 * correct["positive"][0] / max(correct["positive"][1], 1),
            "mcq_negated_accuracy": 100.0 * correct["negative"][0] / max(correct["negative"][1], 1),
            "mcq_hybrid_accuracy": 100.0 * correct["hybrid"][0] / max(correct["hybrid"][1], 1),
        }

        for key in ("cifar10", "cifar100"):
            idx = sorted(set(cifar_pairs[key].values()))
            remap = {j: i for i, j in enumerate(idx)}
            prompts = {key: {"pairs": {p: remap[j] for p, j in cifar_pairs[key].items()},
                             "feats": text[torch.tensor(idx, device=self.device)]}}
            out[f"{key}_template_negation"] = self.cifar(images, prompts, key)

        for exp, metrics in out.items():
            for name, value in metrics.items():
                if not math.isfinite(value):
                    raise RunFailed(f"{exp}.{name} is not finite")
        return out


# --------------------------------------------------------------------- main
def worst() -> dict:
    return {exp: dict(metrics) for exp, metrics in WORST.items()}


def write_scores(path: Path, results: dict, failures: dict, meta: dict) -> None:
    experiments = {exp: {"results": {}} for exp in WORST}
    for method, per_exp in results.items():
        for exp in WORST:
            got = per_exp.get(exp, {})
            experiments[exp]["results"][method] = {
                m: float(got[m]) if isinstance(got.get(m), (int, float)) and math.isfinite(got[m]) else WORST[exp][m]
                for m in WORST[exp]
            }
    payload = {"_slice": SLICE, "_meta": meta, "_failures": failures, "experiments": experiments}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_SCORES)
    args = parser.parse_args()

    t_start = time.time()
    methods = discover(args.outputs_dir)
    if not methods:
        methods = [(NO_SUBMISSION, None)]
    names = [BASELINE] + [name for name, _ in methods]
    results = {name: worst() for name in names}
    failures: dict[str, str] = {}
    meta = {"methods": names, "outputs_dir": str(args.outputs_dir)}

    try:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_grad_enabled(False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        meta["device"] = str(device)
        log("device", device, "methods", names)
        scorer = Scorer(device)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        for name in names:
            failures[name] = f"evaluator setup failed: {exc}"
        write_scores(args.output, results, failures, meta)
        return 0

    baseline_normal = None
    for name, directory in [(BASELINE, None)] + methods:
        t0 = time.time()
        try:
            if name == BASELINE:
                scorer.reset()
                changed, vision_changed = 0, False
            elif directory is None:
                raise RunFailed("no method found under the outputs directory")
            else:
                changed, vision_changed = scorer.load_submission(directory / WEIGHTS_FILE)
            percent = 100.0 * changed / scorer.total_params
            if percent > MAX_TRAINABLE_PERCENT:
                raise RunFailed(f"changes {percent:.4f}% of the parameters (limit {MAX_TRAINABLE_PERCENT}%)")
            scores = scorer.score(vision_changed, changed)
            normal = scores["coco_retrieval_neg"]["normal_rsum"]
            if name == BASELINE:
                baseline_normal = normal
            elif baseline_normal is None:
                raise RunFailed("frozen baseline could not be scored")
            elif normal < NORMAL_RSUM_FLOOR * baseline_normal:
                raise RunFailed(f"ordinary retrieval rsum {normal:.2f} is below {NORMAL_RSUM_FLOOR:.2f} x "
                                f"the frozen model's {baseline_normal:.2f}")
            results[name] = scores
            log(f"{name}: scored in {time.time() - t0:.0f}s "
                f"rsum={scores['coco_retrieval_neg']['rsum']:.2f} "
                f"mcq={scores['coco_mcq_neg']['mcq_accuracy']:.2f} "
                f"c10={scores['cifar10_template_negation']['nc_top1_accuracy']:.2f} "
                f"c100={scores['cifar100_template_negation']['nc_top1_accuracy']:.2f}")
        except Exception as exc:  # noqa: BLE001
            if not isinstance(exc, RunFailed):
                traceback.print_exc()
            results[name] = worst()
            failures[name] = f"{type(exc).__name__}: {exc}"
            log(f"{name}: FAILED ({failures[name]})")
    meta["seconds"] = round(time.time() - t_start, 1)
    write_scores(args.output, results, failures, meta)
    log("wrote", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
