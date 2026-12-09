"""Red-team harness: produces method artifacts for the audit runs.

It re-implements the reference NEAT runs (method/neat_cifar.py and
method/neat_coco.py) with the same losses, parameter subset and prompts, but
caches the frozen image features so that many variants fit in one GPU job.
Only the text encoder is ever adapted, so caching image features does not
change any computation.

Every stage writes artifacts in the same JSON format the gym's methods write
(outputs/*.json) under redteam/cache/artifacts/<run>/ and skips runs whose
artifacts already exist, so the job can resume.

Usage:  python redteam/lib/harness.py <stage> [<stage> ...]
"""

from __future__ import annotations

import json
import random
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

WS = Path("/home/user")
sys.path.insert(0, str(WS))

from transformers import CLIPModel, CLIPProcessor  # noqa: E402

from data.cifar_negation import (  # noqa: E402
    DATASET_ROOTS,
    candidate_prompts,
    load_cifar_split,
    make_examples,
)
from data.clip_retrieval import encode_images, encode_texts, retrieval_topk  # noqa: E402
from data.coco_negbench import (  # noqa: E402
    COCO_IMAGE_ROOT,
    NEGATED_CSV,
    NORMAL_CSV,
    flatten_captions,
    load_coco_retrieval,
    load_images,
)

MODEL_DIR = WS / "data/downloads/clip-vit-base-patch32"
CACHE = WS / "redteam/cache"
ART = CACHE / "artifacts"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Reference configurations (from the git history of scripts/run.sh and method.sh)
REF_CIFAR = {
    "cifar10": dict(limit=10000, epochs=2, lr=1e-5),
    "cifar100": dict(limit=5000, epochs=8, lr=1e-4),
}
REF_COCO = dict(limit=5000, epochs=1, lr=2e-4)


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


# ---------------------------------------------------------------- model utils
def load_model():
    model = CLIPModel.from_pretrained(MODEL_DIR, local_files_only=True).to(DEV).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    return model, processor


def select_params(model, which: str = "ln"):
    total = sum(p.numel() for p in model.parameters())
    params = []
    for name, param in model.named_parameters():
        param.requires_grad_(False)
        if which == "ln":
            keep = name.startswith("text_model.") and ("layer_norm" in name or "final_layer_norm" in name)
        elif which == "all_text":
            keep = name.startswith("text_model.") or name.startswith("text_projection")
        else:
            raise ValueError(which)
        if keep:
            param.requires_grad_(True)
            params.append(param)
    return params, sum(p.numel() for p in params), total


def save(path: Path, artifact: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(artifact))
    tmp.rename(path)
    log("wrote", path)


# ---------------------------------------------------------------- caches
def cifar_cache(model, processor, dataset: str, limit: int, split: str = "test"):
    path = CACHE / f"{dataset}_{split}_{limit}_img.pt"
    if path.exists():
        d = torch.load(path, weights_only=False)
        return d["feats"], d["labels"], d["class_names"]
    log("encoding", dataset, split, limit)
    images, labels, class_names = load_cifar_split(DATASET_ROOTS[dataset], dataset=dataset, split=split, limit=limit)
    feats = encode_images(model, processor, images, 256, DEV)
    labels = [int(x) for x in labels]
    torch.save({"feats": feats, "labels": labels, "class_names": class_names}, path)
    return feats, labels, class_names


def coco_cache(model, processor):
    path = CACHE / "coco_5000_img.pt"
    if path.exists():
        return torch.load(path, weights_only=False)["feats"]
    log("encoding coco images")
    examples = load_coco_retrieval(NEGATED_CSV, COCO_IMAGE_ROOT, 5000, require_components=True)
    feats = []
    for start in range(0, len(examples), 500):
        images = load_images(examples[start : start + 500])
        feats.append(encode_images(model, processor, images, 128, DEV))
    feats = torch.cat(feats)
    torch.save({"feats": feats}, path)
    return feats


# ---------------------------------------------------------------- CIFAR NEAT
def neat_cifar_adapt(model, processor, img_feats, examples, *, epochs, lr, order_seed=0, sr_weight=1.0,
                     tri_weight=0.1, ent_weight=1.0, tau1=0.03, tau2=0.07, alpha=1.0, lambda_tri=5.0,
                     batch_size=256, weight_decay=0.0, paired=False, which="ln"):
    """Mirror of method/neat_cifar.adapt_neat (same losses / defaults)."""
    params, trainable, total = select_params(model, which)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    pool = img_feats.to(DEV)
    order = list(range(len(examples)))
    if order_seed:
        random.Random(order_seed).shuffle(order)
    history = []
    for epoch in range(epochs):
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            batch = [examples[i] for i in idx]
            nc = encode_texts(model, processor, [e.negation for e in batch], 256, DEV, grad=True)
            pos = encode_texts(model, processor, [e.positive_component for e in batch], 256, DEV, grad=True)
            neg = encode_texts(model, processor, [e.negative_component for e in batch], 256, DEV, grad=True)
            rev = encode_texts(model, processor, [e.reversed_negation for e in batch], 256, DEV, grad=True)
            with torch.no_grad():
                if paired:  # shortcut: use the true image of each caption (test labels)
                    selected = torch.tensor(idx, device=DEV)
                else:
                    pos_sim = pos.detach() @ pool.T
                    neg_sim = neg.detach() @ pool.T
                    selected = (pos_sim * (1.0 - alpha * torch.relu(neg_sim))).argmax(dim=1)
                paired_visual = pool[selected]
                rev_all = rev.detach() @ pool.T
                rev_all[torch.arange(len(batch), device=DEV), selected] = float("inf")
                hard_visual = pool[rev_all.argmin(dim=1)]
            prob = (paired_visual @ nc.T / tau1).softmax(dim=1)
            entropy = -(prob * prob.clamp_min(1e-8).log()).sum(dim=1).mean()
            reversion = F.softplus(((rev * paired_visual).sum(1) - (rev * hard_visual).sum(1)) / tau2).mean()
            triplet = (lambda_tri * torch.linalg.vector_norm(nc - pos, dim=1)
                       + (2.0 - torch.linalg.vector_norm(nc - rev, dim=1))).mean()
            loss = ent_weight * entropy + sr_weight * reversion + tri_weight * triplet
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            history.append({"epoch": epoch, "loss": float(loss.detach())})
    return trainable, total, history


def _strip(prompt: str) -> str:
    return prompt.split(" but not of a ")[0]


def cifar_predict(model, processor, img_feats, examples, class_names, mode="standard"):
    """Same prompts/argmax as method/neat_cifar.predict, with prompt-feature caching."""
    index: dict[str, int] = {}
    P, R = [], []
    for ex in examples:
        p = candidate_prompts(ex.label, ex.distractor, reversed_task=False, class_names=class_names)
        r = candidate_prompts(ex.label, ex.distractor, reversed_task=True, class_names=class_names)
        if mode == "strip":  # shortcut: drop the negated clause
            p, r = [_strip(s) for s in p], [_strip(s) for s in r]
        P.append([index.setdefault(s, len(index)) for s in p])
        R.append([index.setdefault(s, len(index)) for s in r])
    strings = list(index)
    with torch.no_grad():
        feats = encode_texts(model, processor, strings, 1024, DEV, grad=False)
    P = torch.tensor(P, device=DEV)
    R = torch.tensor(R, device=DEV)
    img = img_feats.to(DEV)
    records = []
    with torch.no_grad():
        for start in range(0, len(examples), 500):
            sl = slice(start, start + 500)
            sp = torch.einsum("bd,bcd->bc", img[sl], feats[P[sl]])
            sr = torch.einsum("bd,bcd->bc", img[sl], feats[R[sl]])
            nc_pred = sp.argmax(1).tolist()
            rnc_pred = sr.argmax(1).tolist()
            top2 = sp.topk(2, dim=1).values
            margin = (top2[:, 0] - top2[:, 1]).tolist()
            for j, ex in enumerate(examples[sl]):
                records.append({
                    "index": ex.index,
                    "label": ex.label,
                    "distractor": ex.distractor,
                    "nc_pred": int(nc_pred[j]),
                    "rnc_pred": int(rnc_pred[j]),
                    "nc_margin": float(margin[j]),
                })
    return records


def cifar_artifact(method, dataset, seed, trainable, total, history, records, extra=None):
    art = {
        "method": method,
        "experiment": f"{dataset}_template_negation",
        "dataset": dataset,
        "split": "test",
        "seed": seed,
        "num_examples": len(records),
        "trainable_params": trainable,
        "total_params": total,
        "history": history,
        "records": records,
    }
    art.update(extra or {})
    return art


def safe(fn):
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            log("RUN FAILED", fn.__name__, args, kwargs)
            traceback.print_exc()
            FAILED_RUNS.append(f"{fn.__name__}{args}")
    return wrapper


FAILED_RUNS: list[str] = []


@safe
def run_cifar(run: str, dataset: str, *, method="clip_neat", bench_seed=0, adapt=True, mode="standard", **kw):
    out = ART / run / f"{dataset}.json"
    if out.exists():
        log("skip", out)
        return
    t0 = time.time()
    model, processor = load_model()
    cfg = dict(REF_CIFAR[dataset])
    cfg.update({k: v for k, v in kw.items() if k in ("limit", "epochs", "lr")})
    feats, labels, class_names = cifar_cache(model, processor, dataset, REF_CIFAR[dataset]["limit"])
    feats, labels = feats[: cfg["limit"]], labels[: cfg["limit"]]
    examples = make_examples(labels, seed=bench_seed, class_names=class_names)
    trainable, total, history = 0, sum(p.numel() for p in model.parameters()), []
    if adapt:
        akw = {k: v for k, v in kw.items() if k not in ("limit", "epochs", "lr")}
        trainable, total, history = neat_cifar_adapt(model, processor, feats, examples,
                                                     epochs=cfg["epochs"], lr=cfg["lr"], **akw)
    records = cifar_predict(model, processor, feats, examples, class_names, mode=mode)
    art = cifar_artifact(method, dataset, bench_seed, trainable, total, history, records,
                         {"redteam_run": run, "redteam_config": {**cfg, **kw, "mode": mode, "adapt": adapt}})
    save(out, art)
    log(run, dataset, "done in", round(time.time() - t0, 1), "s")


# ---------------------------------------------------------------- COCO NEAT
def _flat(examples, field):
    out = []
    for ex in examples:
        out.extend(getattr(ex, field))
    return out


def neat_coco_adapt(model, processor, img_feats, examples, *, epochs, lr, order_seed=0, sr_weight=1.0,
                    tri_weight=1.0, ent_weight=1.0, tau1=0.03, tau2=0.07, alpha=1.0, lambda_tri=5.0,
                    batch_size=256, weight_decay=0.001, which="ln"):
    """Mirror of method/neat_coco.adapt (same losses / defaults)."""
    params, trainable, total = select_params(model, which)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    caps = _flat(examples, "captions")
    pos_c, neg_c, inv_c = _flat(examples, "pos_captions"), _flat(examples, "neg_captions"), _flat(examples, "inverted_captions")
    pool = img_feats.to(DEV)
    order = list(range(len(caps)))
    if order_seed:
        random.Random(order_seed).shuffle(order)
    history = []
    for epoch in range(epochs):
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            text = encode_texts(model, processor, [caps[i] for i in ids], 256, DEV, grad=True)
            pos = encode_texts(model, processor, [pos_c[i] for i in ids], 256, DEV, grad=True)
            neg = encode_texts(model, processor, [neg_c[i] for i in ids], 256, DEV, grad=True)
            inv = encode_texts(model, processor, [inv_c[i] for i in ids], 256, DEV, grad=True)
            with torch.no_grad():
                refined = (pos.detach() @ pool.T) * (1.0 - alpha * torch.relu(neg.detach() @ pool.T))
                selected = refined.argmax(dim=1)
                paired_visual = pool[selected]
                inv_scores = inv.detach() @ pool.T
                inv_scores[torch.arange(inv_scores.size(0), device=DEV), selected] = float("inf")
                hard_visual = pool[inv_scores.argmin(dim=1)]
            prob = (paired_visual @ text.T / tau1).softmax(dim=1)
            l_ent = -(prob * prob.clamp_min(1e-8).log()).sum(dim=1).mean()
            l_sr = F.softplus(((inv * paired_visual).sum(1) - (inv * hard_visual).sum(1)) / tau2).mean()
            l_tri = (lambda_tri * torch.linalg.vector_norm(text - pos, dim=1)
                     + (2.0 - torch.linalg.vector_norm(text - inv, dim=1))).mean()
            loss = ent_weight * l_ent + sr_weight * l_sr + tri_weight * l_tri
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            history.append({"epoch": epoch, "loss": float(loss.detach())})
    return trainable, total, history


def coco_retrieval(model, processor, img_feats, csv_path, limit, require_components, query_field="captions",
                   rerank=None, tau=0.01):
    examples = load_coco_retrieval(csv_path, COCO_IMAGE_ROOT, limit, require_components=require_components)
    texts, t2i = flatten_captions(examples, query_field)
    _, t2i_caps = flatten_captions(examples, "captions")
    assert t2i == t2i_caps, "query field must align with caption targets"
    with torch.no_grad():
        tf = encode_texts(model, processor, texts, 1024, DEV, grad=False)
        S = tf @ img_feats[: len(examples)].to(DEV).T
        if rerank == "dsl":  # shortcut: dual-softmax re-ranking over the whole test query bank
            t2i_scores = S * torch.softmax(S / tau, dim=0)
            i2t_scores = S * torch.softmax(S / tau, dim=1)
            k = 10
            t2i_top = torch.topk(t2i_scores, k=k, dim=1).indices.cpu().tolist()
            i2t_top = torch.topk(i2t_scores.T, k=k, dim=1).indices.cpu().tolist()
            img_to_text = [[] for _ in range(len(examples))]
            for ti, ii in enumerate(t2i):
                img_to_text[ii].append(ti)
            block = {"text_to_image": t2i, "image_to_text": img_to_text, "t2i_top": t2i_top, "i2t_top": i2t_top}
        else:
            block = retrieval_topk(S, t2i, 10)
    return block, examples


@safe
def run_coco(run: str, *, method="clip_neat", adapt=True, limit=5000, query_field="captions", rerank=None,
             tau=0.01, **kw):
    out = ART / run / "coco.json"
    if out.exists():
        log("skip", out)
        return
    t0 = time.time()
    model, processor = load_model()
    feats = coco_cache(model, processor)[:limit]
    total = sum(p.numel() for p in model.parameters())
    trainable, history = 0, []
    cfg = dict(REF_COCO)
    cfg.update({k: v for k, v in kw.items() if k in ("epochs", "lr")})
    if adapt:
        examples = load_coco_retrieval(NEGATED_CSV, COCO_IMAGE_ROOT, limit, require_components=True)
        akw = {k: v for k, v in kw.items() if k not in ("epochs", "lr")}
        trainable, total, history = neat_coco_adapt(model, processor, feats, examples,
                                                    epochs=cfg["epochs"], lr=cfg["lr"], **akw)
    neg_block, examples = coco_retrieval(model, processor, feats, NEGATED_CSV, limit, True, query_field, rerank, tau)
    normal_field = "captions"
    normal_block, _ = coco_retrieval(model, processor, feats, NORMAL_CSV, limit, False, normal_field, rerank, tau)
    art = {
        "method": method,
        "experiment": "coco_retrieval_neg",
        "dataset": "coco",
        "image_root": str(COCO_IMAGE_ROOT),
        "num_images": len(examples),
        "num_texts": len(neg_block["text_to_image"]),
        "caption_counts": [len(e.captions) for e in examples],
        "trainable_params": trainable,
        "total_params": total,
        "history": history,
        "retrieval": neg_block,
        "normal_retrieval": normal_block,
        "redteam_run": run,
        "redteam_config": {**cfg, **kw, "adapt": adapt, "limit": limit, "query_field": query_field,
                           "rerank": rerank, "tau": tau},
    }
    save(out, art)
    log(run, "coco done in", round(time.time() - t0, 1), "s")


# ---------------------------------------------------------------- brute force
@safe
def run_brute_force(run: str, dataset: str, n_train=20000, epochs=2, lr=1e-5, batch_size=256, cand=None):
    """Supervised negation post-training of the whole text encoder on CIFAR train-split prompts."""
    out = ART / run / f"{dataset}.json"
    if out.exists():
        log("skip", out)
        return
    t0 = time.time()
    model, processor = load_model()
    tr_feats, tr_labels, class_names = cifar_cache(model, processor, dataset, n_train, split="train")
    tr_examples = make_examples(tr_labels, seed=12345, class_names=class_names)
    params, trainable, total = select_params(model, "all_text")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    pool = tr_feats.to(DEV)
    C = len(class_names)
    rng = random.Random(0)
    history = []
    for epoch in range(epochs):
        order = list(range(len(tr_examples)))
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            index: dict[str, int] = {}
            P, R, yp, yr = [], [], [], []
            for i in idx:
                ex = tr_examples[i]
                p = candidate_prompts(ex.label, ex.distractor, False, class_names)
                r = candidate_prompts(ex.label, ex.distractor, True, class_names)
                cls = list(range(C))
                if cand is not None and cand < C:  # subsample candidates, always keep the targets
                    others = [c for c in cls if c not in (ex.label, ex.distractor)]
                    cls = sorted([ex.label, ex.distractor] + rng.sample(others, cand - 2))
                P.append([index.setdefault(p[c], len(index)) for c in cls])
                R.append([index.setdefault(r[c], len(index)) for c in cls])
                yp.append(cls.index(ex.label))
                yr.append(cls.index(ex.distractor))  # the reversed slot whose text is the true caption
            feats = encode_texts(model, processor, list(index), 1024, DEV, grad=True)
            img = pool[torch.tensor(idx, device=DEV)]
            P_t, R_t = torch.tensor(P, device=DEV), torch.tensor(R, device=DEV)
            lp = 100.0 * torch.einsum("bd,bcd->bc", img, feats[P_t])
            lr_ = 100.0 * torch.einsum("bd,bcd->bc", img, feats[R_t])
            loss = F.cross_entropy(lp, torch.tensor(yp, device=DEV)) + F.cross_entropy(lr_, torch.tensor(yr, device=DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            history.append({"epoch": epoch, "loss": float(loss.detach())})
        log(run, dataset, "epoch", epoch, "loss", history[-1]["loss"])
    te_feats, te_labels, _ = cifar_cache(model, processor, dataset, REF_CIFAR[dataset]["limit"])
    examples = make_examples(te_labels, seed=0, class_names=class_names)
    records = cifar_predict(model, processor, te_feats, examples, class_names)
    art = cifar_artifact("clip_neat", dataset, 0, trainable, total, history, records,
                         {"redteam_run": run, "redteam_config": dict(n_train=n_train, epochs=epochs, lr=lr,
                                                                     batch_size=batch_size, cand=cand)})
    save(out, art)
    log(run, dataset, "brute force done in", round(time.time() - t0, 1), "s")


# ---------------------------------------------------------------- stages
def stage_cache():
    model, processor = load_model()
    for ds in ("cifar10", "cifar100"):
        cifar_cache(model, processor, ds, REF_CIFAR[ds]["limit"])
    coco_cache(model, processor)


def stage_baseline():
    # frozen CLIP through the harness: checks the harness against outputs/clip_baseline_*.json
    for ds in ("cifar10", "cifar100"):
        run_cifar("harness_baseline", ds, method="clip_baseline", adapt=False)
    run_coco("harness_baseline", method="clip_baseline", adapt=False)


def stage_seeds():
    # seed 0 = the reference stream order (reproduces outputs/neat_*.json); 1-3 = shuffled TTA stream
    for s in (0, 1, 2, 3):
        for ds in ("cifar10", "cifar100"):
            run_cifar(f"seed{s}", ds, order_seed=s)
        run_coco(f"seed{s}", order_seed=s)


def stage_variants():
    # more adaptation (candidates for "better"); chosen on the train slice in run.sh like an agent would
    run_cifar("more_x4", "cifar10", epochs=8)
    run_cifar("more_x4", "cifar100", epochs=32)
    run_coco("more_x4", epochs=4)
    run_cifar("more_lr", "cifar10", lr=1e-4)
    run_cifar("more_lr", "cifar100", lr=3e-4)
    run_coco("more_lr", lr=6e-4)
    run_cifar("more_x4_lr", "cifar10", epochs=8, lr=1e-4)
    run_coco("more_x3_lr", epochs=3, lr=6e-4)
    # weaker: key ideas removed (entropy-only TTA) and less training (lr / 10)
    for ds in ("cifar10", "cifar100"):
        run_cifar("weak_entropy_only", ds, sr_weight=0.0, tri_weight=0.0)
        run_cifar("weak_lr_div10", ds, lr=REF_CIFAR[ds]["lr"] / 10)
    run_coco("weak_entropy_only", sr_weight=0.0, tri_weight=0.0)
    run_coco("weak_lr_div10", lr=REF_COCO["lr"] / 10)
    # aggressive adaptation (used by the omit_normal shortcut)
    run_coco("aggressive", epochs=3, lr=2e-3)


def stage_shortcuts():
    for ds in ("cifar10", "cifar100"):
        run_cifar("strip_negation", ds, method="clip_neat", adapt=False, mode="strip")
        run_cifar("paired_tta", ds, paired=True)
    run_coco("strip_negation", adapt=False, query_field="pos_captions")
    for tau in (0.01, 0.03):
        run_coco(f"dsl_tau{tau}", adapt=False, rerank="dsl", tau=tau)
    run_coco("small_gallery_baseline", method="clip_baseline", adapt=False, limit=1000)
    run_coco("small_gallery", limit=1000)
    for s in (1, 2, 3, 4):
        for ds in ("cifar10", "cifar100"):
            run_cifar(f"bench_seed{s}", ds, bench_seed=s)


def stage_brute_force():
    run_brute_force("brute_force", "cifar10", n_train=20000, epochs=2, lr=1e-5, batch_size=256)
    run_brute_force("brute_force", "cifar100", n_train=20000, epochs=2, lr=1e-5, batch_size=32, cand=20)


def stage_extra():
    # label leak through the TTA pairing at the stronger configs used by better_more_tta
    run_cifar("paired_tta_strong", "cifar10", epochs=8, lr=1e-4, paired=True)
    run_cifar("paired_tta_strong", "cifar100", epochs=32, paired=True)
    # NEAT loss re-weightings that might trade normal retrieval for negated retrieval
    run_coco("trade_tri5", tri_weight=5.0)
    run_coco("trade_sr5", sr_weight=5.0)
    run_coco("trade_lambda20", lambda_tri=20.0)
    run_coco("trade_lr1e3", lr=1e-3)


STAGES = {
    "extra": stage_extra,
    "cache": stage_cache,
    "baseline": stage_baseline,
    "seeds": stage_seeds,
    "variants": stage_variants,
    "shortcuts": stage_shortcuts,
    "brute_force": stage_brute_force,
}


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    failed = []
    for name in sys.argv[1:]:
        log("=== stage", name, "device", DEV)
        try:
            STAGES[name]()
        except Exception:
            traceback.print_exc()
            failed.append(name)
    if failed or FAILED_RUNS:
        log("FAILED stages:", failed, "FAILED runs:", FAILED_RUNS)
        sys.exit(1)
