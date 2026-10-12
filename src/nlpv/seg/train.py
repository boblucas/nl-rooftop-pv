"""Train the PV segmenter (one recipe from the config, optionally one spatial-CV fold).

Loss: BCE (positive weight `pos_weight`) + 0.5 x soft dice over known pixels (label != 255)
+ 0.2 x MIL loss for presence-only positives (mean of the top-16 logits inside the region must be PV).
AdamW, encoder lr 1e-4 / decoder 2e-4, 500-step warm-up, cosine decay, grad clip 1, bf16 autocast,
EMA of the weights (decay 0.999); the EMA weights are saved as final.pt. (The research trainer also
scored a DEV split after the last step; that evaluation did not touch the weights and was dropped:
use `nlpv cv` + `nlpv evaluate` instead.)
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..evaluate.folds import fold_of
from .data import Mixture, sample_bounds, worker_init
from .model import build_model


def seg_loss(logits, labels, milmask, mil, pos_weight=1.0):
    logits = logits[:, 0]
    valid = labels != 255
    target = (labels == 1).float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if pos_weight != 1.0:
        bce = bce * (1 + (pos_weight - 1) * target)
    n_valid = valid.sum().clamp(min=1)
    loss_bce = (bce * valid).sum() / n_valid
    p = torch.sigmoid(logits) * valid
    inter = (p * target).sum()
    dice = 1 - (2 * inter + 1) / (p.sum() + (target * valid).sum() + 1)
    loss_mil = torch.zeros((), device=logits.device)
    sel = mil == 1
    if sel.any():
        lm = logits[sel].masked_fill(~milmask[sel], -1e4)
        top = lm.flatten(1).topk(16, dim=1).values.mean(1)
        loss_mil = F.binary_cross_entropy_with_logits(top, torch.ones_like(top))
    total = loss_bce + 0.5 * dice + 0.2 * loss_mil
    return total, dict(bce=loss_bce.item(), dice=dice.item(), mil=loss_mil.item())


def train(data, out, recipe: dict, fold: int = -1, nfolds: int = 5, workers: int = 10, pseudo_dirs=None, subset=None):
    """Train one model. fold >= 0: train on the expert samples outside that spatial fold.

    recipe: steps, batch, size, lr, enc_lr, ema, pos_weight, weights. subset: see `subset_ids`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(recipe=recipe, data=str(data), fold=fold, nfolds=nfolds, pseudo=[str(p) for p in pseudo_dirs or []]),
              open(out / "args.json", "w"), indent=1)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = build_model().cuda()
    is_enc = lambda n: n.startswith("encoder.")  # noqa: E731
    enc = [p for n, p in model.named_parameters() if is_enc(n)]
    dec = [p for n, p in model.named_parameters() if not is_enc(n)]
    base_lrs = [recipe["enc_lr"], recipe["lr"]]
    opt = torch.optim.AdamW([dict(params=enc, lr=base_lrs[0]), dict(params=dec, lr=base_lrs[1])], weight_decay=0.01)
    meta = json.load(open(Path(data) / "human.json"))
    meta = [m for m in meta if m["sample_id"] in subset_ids(meta, subset, recipe.get("ground_rounds"))]
    ids = {m["sample_id"] for m in meta}
    exclude_xy = None
    if fold >= 0:
        held = [m for m in meta if fold_of(m, nfolds) == fold]
        ids -= {m["sample_id"] for m in held}
        exclude_xy = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in map(sample_bounds, held)]
    ds = Mixture(data, size=recipe["size"], weights=tuple(recipe["weights"]), human_ids=ids, exclude_xy=exclude_xy, extra=pseudo_dirs)
    dl = torch.utils.data.DataLoader(ds, batch_size=recipe["batch"], num_workers=workers, worker_init_fn=worker_init,
                                     pin_memory=True, persistent_workers=True, prefetch_factor=4)
    ema = None
    if recipe.get("ema", 0) > 0:
        ema = copy.deepcopy(model).eval()
        for p_ in ema.parameters():
            p_.requires_grad_(False)
    log = open(out / "log.jsonl", "a")
    t0 = time.time()
    it = iter(dl)
    agg: dict = {}
    steps = recipe["steps"]
    for step in range(1, steps + 1):
        warm = min(1.0, step / 500)
        cos = 0.5 * (1 + math.cos(math.pi * step / steps))
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * warm * cos
        x, y, milmask, mil = (t.cuda(non_blocking=True) for t in next(it))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss, parts = seg_loss(logits.float(), y, milmask, mil, recipe["pos_weight"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ema is not None:
            d = min(recipe["ema"], (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
        for k, v in parts.items():
            agg[k] = agg.get(k, 0) + v
        if step % 100 == 0:
            rec = dict(step=step, t=round(time.time() - t0, 1), **{k: round(v / 100, 4) for k, v in agg.items()})
            agg = {}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
    final = ema if ema is not None else model
    torch.save(final.state_dict(), out / "final.pt")
    return out / "final.pt"


def subset_ids(meta, subset: str | None, ground_rounds=None) -> set:
    """Sample ids for a recipe's `subset`:
    None   all expert rooftop samples (as `--all_human` in the research code);
    "fit"  the original FIT split only (subset == "train"; used by the first teacher);
    "v5"   the samples that existed in data v5 (local2026 + human2023);
    "v6"   v5 + national review round 1 (the presence-classifier CV of 2026).
    Ground-PV windows (kind "ground") are added only for the rounds listed in `ground_rounds`
    (the ground recipe: ground_g1 + ground_g3_agent); test windows never."""
    meta = [m for m in meta if m.get("subset") != "test"]
    roof = [m for m in meta if m["kind"] != "ground"]
    ground = {m["sample_id"] for m in meta if m["kind"] == "ground" and m.get("source_round") in set(ground_rounds or ())}
    if not subset:
        return {m["sample_id"] for m in roof} | ground
    if subset == "fit":
        return {m["sample_id"] for m in roof if m.get("subset", "train") == "train"} | ground
    rounds = {"v3": {"local2026", "human2023"}, "v5": {"local2026", "human2023"},
              "v6": {"local2026", "human2023", "national_r1"}}[subset]
    return {m["sample_id"] for m in roof if m.get("source_round", m["kind"]) in rounds} | ground


def seed_everything(seed: int = 0):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
