"""Small metric helpers (presence AP / F1, area error)."""
from __future__ import annotations

import numpy as np


def average_precision(scores, truth) -> float:
    order = np.argsort(-np.asarray(scores))
    t = np.asarray(truth)[order]
    tp = np.cumsum(t)
    precision = tp / np.arange(1, len(t) + 1)
    return float((precision * t).sum() / max(1, t.sum()))


def f1_at(scores, truth, thr) -> dict:
    s = np.asarray(scores) >= thr
    t = np.asarray(truth).astype(bool)
    tp = int((s & t).sum()); fp = int((s & ~t).sum()); fn = int((~s & t).sum()); tn = int((~s & ~t).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, f1=2 * tp / max(1, 2 * tp + fp + fn))


def best_f1(scores, truth) -> dict:
    best = None
    for thr in np.unique(scores):
        r = f1_at(scores, truth, thr)
        if best is None or r["f1"] > best["f1"]:
            best = dict(r, thr=float(thr))
    return best


def area_errors(pred, truth) -> dict:
    """Per-building relative error summary: median |error|, share within 20 / 30 %, aggregate bias."""
    pred = np.asarray(pred, float); truth = np.asarray(truth, float)
    e = (pred - truth) / truth
    return dict(n=int(len(e)), med_abs=float(np.median(np.abs(e))) if len(e) else float("nan"),
                within20=float((np.abs(e) < 0.2).mean()) if len(e) else float("nan"),
                within30=float((np.abs(e) < 0.3).mean()) if len(e) else float("nan"),
                bias=float(pred.sum() / truth.sum() - 1) if len(e) else float("nan"))
