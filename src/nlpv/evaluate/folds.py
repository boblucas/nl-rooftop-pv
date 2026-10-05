"""Deterministic spatial folds over the expert samples: 2 km blocks, hashed into 5 folds.

Every CV number in the docs comes from models that never saw a sample's 2 km block; Utrecht chips
within 60 m of held-out samples are also dropped from training (seg/data.py).
"""
from __future__ import annotations

import hashlib


def block_of(bounds) -> str:
    cx, cy = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
    return f"{int(cx // 2000)}_{int(cy // 2000)}"


def fold_of_bounds(bounds, nfolds: int = 5) -> int:
    return int(hashlib.sha256(block_of(bounds).encode()).hexdigest(), 16) % nfolds


def fold_of(meta: dict, nfolds: int = 5) -> int:
    from ..seg.data import sample_bounds
    return fold_of_bounds(sample_bounds(meta), nfolds)
