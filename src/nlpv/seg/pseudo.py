"""Pseudo-labelled crops for self-training of the presence model.

Crops (512 px, 41 m) centred on random 3DBAG buildings in tiles far from any expert sample; a teacher
model (D4 TTA) labels them: 1 where p >= hi, 0 where p <= lo, 0 on ground > 1.5 m from every building
(rooftop PV cannot be there), unknown in a 4 px ring around p >= 0.5 and elsewhere. All PV crops are
kept and about half of the non-PV crops.

Pseudo-labels helped presence slightly but hurt panel area (the unknown ring leaves gaps between arrays
unsupervised, so masks merge across them); the area model is trained without them (docs/METHOD.md).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from scipy import ndimage

from ..buildings import scene
from ..imagery import read_window, tile_path
from ..labels.rules import near_building_mask
from ..raster import GSD

CROP = 512
CTX = 64


def run(ckpt, tiles, out, per_tile=24, hi=0.9, lo=0.05, seed=0, shard=0, nshards=1):
    from .model import load_model
    from .predict import predict
    random.seed(seed)
    out = Path(out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    model = load_model(ckpt, channels_last=False)
    meta = []
    for ti, (x, y) in enumerate(tiles):
        if ti % nshards != shard or not tile_path(x, y).exists():
            continue
        sc = scene((x, y, x + 1000, y + 1000), margin=0)
        pids = [p for p, r in sc.items() if x + 30 < r["footprint"].centroid.x < x + 970 and y + 30 < r["footprint"].centroid.y < y + 970
                and r["footprint"].area > 15]
        if not pids:
            continue
        random.shuffle(pids)
        n_done = 0
        for pid in pids[: per_tile * 3]:
            if n_done >= per_tile:
                break
            c = sc[pid]["footprint"].centroid
            half = (CROP / 2 + CTX) * GSD
            bounds = (c.x - half, c.y - half, c.x + half, c.y + half)
            img, valid = read_window(bounds)
            if valid.mean() < 0.99:
                continue
            p = predict(model, img, tta=True)
            # ground mask uses the 3 cameras nearest to the tile centre (as in 2026)
            near, _ = near_building_mask(bounds, img.shape[:2], displaced=True, sc=sc, cams_at=(x + 500, y + 500), holes=True)
            lab = np.full(p.shape, 255, np.uint8)
            lab[p <= lo] = 0
            lab[ndimage.binary_dilation(p >= 0.5, iterations=4)] = 255
            lab[p >= hi] = 1
            lab[~near] = 0
            has_pv = bool((lab == 1).sum() > 100)
            if not has_pv and random.random() < 0.5:
                continue
            s = slice(CTX, CTX + CROP)
            sid = f"ps_{x}_{y}_{pid}"
            np.savez_compressed(out / "crops" / f"{sid}.npz", image=img[s, s], label=lab[s, s])
            meta.append(dict(sample_id=sid, tile=[x, y], pand_id=pid, has_pv=has_pv, frac_unknown=float((lab[s, s] == 255).mean())))
            n_done += 1
        print(json.dumps(dict(tile=[x, y], crops=n_done, total=len(meta))), flush=True)
        json.dump(meta, open(out / f"pseudo_{shard}.json", "w"))
    return out
