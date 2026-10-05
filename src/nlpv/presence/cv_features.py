"""Out-of-fold per-BAG features for the expert-labelled buildings (presence classifier + area CV).

Same code path as the national pass (bulk tiles, 3DBAG scene, candidate cameras, lean selection,
owner_stats), except that each building gets its own window (`bag_window`) and lean scores are
pooled at full resolution. A building missing from 3DBAG is inserted with its BAG footprint.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import shape

from ..buildings import scene
from ..evaluate.folds import fold_of
from ..imagery import read_window
from ..ownership import bag_window, footprint_map, owner_stats, window_ownership

KINDS = ("local2026", "national2026")


def bag_features(model, pid, x, y, tta=False, footprint=None):
    """Features for one BAG (pand_id) near (x, y), or None (no window / not in 3DBAG and no footprint)."""
    from ..seg.predict import predict
    sc0 = scene((x - 1, y - 1, x + 1, y + 1), margin=0)
    injected = pid not in sc0
    if injected and footprint is None:
        return None
    fp_geom = footprint if injected else sc0[pid]["footprint"]
    bounds = bag_window(fp_geom)
    img, valid = read_window(bounds)
    if valid.mean() < 0.5:
        return None
    sc = scene(bounds, margin=10)
    if injected:
        zg = min([r["ground_z_m"] for r in sc.values()] or [0.0])
        sc[pid] = dict(footprint=fp_geom, planes=[], ground_z_m=zg, year=None, greenhouse=False, glass_roof=False)
    ids = list(sc.keys())
    k = ids.index(pid) + 1
    prob = np.round(predict(model, img, tta=tta) * 255).astype(np.uint8)
    prob[~valid] = 0
    own = window_ownership(sc, ids, bounds, img)
    fpm = footprint_map(sc, ids, bounds, img.shape[:2])
    feats = owner_stats(prob, [own["cs"]] + own["maps"], fpm, len(ids) + 1, tags=["cs", "c0", "c1", "c2"])
    f = dict(pand_id=pid, valid_frac=float(valid.mean()), not_in_3dbag=injected)
    for name, arr in feats.items():
        f[name] = float(arr[k])
    lean = own["lean"]
    f["lean_c0"], f["lean_c1"] = float(lean[k - 1, 0]), float(lean[k - 1, 1])
    f["lean_diff"] = float(lean[k - 1, 0] - lean[k - 1, 1])
    r = sc[pid]
    f["footprint_m2"] = float(r["footprint"].area)
    f["has_lod22"] = bool(r["planes"])
    f["n_planes"] = len(r["planes"])
    f["height_m"] = float(max([pl["height_p50_m"] for pl in r["planes"]], default=(r["ground_z_m"] or 0)) - (r["ground_z_m"] or 0))
    f["cam_dist"] = float(own["dist"][k - 1, 0])
    f["greenhouse"] = bool(r.get("greenhouse"))
    f["build_year"] = r.get("year")
    return f


def run(ckpt, train_dir, fold, out, tta=False, nfolds=5, subset=None):
    """Features for every expert building (local2026 + national2026) in spatial fold `fold`."""
    from ..seg.model import load_model
    from ..seg.train import subset_ids
    model = load_model(ckpt, channels_last=False)
    meta = json.load(open(Path(train_dir) / "human.json"))
    keep = subset_ids(meta, subset)
    meta = [m for m in meta if m["kind"] in KINDS and m["sample_id"] in keep and fold_of(m, nfolds) == fold]
    rows = []
    for m in meta:
        fp = shape(m["footprint"])
        c = fp.centroid
        pid = str(m["pand_id"]).zfill(16)
        f = bag_features(model, pid, c.x, c.y, tta=tta, footprint=fp)
        if f is None:
            f = dict(pand_id=pid, missing=True)
        f.update(sample_id=m["sample_id"], truth=bool(m["truth"]), dense=bool(m["dense"]), fold=fold)
        rows.append(f)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("done", len(rows), sum(1 for r in rows if r.get("missing")), flush=True)
    return out
