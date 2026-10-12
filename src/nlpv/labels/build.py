"""Rebuild the training rasters from the vector label release + public imagery.

    labels/samples.parquet + label_polygons.parquet + target_regions.parquet
      -> <train_dir>/human.json, <train_dir>/human/<sample_id>.npz (image, label, region)

Labels are burnt in the order not_pv, not_pv_edge_ring (optional), pv on an all-unknown (255)
raster, with the GDAL pixel-centre rule; the polygons follow pixel edges, so this is exact.
Images: 2026 samples are read from the local orthomosaic tiles exactly like the national pass
(bit-identical to the training images of the 2026 models); 2023 samples are fetched from the PDOK
2023_orthoHR WMS at their source resolution and resized bicubic to 8 cm (mean |diff| ~0.2 grey
levels against the original exports, JPEG re-encoding).
"""
from __future__ import annotations

import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import wkb
from shapely.geometry import mapping

from ..raster import GSD, rasterize_exact

_CTX: dict = {}


def load_release(labels_dir, ground=True):
    """Samples, label polygons and target regions of the release; the ground-PV windows are appended when
    their files are present (ground_*.parquet, see labels/schema.py)."""
    import geopandas as gpd
    d = Path(labels_dir)
    S = gpd.read_parquet(d / "samples.parquet")
    P = gpd.read_parquet(d / "label_polygons.parquet")
    R = gpd.read_parquet(d / "target_regions.parquet")
    if ground and (d / "ground_samples.parquet").exists():
        S = pd.concat([S, gpd.read_parquet(d / "ground_samples.parquet")], ignore_index=True)
        P = pd.concat([P, gpd.read_parquet(d / "ground_label_polygons.parquet")], ignore_index=True)
        R = pd.concat([R, gpd.read_parquet(d / "ground_target_regions.parquet")], ignore_index=True)
    return S, P, R


def rasterize_sample(row, polys: dict, region, edge_rings=True):
    """(label uint8, region bool) for one sample row; polys: cls -> geometry."""
    b = (row["minx"], row["miny"], row["maxx"], row["maxy"])
    h, w = int(row["height_px"]), int(row["width_px"])
    lab = np.full((h, w), 255, np.uint8)
    for cls in ("not_pv", "not_pv_edge_ring") if edge_rings else ("not_pv",):
        if polys.get(cls) is not None:
            rasterize_exact([polys[cls]], b, GSD, out=lab, value=0)
    if polys.get("pv") is not None:
        rasterize_exact([polys["pv"]], b, GSD, out=lab, value=1)
    reg = rasterize_exact([region], b, GSD).astype(bool) if region is not None else np.zeros((h, w), bool)
    assert lab.shape == (h, w) and reg.shape == (h, w)
    return lab, reg


def sample_image(row):
    """(image uint8 HxWx3, valid bool HxW) for one sample from public imagery."""
    b = (row["minx"], row["miny"], row["maxx"], row["maxy"])
    if row["image_source"] == "ortho_2026_tiles":
        from ..imagery import read_window
        return read_window(b)
    if row["image_source"] == "pdok_wms_2023":
        from PIL import Image
        from ..imagery import wms_fetch
        px = int(row["image_source_px"])
        a = wms_fetch(b, row["image_layer"], res_m=(b[2] - b[0]) / px)
        if px != int(row["width_px"]):
            a = np.asarray(Image.fromarray(a).resize((int(row["width_px"]), int(row["height_px"])), Image.BICUBIC))
        return a, np.ones(a.shape[:2], bool)
    raise ValueError(row["image_source"])


def meta_entry(row) -> dict:
    fp = wkb.loads(row["footprint_wkb"]) if isinstance(row.get("footprint_wkb"), (bytes, bytearray)) else None
    return dict(sample_id=row["sample_id"], pand_id=row["pand_id"], kind=row["kind"], source_round=row["source_round"],
                subset=row["subset"], truth=bool(row["truth"]), dense=bool(row["dense"]), trusted=bool(row["trusted_outline"]),
                stratum=row.get("stratum") or "", size=int(row["width_px"]),
                bounds=[float(row["minx"]), float(row["miny"]), float(row["maxx"]), float(row["maxy"])],
                footprint=mapping(fp) if fp is not None else None)


def _work(sid):
    row, polys, region = _CTX["rows"][sid], _CTX["polys"].get(sid, {}), _CTX["regions"].get(sid)
    out = Path(_CTX["out"]) / "human" / f"{sid}.npz"
    if out.exists():
        return sid, "exists"
    lab, reg = rasterize_sample(row, polys, region, _CTX["edge_rings"])
    if _CTX["images"]:
        img, valid = sample_image(row)
        lab[~valid] = 255
    else:
        img = np.zeros(lab.shape + (3,), np.uint8)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, image=img, label=lab, region=reg)
    tmp.replace(out)
    return sid, "ok"


def build(labels_dir, out_dir, edge_rings=True, images=True, kinds=None, sample_ids=None, workers=4):
    S, P, R = load_release(labels_dir)
    S = S[S.subset != "test"]          # held-out test windows never enter a training directory
    if kinds:
        S = S[S.kind.isin(kinds)]
    if sample_ids is not None:
        S = S[S.sample_id.isin(set(sample_ids))]
    out = Path(out_dir)
    (out / "human").mkdir(parents=True, exist_ok=True)
    rows = {r["sample_id"]: r for r in S.drop(columns="geometry").to_dict("records")}
    polys: dict = {}
    for r in P.itertuples():
        polys.setdefault(r.sample_id, {})[r.cls] = r.geometry
    regions = dict(zip(R.sample_id, R.geometry))
    _CTX.update(rows=rows, polys=polys, regions=regions, out=str(out), edge_rings=edge_rings, images=images)
    ids = list(rows)
    if workers <= 1:
        res = [_work(s) for s in ids]
    else:
        with get_context("fork").Pool(workers) as p:   # fork: workers inherit the decoded label tables
            res = p.map(_work, ids, chunksize=4)
    meta_path = out / "human.json"
    meta = {m["sample_id"]: m for m in json.load(open(meta_path))} if meta_path.exists() else {}
    meta.update({sid: meta_entry(rows[sid]) for sid in ids})
    json.dump(list(meta.values()), open(meta_path, "w"))
    counts = pd.Series([r[1] for r in res]).value_counts().to_dict()
    print(f"human samples: {counts}; human.json: {len(meta)} entries", flush=True)
    return out
