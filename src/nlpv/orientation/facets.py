"""PV facets per building: owned PV split by the 3DBAG roof plane it lies on (CPU re-postprocess).

Rebuilds the area pass's lean-selected owner map for a tile without reading imagery: each
building's camera choice comes from the lean_c0 / lean_c1 columns of the tile parquets (every pand
is a core row of exactly one tile; the 3x3 tile neighbourhood covers the window margin). A parallel
plane-index map records which roof plane each owned pixel belongs to. Only core-tile PV pixels are
stored (prob PNG), so facets are reported as shares of each building's core PV and scaled to its
owned area cs_area.

Output per tile: <out>/<x>_<y>_facets.parquet with pand_id, plane (index in the 3DBAG plane list,
-1 = footprint proxy), slope_deg, azimuth_deg (3DBAG b3_azimut: downslope facing, clockwise from
north), height_m, px, share, area_m2 (projected), area_phys_m2, flat (slope < 10 deg).
"""
from __future__ import annotations

import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..buildings import add_bag_only, scene
from ..national import MARGIN
from ..ownership import centroids, shifted
from ..parallax import cameras, candidate_cameras
from ..raster import GSD, fill

Image.MAX_IMAGE_PIXELS = None
FLAT_DEG = 10.0


def _lean(area_run, x, y):
    parts = []
    for dx in (-1000, 0, 1000):
        for dy in (-1000, 0, 1000):
            f = Path(area_run) / f"{x + dx}_{y + dy}.parquet"
            if f.exists():
                try:
                    parts.append(pd.read_parquet(f, columns=["pand_id", "lean_c0", "lean_c1", "cs_area"]))
                except Exception:  # noqa: BLE001 - empty tile parquet
                    pass
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True).drop_duplicates("pand_id").set_index("pand_id")


def tile_facets(args):
    x, y, area_run, out = args
    t0 = time.time()
    dst = Path(out) / f"{x}_{y}_facets.parquet"
    png = Path(area_run) / f"{x}_{y}_prob.png"
    if dst.exists() or not png.exists():
        return None
    lean = _lean(area_run, x, y)
    if lean is None:
        return None
    bounds = (x - MARGIN, y - MARGIN, x + 1000 + MARGIN, y + 1000 + MARGIN)
    sc = add_bag_only(scene(bounds, margin=0), bounds, "bag.bag_only")
    if not sc:
        pd.DataFrame().to_parquet(dst)
        return dict(tile=f"{x}_{y}", n=0)
    prob = np.array(Image.open(png))
    df = facets_from_prob(sc, lean, bounds, prob)
    df.to_parquet(dst, index=False)
    return dict(tile=f"{x}_{y}", n=len(df), t=round(time.time() - t0, 1))


def facets_from_prob(sc, lean, bounds, prob_core):
    """Facet rows for every building of `lean` (index pand_id, columns lean_c0, lean_c1, cs_area)."""
    ids = list(sc.keys())
    h = w = int(round((bounds[2] - bounds[0]) / GSD))
    cams, _ = cameras()
    cents = centroids(sc, ids)
    idx, dist = candidate_cameras(cents[:, 0], cents[:, 1])
    items = []
    for k, pid in enumerate(ids, 1):
        r = sc[pid]
        if r["planes"]:
            for i, pl in enumerate(r["planes"]):
                items.append((pl["height_p50_m"], k, i, pl, r["ground_z_m"] or 0.0))
        else:
            items.append(((r["ground_z_m"] or 0) + 3.0, k, -1, dict(geometry=r["footprint"]), r["ground_z_m"] or 0.0))
    items.sort(key=lambda t: t[0])
    arr = np.zeros((h, w), np.int32)
    pidx = np.zeros((h, w), np.int32)  # 1-based index into items
    for n, (z, k, i, pl, zg) in enumerate(items, 1):
        pid = ids[k - 1]
        j = 0
        if pid in lean.index:
            j = 0 if lean.at[pid, "lean_c0"] >= lean.at[pid, "lean_c1"] else 1
        cam = cams.iloc[idx[k - 1, j]] if np.isfinite(dist[k - 1, j]) else None
        g = shifted(pl["geometry"], z, zg, cam)
        fill(arr, g, bounds, GSD, k, holes=False)
        fill(pidx, g, bounds, GSD, n, holes=False)
    m = int(round(MARGIN / GSD))
    pv = np.zeros((h, w), bool)
    pv[m:m + prob_core.shape[0], m:m + prob_core.shape[1]] = prob_core >= 128
    own, pl_ = arr[pv], pidx[pv]
    keep = own > 0
    pair = own[keep].astype(np.int64) * (len(items) + 1) + pl_[keep]
    u, cnt = np.unique(pair, return_counts=True)
    rows = []
    for key, c in zip(u, cnt):
        k, n = int(key // (len(items) + 1)), int(key % (len(items) + 1))
        pid = ids[k - 1]
        if pid not in lean.index or n == 0:
            continue
        z, kk, i, pl, zg = items[n - 1]
        if kk != k:
            continue
        rows.append(dict(pand_id=pid, plane=i, slope_deg=pl.get("slope_deg"), azimuth_deg=pl.get("azimuth_deg"),
                         height_m=float(z - zg), px=int(c)))
    df = pd.DataFrame(rows)
    if len(df):
        df["share"] = df.px / df.groupby("pand_id").px.transform("sum")
        df["area_m2"] = df.share * df.pand_id.map(lean.cs_area).fillna(0)
        s = df.slope_deg.astype(float)
        sec = np.where(s.isna() | (s < FLAT_DEG), 1.0, 1.0 / np.cos(np.deg2rad(s.clip(upper=60).fillna(0))))
        df["area_phys_m2"] = df.area_m2 * sec
        df["flat"] = s.isna() | (s < FLAT_DEG)
    return df


def run(area_run, out, tiles=None, workers=6, limit=0):
    Path(out).mkdir(parents=True, exist_ok=True)
    if tiles is None:
        tiles = [tuple(int(v) for v in p.name.split("_")[:2]) for p in Path(area_run).glob("*_prob.png")]
    if limit:
        tiles = tiles[:limit]
    log = open(Path(out) / "progress.jsonl", "a")
    with get_context("forkserver").Pool(workers, maxtasksperchild=100) as p:
        for r in p.imap_unordered(tile_facets, [(x, y, str(area_run), str(out)) for x, y in tiles]):
            if r:
                log.write(json.dumps(r) + "\n"); log.flush()
