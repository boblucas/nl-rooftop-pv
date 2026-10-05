"""AHN 0.5 m DSM window reader: AHN6 1 km tiles where present, else AHN5 kaartbladen (RD / NAP).

Directory layout under `ahn.dir`: ahn5_dsm/<year>_R_<sheet>.TIF and ahn6_dsm/AHN6_<year>_R_<x>_<y>.TIF
(the names of the official downloads). `build_index` writes a JSON index (opening ~15k files once).
"""
from __future__ import annotations

import glob
import json
import os
import re
from functools import lru_cache

import numpy as np

from .. import config


def build_index(root=None, out=None) -> dict:
    import rasterio
    cfg = config.get()
    root = root or cfg.path("ahn.dir")
    out = out or cfg.path("ahn.index")
    idx = {}
    for kind in ("ahn5_dsm", "ahn6_dsm"):
        rows = []
        for p in sorted(glob.glob(f"{root}/{kind}/*.TIF") + glob.glob(f"{root}/{kind}/*.tif")):
            m = re.search(r"_(\d{5,6})_(\d{6})\.TIF$", p, re.I)
            if m:  # AHN6 1 km tiles: lower-left corner in the name
                x, y = int(m.group(1)), int(m.group(2))
                rows.append([p, x, y, x + 1000, y + 1000])
                continue
            try:
                with rasterio.open(p) as d:
                    b = d.bounds
                rows.append([p, b.left, b.bottom, b.right, b.top])
            except Exception:  # noqa: BLE001 - skip unreadable files
                pass
        idx[kind] = rows
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(idx, open(out, "w"))
    return idx


@lru_cache(maxsize=1)
def index() -> dict:
    p = config.get().path("ahn.index")
    if not p.exists():
        return build_index()
    return json.load(open(p))


@lru_cache(maxsize=1)
def year_index():
    """(AHN6 (x, y) -> path, AHN5 [(path, l, b, r, t, year)])"""
    idx = index()
    a6 = {(int(r[1]), int(r[2])): r[0] for r in idx.get("ahn6_dsm", [])}
    a5 = []
    for r in idx.get("ahn5_dsm", []):
        m = re.search(r"(\d{4})_R_", os.path.basename(r[0]))
        a5.append((r[0], r[1], r[2], r[3], r[4], int(m.group(1)) if m else 0))
    return a6, a5


def _files(kind, bounds):
    return [r for r in index().get(kind, []) if r[1] < bounds[2] and r[3] > bounds[0] and r[2] < bounds[3] and r[4] > bounds[1]]


def read(bounds, res=0.5):
    """DSM mosaic over bounds (float32, NaN = nodata) and the source per cell (5 / 6 / 0)."""
    import rasterio
    from rasterio.windows import from_bounds
    minx, miny, maxx, maxy = bounds
    W = int(round((maxx - minx) / res)); H = int(round((maxy - miny) / res))
    out = np.full((H, W), np.nan, np.float32)
    src = np.zeros((H, W), np.uint8)
    for tag, kind in ((5, "ahn5_dsm"), (6, "ahn6_dsm")):
        for p, l, b, r, t in _files(kind, bounds):
            with rasterio.open(p) as d:
                win = from_bounds(minx, miny, maxx, maxy, d.transform)
                nod = d.nodata if d.nodata is not None else -9999
                a = d.read(1, window=win, boundless=True, fill_value=nod, out_shape=(H, W)).astype(np.float32)
            ok = (a != nod) & np.isfinite(a) & (a > -100)
            out[ok] = a[ok]  # AHN6 (later loop) overwrites AHN5
            src[ok] = tag
    return out, src


def year_map(bounds, src, res=0.5):
    """Acquisition year per cell (AHN6 tiles: `ahn.ahn6_year`; AHN5 sheets: year in the file name)."""
    a6, a5 = year_index()
    yr = np.zeros(src.shape, np.int16)
    yr[src == 6] = int(config.get().get("ahn.ahn6_year", 2025))
    minx, miny, maxx, maxy = bounds
    if (src == 5).any():
        for p, l, b, r, t, y in a5:
            if l < maxx and r > minx and b < maxy and t > miny:
                c0 = max(0, int(round((l - minx) / res))); c1 = min(src.shape[1], int(round((r - minx) / res)))
                r0 = max(0, int(round((maxy - t) / res))); r1 = min(src.shape[0], int(round((maxy - b) / res)))
                if c1 > c0 and r1 > r0:
                    sub = yr[r0:r1, c0:c1]
                    sub[src[r0:r1, c0:c1] == 5] = y
    return yr
