"""8 cm orthomosaics of earlier spring flights (Beeldmateriaal Nederland), read in place.

Indexes (GeoJSON, one feature per 1 km GeoTIFF with its URL and bounds) on the Beeldmateriaal portal:
  2021-2024  BM_HRL<year>O_TIF.json        RGB, JPEG-compressed, 256 px internal tiles, native 8 cm
  2025       BM_HRL2025O_RGB_TIF.json      same (a few uncompressed RGB tiles; JPEG preferred)
  2026       the local 5 cm mirror of the national pass (imagery.dir), read like the training images
Files are read with HTTP range requests (GDAL /vsicurl), so only the needed 200 m blocks are fetched
(about 0.2 s per block; nothing like the ~8 TB of the five full mosaics is stored).
2021-2024 file names give the upper-left corner of the tile; bounds are taken from the index geometry.
Pixels outside every tile, or pure white / black fill (no imagery), are marked 2 in the validity mask.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .. import config
from ..raster import GSD

for _k, _v in dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MULTIRANGE="YES",
                   GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2",
                   GDAL_CACHEMAX="256").items():
    os.environ.setdefault(_k, _v)

_INDEX: dict = {}


def index_url(year: int) -> str:
    cfg = config.get()
    over = cfg.get("history.index_url_by_year") or {}
    return str(over.get(year) or over.get(str(year)) or cfg["history.index_url"]).format(year=year)


def index_path(year: int) -> Path:
    return config.get().path("history.index_dir") / f"ortho_index_{year}.json"


def download_indexes(years):
    from ..sources.download import portal_index
    for y in years:
        p = index_path(int(y))
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            portal_index(index_url(int(y)), p)
        print(y, p, flush=True)


def year_index(year) -> dict:
    """(x, y) lower-left corner of the 1 km tile -> source path (/vsicurl URL, or local file for the national year)."""
    year = int(year)
    if year not in _INDEX:
        cfg = config.get()
        idx = {}
        if year == cfg.year:
            root, pattern = cfg.path("imagery.dir"), cfg["imagery.tile_name"]
            for x, y in json.load(open(cfg.path("national.tiles"))):
                p = root / pattern.format(x=int(x), y=int(y), year=year)
                if p.exists():
                    idx[(int(x), int(y))] = str(p)
        else:
            for f in json.load(open(index_path(year)))["features"]:
                u = f["properties"]["file"]
                if not u.endswith(".tif"):
                    continue
                xs = [c[0] for c in f["geometry"]["coordinates"][0]]
                ys = [c[1] for c in f["geometry"]["coordinates"][0]]
                k = (int(round(min(xs))), int(round(min(ys))))
                if k not in idx or ("JPEG" in u and "JPEG" not in idx[k]) or ("RGB_" in u and "rgb_" in idx[k]):
                    idx[k] = u
            idx = {k: "/vsicurl/" + u for k, u in idx.items()}
        _INDEX[year] = idx
    return _INDEX[year]


def read_block(bounds, year):
    """RGB (h, w, 3) and validity (h, w: 0 no tile, 1 imagery, 2 white/black fill) on the 8 cm grid.

    Identical to imagery.read_window for the national year (verified bit-exact, including across tile edges)."""
    import rasterio
    from rasterio.windows import from_bounds
    l, b, r, t = bounds
    w, h = int(round((r - l) / GSD)), int(round((t - b) / GSD))
    img = np.zeros((h, w, 3), np.uint8)
    val = np.zeros((h, w), np.uint8)
    idx = year_index(year)
    for tx in range(int(l // 1000) * 1000, int(np.ceil(r / 1000)) * 1000, 1000):
        for ty in range(int(b // 1000) * 1000, int(np.ceil(t / 1000)) * 1000, 1000):
            src = idx.get((tx, ty))
            il, ib, ir, it = max(l, tx), max(b, ty), min(r, tx + 1000), min(t, ty + 1000)
            if src is None or il >= ir or ib >= it:
                continue
            dc0, dc1 = int(round((il - l) / GSD)), int(round((ir - l) / GSD))
            dr0, dr1 = int(round((t - it) / GSD)), int(round((t - ib) / GSD))
            with rasterio.open(src) as s:
                win = from_bounds(il, ib, ir, it, s.transform).round_offsets().round_lengths()
                a = s.read((1, 2, 3), window=win, out_shape=(3, dr1 - dr0, dc1 - dc0)).transpose(1, 2, 0)
            img[dr0:dr1, dc0:dc1] = a
            fill = (a.min(axis=2) >= 250) | (a.max(axis=2) <= 3)
            val[dr0:dr1, dc0:dc1] = np.where(fill, 2, 1)
    return img, val
