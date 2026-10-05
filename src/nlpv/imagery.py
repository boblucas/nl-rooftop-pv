"""Reading the 8 cm RGB orthomosaic (local 1 km GeoTIFF mirror) and PDOK WMS context imagery."""
from __future__ import annotations

import io
import math
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config
from .raster import GSD


@lru_cache(maxsize=1)
def _ortho():
    cfg = config.get()
    return cfg.path("imagery.dir"), cfg["imagery.tile_name"]


def tile_path(x: int, y: int) -> Path:
    root, pattern = _ortho()
    return root / pattern.format(x=int(x), y=int(y), year=config.get().year)


def read_window(bounds):
    """RGB window (uint8 H x W x 3) at 8 cm from local 1 km tiles, plus a validity mask.

    Missing tiles give zeros / invalid. Reads exactly as the 2026 production code (nearest
    decimation of the source pixel grid via rasterio out_shape)."""
    import rasterio
    from rasterio.windows import from_bounds
    minx, miny, maxx, maxy = bounds
    w = int(round((maxx - minx) / GSD)); h = int(round((maxy - miny) / GSD))
    out = np.zeros((h, w, 3), np.uint8)
    valid = np.zeros((h, w), bool)
    for tx in range(int(math.floor(minx / 1000)) * 1000, int(math.ceil(maxx / 1000)) * 1000, 1000):
        for ty in range(int(math.floor(miny / 1000)) * 1000, int(math.ceil(maxy / 1000)) * 1000, 1000):
            p = tile_path(tx, ty)
            if not p.exists():
                continue
            l, b, r, t = max(minx, tx), max(miny, ty), min(maxx, tx + 1000), min(maxy, ty + 1000)
            if l >= r or b >= t:
                continue
            c0 = int(round((l - minx) / GSD)); c1 = int(round((r - minx) / GSD))
            r0 = int(round((maxy - t) / GSD)); r1 = int(round((maxy - b) / GSD))
            with rasterio.open(p) as ds:
                win = from_bounds(l, b, r, t, ds.transform).round_offsets().round_lengths()
                a = ds.read((1, 2, 3), window=win, out_shape=(3, r1 - r0, c1 - c0))
            out[r0:r1, c0:c1] = np.moveaxis(a, 0, 2)
            valid[r0:r1, c0:c1] = True
    return out, valid


# ----------------------------------------------------------------------------- PDOK WMS

_tls = threading.local()


def _session():
    import requests
    s = getattr(_tls, "session", None)
    if s is None:
        s = _tls.session = requests.Session()
    return s


def wms_fetch(bounds, layer: str, res_m: float = GSD, url: str | None = None, step: int = 2500) -> np.ndarray:
    """RGB image of `bounds` from the PDOK luchtfoto WMS (JPEG, so not bit-identical to the tiles)."""
    from PIL import Image
    url = url or config.get()["imagery.wms_url"]
    width = int(round((bounds[2] - bounds[0]) / res_m)); height = int(round((bounds[3] - bounds[1]) / res_m))
    out = np.zeros((height, width, 3), np.uint8)
    for r0 in range(0, height, step):
        for c0 in range(0, width, step):
            r1, c1 = min(height, r0 + step), min(width, c0 + step)
            sb = (bounds[0] + c0 * res_m, bounds[3] - r1 * res_m, bounds[0] + c1 * res_m, bounds[3] - r0 * res_m)
            params = dict(service="WMS", version="1.3.0", request="GetMap", layers=layer, styles="", crs="EPSG:28992",
                          bbox=",".join(map(str, sb)), width=c1 - c0, height=r1 - r0, format="image/jpeg")
            msg = ""
            for attempt in range(6):
                try:
                    resp = _session().get(url, params=params, timeout=120)
                    if resp.ok and resp.headers.get("content-type", "").startswith("image"):
                        out[r0:r1, c0:c1] = np.asarray(Image.open(io.BytesIO(resp.content)).convert("RGB"))
                        break
                    msg = f"HTTP {resp.status_code}"
                except Exception as exc:  # noqa: BLE001 - network retry
                    msg = repr(exc)
                time.sleep(2 * (attempt + 1))
            else:
                raise RuntimeError(f"WMS {layer} {sb}: {msg}")
    return out
