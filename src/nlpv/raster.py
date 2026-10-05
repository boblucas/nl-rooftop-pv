"""Polygon rasterisation on the 8 cm grid.

`fill` (OpenCV, 1/16-pixel vertex precision) is what the national pass uses for roof/owner maps.
`rasterize_exact` (GDAL pixel-centre rule) is used for the label vectors, whose polygons follow
pixel edges exactly, so vector -> raster -> vector round trips are lossless.
"""
from __future__ import annotations

import cv2
import numpy as np

GSD = 0.08            # metres per pixel of the 2026 orthomosaic and of all models
PIX = GSD * GSD       # m² per pixel


def _pix(coords, bounds, gsd):
    c = np.asarray(coords, dtype=np.float64)[:, :2]
    xy = np.stack([(c[:, 0] - bounds[0]) / gsd, (bounds[3] - c[:, 1]) / gsd], 1)
    return np.round(xy * 16).astype(np.int32)


def polygons(geom):
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon" and not g.is_empty]


def fill(arr: np.ndarray, geom, bounds, gsd: float, value, holes: bool = True):
    """Fill a shapely (Multi)Polygon into arr in place (bounds = minx, miny, maxx, maxy of arr)."""
    for p in polygons(geom):
        cv2.fillPoly(arr, [_pix(p.exterior.coords, bounds, gsd)], value, lineType=cv2.LINE_8, shift=4)
        if holes:
            for h in p.interiors:
                cv2.fillPoly(arr, [_pix(h.coords, bounds, gsd)], 0, lineType=cv2.LINE_8, shift=4)
    return arr


def transform(bounds, gsd=GSD):
    from affine import Affine
    return Affine(gsd, 0.0, bounds[0], 0.0, -gsd, bounds[3])


def shape_of(bounds, gsd=GSD) -> tuple[int, int]:
    return int(round((bounds[3] - bounds[1]) / gsd)), int(round((bounds[2] - bounds[0]) / gsd))


def rasterize_exact(geoms, bounds, gsd=GSD, out=None, value=1, dtype=np.uint8):
    """Burn geometries with GDAL's pixel-centre rule (exact for pixel-edge polygons)."""
    from rasterio.features import rasterize
    h, w = shape_of(bounds, gsd)
    if out is None:
        out = np.zeros((h, w), dtype)
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if geoms:
        rasterize([(g, value) for g in geoms], out=out, transform=transform(bounds, gsd), all_touched=False)
    return out


def vectorize(mask: np.ndarray, bounds, gsd=GSD):
    """Pixel-edge polygons (shapely) of a boolean mask, in map coordinates."""
    from rasterio.features import shapes
    from shapely.geometry import shape
    m = mask.astype(np.uint8)
    out = [shape(g) for g, v in shapes(m, mask=m.astype(bool), transform=transform(bounds, gsd), connectivity=4) if v == 1]
    return out
