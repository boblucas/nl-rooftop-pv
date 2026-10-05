"""Labelling rules that turn an expert answer into a training raster (used for new review rounds).

These are the rules that produced the 2026 national-review samples (data v6/v7) and the edge rings
of data v10:
  * ground negatives: pixels > 1.5 m from every BAG footprint and every 3DBAG roof plane displaced
    towards the 3 nearest cameras are not PV (rooftop PV cannot be there);
  * present: drawn outlines are PV (whoever owns the roof); without an outline the sample is
    presence-only (MIL over the projected roof);
  * absent: the projected roof eroded by 0.5 m is not PV, except within 0.5 m of anything drawn
    (reviewers often draw the neighbour's panels to show them);
  * edge ring (v10): unknown pixels 1-3 px around drawn arrays and inside the projected roof
    (+0.5 m) are not PV - drawn arrays are complete, so this tells the model where arrays end.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely.affinity import translate

from ..buildings import scene
from ..parallax import displacement, nearest_cameras
from ..raster import GSD, fill

RING_PX = 3


def _draw(draw, geom, bounds, gsd, holes=False):
    minx, miny, maxx, maxy = bounds
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    for poly in polys:
        if poly.geom_type != "Polygon" or poly.is_empty:
            continue
        pts = [((x - minx) / gsd, (maxy - y) / gsd) for x, y in poly.exterior.coords]
        if len(pts) >= 3:
            draw.polygon(pts, fill=1)
        if holes:
            for hole in poly.interiors:
                hp = [((x - minx) / gsd, (maxy - y) / gsd) for x, y in hole.coords]
                if len(hp) >= 3:
                    draw.polygon(hp, fill=0)


def near_building_mask(bounds, shape_hw, gsd=GSD, displaced=True, buffer_m=1.5, sc=None, cams_at=None, holes=False):
    """True within buffer_m of any footprint / roof plane (also displaced towards the 3 cameras nearest
    to cams_at, default the window centre). sc: scene to use (default: 3DBAG around bounds + 40 m).
    holes=True leaves courtyards open (pseudo-label rule); the expert-sample rule fills them."""
    sc = scene(bounds, margin=40) if sc is None else sc
    h, w = shape_hw
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    cx, cy = cams_at if cams_at is not None else ((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
    cams = nearest_cameras(cx, cy, 3) if displaced else None
    for r in sc.values():
        _draw(d, r["footprint"], bounds, gsd, holes)
        for pl in r["planes"]:
            _draw(d, pl["geometry"], bounds, gsd, holes)
            if cams is not None:
                c = pl["geometry"].centroid
                for _, cam in cams.iterrows():
                    if np.hypot(c.x - cam.X, c.y - cam.Y) > 1500:
                        continue
                    dx, dy = displacement(c.x, c.y, pl["height_p50_m"], r["ground_z_m"] or 0, cam.X, cam.Y, cam.Z)
                    _draw(d, translate(pl["geometry"], dx, dy), bounds, gsd, holes)
    m = np.array(img, bool)
    return ndimage.binary_dilation(m, iterations=int(round(buffer_m / gsd))), sc


def answer_label(bounds, shape_hw, present: bool, drawn: np.ndarray, roof_region: np.ndarray, valid: np.ndarray):
    """Label raster (0/1/255) and dense flag for one answered building (window at 8 cm)."""
    lab = np.full(shape_hw, 255, np.uint8)
    near, _ = near_building_mask(bounds, shape_hw)
    near = ndimage.binary_dilation(near | roof_region, iterations=int(round(1.5 / GSD)))
    lab[~near] = 0
    dense = False
    if not present:
        neg = ndimage.binary_erosion(roof_region, iterations=6) & ~ndimage.binary_dilation(drawn, iterations=6)
        lab[neg] = 0
        dense = True
    if drawn.any():
        lab[drawn] = 1
        dense = dense or present
    lab[~valid] = 255
    return lab, dense


def edge_ring(lab: np.ndarray, roof_region: np.ndarray, ring_px=RING_PX) -> np.ndarray:
    """Unknown pixels 1..ring_px around drawn PV that lie inside the projected roof (+0.5 m)."""
    T = lab == 1
    if not T.any():
        return np.zeros(lab.shape, bool)
    roof = ndimage.binary_dilation(roof_region, iterations=int(round(0.5 / GSD)))
    ring = ndimage.binary_dilation(T, iterations=ring_px) & ~T
    return ring & roof & (lab == 255)


def rasterize_region(geom, bounds, shape_hw):
    r = np.zeros(shape_hw, np.uint8)
    if geom is not None:
        fill(r, geom, bounds, GSD, 1, holes=False)
    return r > 0
