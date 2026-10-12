"""Building union (where PV is rooftop PV) and the NL land mask (where ground PV is searched)."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from shapely.affinity import translate
from shapely.geometry import box

from .. import config
from ..buildings import add_bag_only, scene
from ..parallax import cameras, candidate_cameras, displacement
from ..raster import GSD, fill

SCENE_MARGIN_M = 60.0     # buildings whose displaced roofs can reach into the bounds
UNION_DILATE_M = 0.5
BAG_ONLY_HEIGHT_M = 4.0   # buildings without 3DBAG roof planes: footprint as one plane at ground + 4 m


def building_union(b, h, w, gsd=GSD):
    """Bool (h, w) mask of bounds b: every BAG footprint plus its roof planes displaced for the three
    candidate cameras (c0 nearest exposure, c1 across the strip axis, c2 next on the strip), dilated 0.5 m.

    The orthomosaic leans roofs away from the camera that took them and which exposure contributed is
    unknown, so all three displacements count as roof."""
    m = SCENE_MARGIN_M
    sb = (b[0] - m, b[1] - m, b[2] + m, b[3] + m)
    sc = add_bag_only(scene(sb, margin=0), sb, "bag.bag_only")
    u = np.zeros((h, w), np.uint8)
    if not sc:
        return u > 0
    ids = list(sc)
    cams, _ = cameras()
    cents = np.array([[sc[p]["footprint"].centroid.x, sc[p]["footprint"].centroid.y] for p in ids])
    idx, dist = candidate_cameras(cents[:, 0], cents[:, 1])
    for k, pid in enumerate(ids):
        r = sc[pid]
        fill(u, r["footprint"], b, gsd, 1)
        zg = r["ground_z_m"] or 0.0
        planes = r["planes"] or [dict(geometry=r["footprint"], height_p50_m=zg + BAG_ONLY_HEIGHT_M)]
        for j in range(3):
            if not np.isfinite(dist[k, j]):
                continue
            cam = cams.iloc[idx[k, j]]
            for pl in planes:
                g = pl["geometry"]
                c = g.centroid
                dx, dy = displacement(c.x, c.y, pl["height_p50_m"], zg, cam.X, cam.Y, cam.Z)
                fill(u, translate(g, dx, dy), b, gsd, 1)
    k = 2 * int(round(UNION_DILATE_M / gsd)) + 1
    return cv2.dilate(u, np.ones((k, k), np.uint8)) > 0


def build_land(municipalities, out):
    """NL land = union of the CBS (generalised) municipal boundaries of the configured year, RD New.

    The 2026 mask from the 2025 municipalities is 35,087.7 km2. Ortho tiles cross the border and the
    coast, so the ground pass and its windows are clipped to this mask."""
    import geopandas as gpd
    import shapely
    g = gpd.read_file(municipalities).to_crs(28992)
    land = shapely.union_all(g.geometry.make_valid().values)
    gpd.GeoDataFrame(geometry=[land], crs=28992).to_parquet(out)
    print(f"NL land {land.area / 1e6:,.1f} km2 -> {out}", flush=True)
    return out


@lru_cache(maxsize=1)
def _land():
    import geopandas as gpd
    import shapely
    g = gpd.read_parquet(config.get().path("ground.land")).geometry.iloc[0]
    shapely.prepare(g)
    return g


def land_mask(bounds, h, w, scale=8):
    """NL land rasterised at 1/scale resolution."""
    m = np.zeros((h // scale, w // scale), np.uint8)
    g = _land().intersection(box(*bounds))
    if not g.is_empty:
        fill(m, g, bounds, GSD * scale, 1)
    return m > 0
