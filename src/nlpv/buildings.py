"""Buildings around a window: 3DBAG LoD2.2 roof planes + BAG pand missing from 3DBAG.

A "scene" is a dict pand_id -> roof:
    {ground_z_m, footprint (shapely, RD), planes: [{geometry, height_p50_m, slope_deg, azimuth_deg}],
     year, greenhouse, glass_roof[, bag_only]}
3DBAG attributes used: b3_h_maaiveld (ground), lod22_2d b3_h_50p (plane median height),
b3_hellingshoek (slope, deg), b3_azimut (downslope facing azimuth, deg clockwise from north).
"""
from __future__ import annotations

import sqlite3
from functools import lru_cache

import numpy as np
import pandas as pd
import shapely
from shapely import wkb

from . import config


@lru_cache(maxsize=1)
def _conn():
    gpkg = config.get().path("bag3d.gpkg")
    return sqlite3.connect(f"file:{gpkg}?mode=ro", uri=True, check_same_thread=False)


def _gpkg_geom(blob: bytes):
    # GeoPackage binary header: 'GP', version, flags, srs_id, envelope, then WKB
    flags = blob[3]
    env = (flags >> 1) & 0b111
    n = {0: 0, 1: 4, 2: 6, 3: 6, 4: 8}[env]
    return wkb.loads(blob[8 + 8 * n:])


def scene(bounds, margin: float = 20.0) -> dict:
    """3DBAG pand and LoD2.2 roof planes whose bbox intersects bounds (+margin)."""
    minx, miny, maxx, maxy = bounds
    q = (minx - margin, maxx + margin, miny - margin, maxy + margin)
    c = _conn()
    out = {}
    rows = c.execute(
        "select p.identificatie, p.geom, p.b3_h_maaiveld, p.oorspronkelijkbouwjaar, p.b3_kas_warenhuis, p.b3_is_glas_dak "
        "from pand p join rtree_pand_geom r on p.fid=r.id where r.maxx>? and r.minx<? and r.maxy>? and r.miny<?",
        q).fetchall()
    for pid, geom, zg, year, kas, glas in rows:
        pid = pid.replace("NL.IMBAG.Pand.", "")
        out[pid] = dict(ground_z_m=zg if zg is not None else 0.0, footprint=shapely.force_2d(_gpkg_geom(geom)), planes=[],
                        year=year, greenhouse=bool(kas), glass_roof=bool(glas))
    rows = c.execute(
        "select l.identificatie, l.geom, l.b3_h_50p, l.b3_hellingshoek, l.b3_azimut "
        "from lod22_2d l join rtree_lod22_2d_geom r on l.fid=r.id where r.maxx>? and r.minx<? and r.maxy>? and r.miny<?",
        q).fetchall()
    for pid, geom, h50, slope, az in rows:
        pid = pid.replace("NL.IMBAG.Pand.", "")
        if pid not in out or h50 is None:
            continue
        g = shapely.force_2d(_gpkg_geom(geom))
        out[pid]["planes"].append(dict(geometry=g, height_p50_m=h50, slope_deg=slope, azimuth_deg=az))
    return out


_BAG_ONLY: dict = {}


def bag_only(bounds, which: str = "bag.bag_only") -> dict:
    """BAG pand absent from 3DBAG with centroid inside bounds: pand_id -> (footprint, build_year).

    `which` names the config key of the parquet (pand_id, build_year, geometry_wkb, centroid_x/y, tile_x/y)."""
    if which not in _BAG_ONLY:
        p = config.get().path(which)
        if not p.exists():
            _BAG_ONLY[which] = {}
        else:
            d = pd.read_parquet(p)
            _BAG_ONLY[which] = {k: g for k, g in d.groupby(["tile_x", "tile_y"])}
    groups = _BAG_ONLY[which]
    out = {}
    x0, y0 = int(bounds[0] // 1000 * 1000), int(bounds[1] // 1000 * 1000)
    for tx in range(x0, int(bounds[2]) + 1, 1000):
        for ty in range(y0, int(bounds[3]) + 1, 1000):
            g = groups.get((tx, ty))
            if g is None:
                continue
            sel = g[(g.centroid_x >= bounds[0]) & (g.centroid_x < bounds[2]) & (g.centroid_y >= bounds[1]) & (g.centroid_y < bounds[3])]
            for r in sel.itertuples():
                try:
                    out[r.pand_id] = (wkb.loads(r.geometry_wkb), r.build_year)
                except Exception:  # noqa: BLE001 - skip broken geometry
                    pass
    return out


def add_bag_only(sc: dict, bounds, which: str = "bag.bag_only", flag: bool = True) -> dict:
    """Insert footprint-only buildings (no roof planes) at the median ground height of the scene."""
    extra = bag_only(bounds, which)
    if extra:
        zg = float(np.median([r["ground_z_m"] for r in sc.values()])) if sc else 0.0
        for pid, (geom, year) in extra.items():
            if pid not in sc:
                sc[pid] = dict(footprint=shapely.force_2d(geom), planes=[], ground_z_m=zg, year=year,
                               greenhouse=False, glass_roof=False, **({"bag_only": True} if flag else {}))
    return sc
