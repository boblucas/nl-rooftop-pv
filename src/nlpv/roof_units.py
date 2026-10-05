"""Roof units: connected groups of BAG pand whose footprints are within 0.2 m of each other.

A unit approximates the physically connected building (terraced row, city block, a hall split over
several pand). Per-BAG PV stays the primary output; units are an extra grouping for aggregation.
Output columns: pand_id, unit_id (smallest pand_id in the unit), unit_n_pand, unit_footprint_m2.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def units_from_geometries(pand_ids, geoms, footprint_m2, dist=0.2, chunk=500_000) -> pd.DataFrame:
    d = pd.DataFrame(dict(pand_id=pand_ids, footprint_m2=footprint_m2))
    geoms = shapely.make_valid(np.asarray(geoms))
    tree = shapely.STRtree(geoms)
    rows, cols = [], []
    for s in range(0, len(geoms), chunk):
        i, j = tree.query(geoms[s:s + chunk], predicate="dwithin", distance=dist)
        i = i + s
        keep = i < j
        rows.append(i[keep].astype(np.int32)); cols.append(j[keep].astype(np.int32))
    r = np.concatenate(rows) if rows else np.zeros(0, np.int32)
    c = np.concatenate(cols) if cols else np.zeros(0, np.int32)
    n = len(d)
    g = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    d["comp"] = lab
    grp = d.groupby("comp")
    d["unit_id"] = grp.pand_id.transform("min")
    d["unit_n_pand"] = grp.pand_id.transform("size").astype(np.int32)
    d["unit_footprint_m2"] = grp.footprint_m2.transform("sum")
    return d[["pand_id", "unit_id", "unit_n_pand", "unit_footprint_m2"]]


def build(bag_pand_parquet, out, dist=0.2):
    t0 = time.time()
    d = pq.read_table(bag_pand_parquet, columns=["pand_id", "geometry_wkb", "footprint_m2"]).to_pandas()
    d["pand_id"] = d.pand_id.str.zfill(16)
    d = d.drop_duplicates("pand_id").reset_index(drop=True)
    geoms = shapely.from_wkb(d.geometry_wkb.values)
    u = units_from_geometries(d.pand_id.values, geoms, d.footprint_m2.values, dist=dist)
    u.to_parquet(out, index=False)
    sz = u.drop_duplicates("unit_id").unit_n_pand
    print(f"units {len(sz)} for {len(u)} pand; singletons {int((sz == 1).sum())}; pand in units >= 2: {(u.unit_n_pand >= 2).mean():.3f}; "
          f"size p50/p90/p99/max {int(sz.quantile(.5))}/{int(sz.quantile(.9))}/{int(sz.quantile(.99))}/{int(sz.max())}; "
          f"{round(time.time() - t0)} s", flush=True)
    return out
