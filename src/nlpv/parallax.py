"""Relief displacement of roofs in the orthomosaic ("lean").

The orthomosaic is rectified to the terrain, so a roof point at height h above ground, imaged from
camera centre C, appears displaced away from the nadir point by
    D = (z_roof - z_ground) / (C_z - z_roof) * (R_xy - C_xy).
Which exposure contributed a mosaic pixel is not published. Candidates per building are the
nearest exposure (c0), the nearest exposure on the other side of the flight-strip axis (c1) and
the next exposure on c0's strip (c2); ownership picks c0 or c1 per building by `lean_scores`
(ownership/features.py).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import config


@lru_cache(maxsize=1)
def cameras():
    d = pd.read_parquet(config.get().path("cameras.parquet"))
    d = d.dropna(subset=["X", "Y", "Z"]).reset_index(drop=True)
    tree = cKDTree(d[["X", "Y"]].to_numpy())
    return d, tree


def nearest_cameras(x, y, k=1):
    d, tree = cameras()
    dist, idx = tree.query([x, y], k=k)
    return d.iloc[np.atleast_1d(idx)]


def displacement(x, y, z_roof, z_ground, cam_x, cam_y, cam_z):
    """Horizontal displacement (dx, dy) in metres of a roof point at (x, y, z_roof)."""
    f = (z_roof - z_ground) / max(1.0, cam_z - z_roof)
    return f * (x - cam_x), f * (y - cam_y)


def candidate_cameras(xs, ys, k_search=60, max_dist=1500.0, cams=None):
    """Per point: indices of [nearest, nearest across the strip axis, 2nd nearest same strip].

    Mosaic seamlines usually pick the nearest exposure, but buildings far from a strip axis may
    come from the adjacent strip, whose lean is roughly opposite. Returns (idx[n,3], dist[n,3]);
    dist = inf where no candidate lies within max_dist.
    """
    d, tree = cams if cams is not None else cameras()
    P = np.column_stack([np.atleast_1d(xs), np.atleast_1d(ys)]).astype(float)
    k_search = min(k_search, len(d))
    dist, idx = tree.query(P, k=k_search)
    dist = dist.reshape(len(P), -1); idx = idx.reshape(len(P), -1)
    X = d.X.to_numpy(); Y = d.Y.to_numpy()
    out_i = np.zeros((len(P), 3), np.int64)
    out_d = np.full((len(P), 3), np.inf)
    for n in range(len(P)):
        i0 = idx[n, 0]
        # along-track axis = principal axis of the exposures within 350 m of the nearest exposure
        nb = tree.query_ball_point([X[i0], Y[i0]], 350.0)
        if len(nb) < 3:
            nb = list(idx[n, :3])
        Q = np.column_stack([X[nb], Y[nb]])
        Q = Q - Q.mean(0)
        w, v = np.linalg.eigh(Q.T @ Q)
        ax, ay = v[:, -1]
        ux, uy = -ay, ax  # across-track unit vector
        s0 = (P[n, 0] - X[i0]) * ux + (P[n, 1] - Y[i0]) * uy
        out_i[n, 0] = i0; out_d[n, 0] = dist[n, 0]
        same = None; opp = None
        for j in range(1, k_search):
            ij = idx[n, j]
            s = (P[n, 0] - X[ij]) * ux + (P[n, 1] - Y[ij]) * uy
            if np.sign(s) != np.sign(s0) and abs(s - s0) > 150 and opp is None:
                opp = j
            elif same is None and abs(s - s0) < 150:
                same = j
            if opp is not None and same is not None:
                break
        for col, j in ((1, opp), (2, same)):
            if j is not None and dist[n, j] < max_dist:
                out_i[n, col] = idx[n, j]; out_d[n, col] = dist[n, j]
            else:
                out_i[n, col] = i0; out_d[n, col] = dist[n, 0]
    out_d[out_d > max_dist] = np.inf
    return out_i, out_d
