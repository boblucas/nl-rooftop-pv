"""National ground-PV pass: the 8 cm segmenter on every window of every 1 km tile on NL land.

Same pipeline shape as the rooftop pass (reader pool -> GPU -> writer pool, shared memory, bounded
prefetch, recycled workers), but every window that touches NL land and valid imagery is segmented
(there is no building-based need mask), and the outputs are installations:

  <x>_<y>_prob.png  core-tile probability (uint8, values < 0.2 zeroed): all PV, roofs included. The 2021-2025
                    history pass (nlpv.history) uses these maps as the 2026 reference.
  <x>_<y>.parquet   ground installations: PV (p >= 0.5) outside the building union (union.building_union),
                    grouped by closing 3 m gaps, >= 1 m2 off the union:
                    tile, inst, x, y (centroid, RD New), area_m2 (off the union), area_on_union_m2 (the part of
                    the same array on the union: rooftop PV, counted by the rooftop pipeline), p_mean,
                    dist_building_m, n_parts, polygon (WKT, simplified 0.1 m).

`inst` is the connected-component id of the grouping; the history pass groups the same way, so its
installation ids join to these rows. Resumable: tiles with a parquet are skipped.

Speed (RTX 4090 at a 200 W cap): 0.031 s per 1024 px window eager, 0.019 s with torch.compile; ~37,000
tiles take ~45 h compiled. Margin: 64 px of context at the tile edge (windows overlap another 64 px);
the rooftop pass's 48 m margin is for roof lean and not needed here.
"""
from __future__ import annotations

import collections
import json
import multiprocessing as mp
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union

from ..imagery import read_window, tile_path
from ..national import _init_worker, _shm_attach, _shm_create
from ..raster import GSD
from .union import building_union, land_mask

MARGIN = 5.12
GAP_M = 3.0
MIN_M2 = 1.0
PROB_MIN = 51


def group_installations(pv):
    """Connected components after closing gaps < GAP_M (39 px ellipse at 8 cm). Returns (n, labels)."""
    k = int(round(GAP_M / GSD / 2))
    grp = cv2.morphologyEx(pv.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
    return cv2.connectedComponents((grp | pv).astype(np.uint8), connectivity=8)


def installations(prob, union, b, tile):
    from scipy import ndimage
    pv = prob >= 128
    ground = pv & ~union
    if ground.sum() * GSD * GSD < MIN_M2:
        return []
    n, lab = group_installations(pv)
    lab_g = np.where(ground, lab, 0)
    a_off = np.bincount(lab_g.ravel(), minlength=n)
    a_on = np.bincount(np.where(pv & union, lab, 0).ravel(), minlength=n)
    psum = np.bincount(lab_g.ravel(), weights=prob.ravel().astype(np.float64), minlength=n)
    us = cv2.resize(union.astype(np.uint8), (union.shape[1] // 8, union.shape[0] // 8), interpolation=cv2.INTER_AREA) > 0
    # distance to the building union within this tile (0.64 m grid); NaN when the tile has no building
    dt = cv2.distanceTransform((~us).astype(np.uint8), cv2.DIST_L2, 5) * GSD * 8 if us.any() else np.full(us.shape, np.nan, np.float32)
    sl = ndimage.find_objects(lab_g)
    rows = []
    for c in np.nonzero(a_off[1:] * GSD * GSD >= MIN_M2)[0] + 1:
        if c - 1 >= len(sl) or sl[c - 1] is None:
            continue
        sy, sx = sl[c - 1]
        y0, x0 = sy.start, sx.start
        sub = (lab_g[sy, sx] == c).astype(np.uint8)
        ys, xs = np.nonzero(sub)
        ys, xs = ys + y0, xs + x0
        cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for ct in cs:
            if len(ct) >= 3:
                pg = Polygon([(b[0] + (x0 + px + 0.5) * GSD, b[3] - (y0 + py + 0.5) * GSD) for px, py in ct[:, 0, :]]).buffer(0)
                if not pg.is_empty:
                    polys.append(pg)
        if not polys:
            continue
        cy, cx = ys.mean(), xs.mean()
        rows.append(dict(tile=tile, inst=int(c), x=round(b[0] + cx * GSD, 2), y=round(b[3] - cy * GSD, 2),
                         area_m2=round(a_off[c] * GSD * GSD, 2), area_on_union_m2=round(a_on[c] * GSD * GSD, 2),
                         p_mean=round(psum[c] / a_off[c] / 255, 3),
                         dist_building_m=round(float(dt[min(int(cy) // 8, dt.shape[0] - 1), min(int(cx) // 8, dt.shape[1] - 1)]), 1),
                         n_parts=len(polys), polygon=unary_union(polys).simplify(0.1).wkt))
    return rows


def prepare(xy):
    """Reader: image + validity into shared memory; windows touching NL land and valid imagery."""
    from ..seg.predict import window_jobs
    x, y = xy
    bounds = (x - MARGIN, y - MARGIN, x + 1000 + MARGIN, y + 1000 + MARGIN)
    try:
        h = w = int(round((1000 + 2 * MARGIN) / GSD))
        land = land_mask(bounds, h, w)
        if not land.any():                       # sea / abroad: no imagery read
            return dict(x=x, y=y, empty=True)
        img, valid = read_window(bounds)
        vs = cv2.resize(valid.astype(np.uint8), (w // 8, h // 8), interpolation=cv2.INTER_AREA) > 0
        need = land & vs
        if not need.any():
            return dict(x=x, y=y, empty=True)
        jobs = window_jobs(need, h, w, scale=8)
        shm = _shm_create(h * w * 4)
        buf = np.ndarray((4, h, w), np.uint8, buffer=shm.buf)
        for c in range(3):
            buf[c] = img[..., c]
        buf[3] = valid
        name = shm.name
        del buf
        shm.close()
        return dict(x=x, y=y, shm=name, shape=(h, w), jobs=jobs)
    except Exception as exc:  # noqa: BLE001 - logged, tile retried on resume
        return dict(x=x, y=y, error=repr(exc))


def postprocess(job):
    """Writer: building union on the core tile, installations, probability PNG."""
    x, y, out = job["x"], job["y"], Path(job["out"])
    t0 = time.time()
    h, w = job["shape"]
    pshm = _shm_attach(job["shm_prob"])
    prob = np.ndarray((h, w), np.uint8, buffer=pshm.buf).copy()
    pshm.close(); pshm.unlink()
    rshm = _shm_attach(job["shm_img"])
    rshm.close(); rshm.unlink()
    m = int(round(MARGIN / GSD))
    core = prob[m:h - m, m:w - m].copy()
    b = (x, y, x + 1000, y + 1000)
    rows = []
    if (core >= 128).sum() * GSD * GSD >= MIN_M2:
        rows = installations(core, building_union(b, *core.shape), b, f"{x}_{y}")
    core[core < PROB_MIN] = 0
    Image.fromarray(core).save(out / f"{x}_{y}_prob.png", compress_level=1)
    pd.DataFrame(rows).to_parquet(out / f"{x}_{y}.parquet", index=False)
    return dict(tile=f"{x}_{y}", n=len(rows), m2=round(sum(r["area_m2"] for r in rows), 1), t_post=round(time.time() - t0, 1))


def run(ckpt, tiles, out, readers=6, writers=8, batch=12, compile_model=True):
    import torch
    from ..seg.model import load_model
    from ..seg.predict import segment_planar
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = [tuple(t) for t in tiles]
    tiles = [t for t in tiles if not (out / f"{t[0]}_{t[1]}.parquet").exists() and tile_path(*t).exists()]
    print("tiles to do", len(tiles), flush=True)
    model = load_model(ckpt, compile_model=compile_model)
    ctx = mp.get_context("forkserver")
    log = open(out / "progress.jsonl", "a")
    t_start, n_done = time.time(), 0
    with ctx.Pool(readers, initializer=_init_worker, maxtasksperchild=200) as rpool, \
            ctx.Pool(writers, initializer=_init_worker, maxtasksperchild=100) as wpool:
        pending = collections.deque()
        todo = collections.deque(tiles)
        inflight = collections.deque()
        while todo or inflight:
            while todo and len(inflight) < 2 * readers:   # bounded prefetch (~0.75 GB shm per tile)
                inflight.append(rpool.apply_async(prepare, (todo.popleft(),)))
            job = inflight.popleft().get()
            if job.get("empty") or job.get("error"):
                if job.get("error"):
                    log.write(json.dumps(dict(tile=f"{job['x']}_{job['y']}", error=job["error"])) + "\n")
                else:
                    pd.DataFrame([]).to_parquet(out / f"{job['x']}_{job['y']}.parquet")
                continue
            t0 = time.time()
            h, w = job["shape"]
            rshm = _shm_attach(job["shm"])
            planar = np.ndarray((4, h, w), np.uint8, buffer=rshm.buf)
            prob_t = segment_planar(model, planar, job["jobs"], batch=batch)
            wshm = _shm_create(h * w)
            warr = np.ndarray((h, w), np.uint8, buffer=wshm.buf)
            warr[:] = prob_t.cpu().numpy()
            wname = wshm.name
            del warr, planar, prob_t
            wshm.close(); rshm.close()
            t_seg = time.time() - t0
            pending.append(wpool.apply_async(postprocess, (dict(x=job["x"], y=job["y"], shm_prob=wname, shm_img=job["shm"],
                                                                  shape=(h, w), out=str(out)),)))
            log.write(json.dumps(dict(seg_windows=len(job["jobs"]), t_seg=round(t_seg, 1))) + "\n")
            del job
            while len(pending) > writers * 2:
                r = pending.popleft().get()
                n_done += 1
                log.write(json.dumps(dict(r, rate_tiles_h=round(n_done / (time.time() - t_start) * 3600, 1))) + "\n"); log.flush()
        for p in pending:
            r = p.get()
            n_done += 1
            log.write(json.dumps(dict(r, rate_tiles_h=round(n_done / (time.time() - t_start) * 3600, 1))) + "\n"); log.flush()
    torch.cuda.empty_cache()
    print("done", n_done, flush=True)


def collect(run_dir, out):
    """All per-tile installation parquets -> one table (empty tiles skipped)."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    fs = [e.path for e in os.scandir(run_dir) if e.name.endswith(".parquet") and "_" in e.name and e.stat().st_size > 1000]
    with ThreadPoolExecutor(32) as ex:
        parts = [p for p in ex.map(pd.read_parquet, fs) if len(p)]
    d = pd.concat(parts, ignore_index=True)
    d.to_parquet(out, index=False)
    print(f"{len(d):,} ground installations, {d.area_m2.sum() / 1e6:.2f} km2 -> {out}", flush=True)
    return d
