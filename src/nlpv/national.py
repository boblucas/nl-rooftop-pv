"""Pipelined national inference over 1 km tiles (one GPU, CPU reader and writer pools).

reader pool : decode tile + 48 m margin, 3DBAG scene (+ BAG-only footprints), segmentation-need mask
GPU (main)  : windowed segmentation -> uint8 probability map
writer pool : candidate-camera owner maps, lean selection, per-BAG features, outputs

Outputs per tile in --out: <x>_<y>.parquet (one row per BAG whose footprint centroid lies in the
tile) and <x>_<y>_prob.png (core tile, probabilities < 0.2 zeroed). The pass is resumable: tiles
with a parquet are skipped. Operational notes (memory, systemd, restarts): docs/REPRODUCE.md.
"""
from __future__ import annotations

import collections
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from . import config
from .buildings import add_bag_only, scene
from .imagery import read_window, tile_path
from .ownership import centroids, footprint_map, lean_scores, owner_stats, roof_items, shifted
from .parallax import cameras, candidate_cameras
from .raster import GSD, fill

MARGIN = 48.0          # m read around each 1 km tile so roofs leaning across the edge are complete
PROB_MIN = 51          # probabilities below 0.2 are not stored in the PNG
TAGS = ["cs", "c0", "c1", "c2"]


# ----------------------------------------------------------------------------- shared memory

def _shm_create(nbytes):
    from multiprocessing import resource_tracker, shared_memory
    shm = shared_memory.SharedMemory(create=True, size=nbytes)
    try:  # the consumer unlinks; keep this process's tracker from unlinking at exit
        resource_tracker.unregister(shm._name, "shared_memory")
    except Exception:  # noqa: BLE001
        pass
    return shm


def _shm_attach(name):
    from multiprocessing import resource_tracker, shared_memory
    shm = shared_memory.SharedMemory(name=name)
    try:
        resource_tracker.unregister(shm._name, "shared_memory")
    except Exception:  # noqa: BLE001
        pass
    return shm


def _shm_take(name, shape):
    """Copy a block out of shared memory and unlink it without touching the resource tracker."""
    import _posixshmem
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=name)
    try:
        from multiprocessing import resource_tracker
        resource_tracker.unregister(shm._name, "shared_memory")
    except Exception:  # noqa: BLE001
        pass
    a = np.ndarray(shape, np.uint8, buffer=shm.buf).copy()
    shm.close()
    _posixshmem.shm_unlink(shm._name)
    return a


# ----------------------------------------------------------------------------- stages

def tile_scene(x, y, bag_only_key="bag.bag_only"):
    bounds = (x - MARGIN, y - MARGIN, x + 1000 + MARGIN, y + 1000 + MARGIN)
    sc = scene(bounds, margin=0)
    sc = add_bag_only(sc, bounds, bag_only_key)
    return sc, bounds


def prepare(args):
    """Reader: image + validity into shared memory, scene, list of windows to segment."""
    from .seg.predict import window_jobs
    x, y, bag_only_key = args
    try:
        sc, bounds = tile_scene(x, y, bag_only_key)
        if not sc:
            return dict(x=x, y=y, empty=True)
        img, valid = read_window(bounds)
        h, w = img.shape[:2]
        fp = np.zeros((h, w), np.uint8)
        for r in sc.values():
            fill(fp, r["footprint"], bounds, GSD, 1)
        # "within ~4 m of a building" at 1/8 resolution selects the windows to segment
        fs = cv2.resize(fp, (w // 8, h // 8), interpolation=cv2.INTER_AREA) > 0
        vs = cv2.resize(valid.astype(np.uint8), (w // 8, h // 8), interpolation=cv2.INTER_AREA) > 0
        need_small = (cv2.dilate(fs.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0) & vs
        jobs = window_jobs(need_small, h, w, scale=8)
        small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)   # for lean selection
        shm = _shm_create(h * w * 4)
        buf = np.ndarray((4, h, w), np.uint8, buffer=shm.buf)
        for c in range(3):
            buf[c] = img[..., c]
        buf[3] = valid
        name = shm.name
        del buf
        shm.close()
        return dict(x=x, y=y, shm=name, shape=(h, w), jobs=jobs, sc=sc, bounds=bounds, small=small)
    except Exception as exc:  # noqa: BLE001 - logged, tile retried on resume
        return dict(x=x, y=y, error=repr(exc))


def tile_features(x, y, sc, bounds, prob, valid, small):
    """Ownership + per-BAG features for one tile (pure CPU; used by the writer pool and the smoke test)."""
    h, w = prob.shape
    ids = list(sc.keys())
    cams, _ = cameras()
    cents = centroids(sc, ids)
    idx, dist = candidate_cameras(cents[:, 0], cents[:, 1])
    items = roof_items(sc, ids)
    maps = []
    for j in range(3):
        arr = np.zeros((h, w), np.int32)
        for z, k, pl, zg in items:
            cam = cams.iloc[idx[k - 1, j]] if np.isfinite(dist[k - 1, j]) else None
            fill(arr, shifted(pl["geometry"], z, zg, cam), bounds, GSD, k, holes=False)
        maps.append(arr)
    fpmap = footprint_map(sc, ids, bounds, (h, w))
    # lean-selected camera per BAG: pooled edge alignment at half resolution
    cpx = np.column_stack([(cents[:, 0] - bounds[0]) / GSD / 2, (bounds[3] - cents[:, 1]) / GSD / 2])
    lean = lean_scores(small, [m_[::2, ::2][:small.shape[0], :small.shape[1]] for m_ in maps[:2]], cpx, radius_px=250)
    arr = np.zeros((h, w), np.int32)
    # per-pixel secant of the visible roof plane = in-plane (physical) area per projected pixel;
    # flat roofs (< 10 deg) get sec(10 deg) for typical tilted mounting, footprint proxies get 1
    sec = np.ones((h, w), np.float32)
    for z, k, pl, zg in items:
        j = 0 if lean[k - 1, 0] >= lean[k - 1, 1] else 1
        cam = cams.iloc[idx[k - 1, j]] if np.isfinite(dist[k - 1, j]) else None
        g = shifted(pl["geometry"], z, zg, cam)
        fill(arr, g, bounds, GSD, k, holes=False)
        slope = pl.get("slope_deg")
        sv = 1.0 if slope is None or not np.isfinite(slope) else 1.0 / np.cos(np.deg2rad(min(60.0, max(10.0, float(slope)))))
        fill(sec, g, bounds, GSD, float(sv), holes=False)
    core = (x, y, x + 1000, y + 1000)
    nmax = len(ids) + 1
    feats = owner_stats(prob, [arr] + maps, fpmap, nmax, tags=TAGS)
    vfrac = np.bincount(fpmap.ravel(), weights=valid.ravel().astype(np.float64), minlength=nmax) / np.maximum(1, np.bincount(fpmap.ravel(), minlength=nmax))
    pvm = prob >= 128
    phys = np.bincount(arr[pvm], weights=sec[pvm].astype(np.float64), minlength=nmax) * GSD * GSD
    rows = []
    for k, pid in enumerate(ids, 1):
        r = sc[pid]
        c = r["footprint"].centroid
        if not (core[0] <= c.x < core[2] and core[1] <= c.y < core[3]):
            continue
        row = dict(pand_id=pid, x=round(c.x, 2), y=round(c.y, 2), has_lod22=bool(r["planes"]), build_year=r.get("year"),
                   greenhouse=bool(r.get("greenhouse")), footprint_m2=round(r["footprint"].area, 2), valid_frac=round(float(vfrac[k]), 3),
                   bag_only=bool(r.get("bag_only", False)))
        for name, a in feats.items():
            row[name] = round(float(a[k]), 4)
        row["lean_c0"], row["lean_c1"] = float(lean[k - 1, 0]), float(lean[k - 1, 1])
        row["lean_diff"] = float(lean[k - 1, 0] - lean[k - 1, 1])
        row["cs_area_phys"] = round(float(phys[k]), 3)
        row["cam_dist"] = float(dist[k - 1, 0])
        row["n_planes"] = len(r["planes"])
        row["height_m"] = float(max([pl["height_p50_m"] for pl in r["planes"]], default=(r["ground_z_m"] or 0)) - (r["ground_z_m"] or 0))
        rows.append(row)
    return pd.DataFrame(rows)


def write_outputs(out, x, y, df, prob):
    h, w = prob.shape
    df.to_parquet(Path(out) / f"{x}_{y}.parquet", index=False)
    m = int(round(MARGIN / GSD))
    core_prob = prob[m:h - m, m:w - m].copy()
    core_prob[core_prob < PROB_MIN] = 0
    Image.fromarray(core_prob).save(Path(out) / f"{x}_{y}_prob.png", compress_level=1)


def postprocess(job):
    """Writer: read the probability map from shared memory, compute features, write outputs."""
    x, y, sc, bounds, out = job["x"], job["y"], job["sc"], job["bounds"], job["out"]
    hw = job["shape"]
    pshm = _shm_attach(job["shm_prob"])
    prob = np.ndarray(hw, np.uint8, buffer=pshm.buf).copy()
    pshm.close(); pshm.unlink()
    rshm = _shm_attach(job["shm_img"])
    valid = np.ndarray((4, hw[0], hw[1]), np.uint8, buffer=rshm.buf)[3] > 0
    rshm.close(); rshm.unlink()
    t0 = time.time()
    df = tile_features(x, y, sc, bounds, prob, valid, job["small"])
    write_outputs(out, x, y, df, prob)
    return dict(tile=f"{x}_{y}", n=len(df), t_post=round(time.time() - t0, 1))


def _init_worker():
    cv2.setNumThreads(1)
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:  # noqa: BLE001
        pass


def run(ckpt, tiles, out, readers=10, writers=10, batch=8, compile_model=True, bag_only_key="bag.bag_only"):
    import torch
    from .seg.model import load_model
    from .seg.predict import segment_planar
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = [tuple(t) for t in tiles]
    tiles = [t for t in tiles if not (out / f"{t[0]}_{t[1]}.parquet").exists() and tile_path(*t).exists()]
    print("tiles to do", len(tiles), flush=True)
    model = load_model(ckpt, compile_model=compile_model)
    ctx = mp.get_context("forkserver")
    log = open(out / "progress.jsonl", "a")
    t_start = time.time()
    n_done = 0
    # recycle workers: long-lived numpy/cv2 workers fragment the heap (105 GB after 5 h -> oomd kill)
    with ctx.Pool(readers, initializer=_init_worker, maxtasksperchild=200) as rpool, \
            ctx.Pool(writers, initializer=_init_worker, maxtasksperchild=200) as wpool:
        pending = []
        todo = collections.deque(tiles)
        inflight = collections.deque()
        while todo or inflight:
            while todo and len(inflight) < 2 * readers:  # bounded prefetch (~0.6 GB per tile)
                tx, ty = todo.popleft()
                inflight.append(rpool.apply_async(prepare, ((tx, ty, bag_only_key),)))
            job = inflight.popleft().get()
            if job.get("empty") or job.get("error"):
                if job.get("error"):
                    log.write(json.dumps(dict(tile=f"{job['x']}_{job['y']}", error=job["error"])) + "\n")
                else:
                    pd.DataFrame([]).to_parquet(out / f"{job['x']}_{job['y']}.parquet")
                continue
            t0 = time.time()
            h, w = job["shape"]
            nwin = len(job["jobs"])
            rshm = _shm_attach(job["shm"])
            planar = np.ndarray((4, h, w), np.uint8, buffer=rshm.buf)
            prob_t = segment_planar(model, planar, job["jobs"], batch=batch)
            wshm = _shm_create(h * w)
            warr = np.ndarray((h, w), np.uint8, buffer=wshm.buf)
            warr[:] = prob_t.cpu().numpy()
            wname = wshm.name
            del warr, planar
            wshm.close(); rshm.close()
            t_seg = time.time() - t0
            pending.append(wpool.apply_async(postprocess, (dict(x=job["x"], y=job["y"], shm_prob=wname, shm_img=job["shm"], shape=(h, w),
                                                                  sc=job["sc"], bounds=job["bounds"], small=job["small"], out=str(out)),)))
            del job
            while len(pending) > writers * 2:
                r = pending.pop(0).get()
                n_done += 1
                log.write(json.dumps(dict(r, rate_tiles_h=round(n_done / (time.time() - t_start) * 3600, 1))) + "\n"); log.flush()
            log.write(json.dumps(dict(seg_windows=nwin, t_seg=round(t_seg, 1))) + "\n")
        for p in pending:
            r = p.get()
            n_done += 1
            log.write(json.dumps(dict(r, rate_tiles_h=round(n_done / (time.time() - t_start) * 3600, 1))) + "\n"); log.flush()
    torch.cuda.empty_cache()
    print("done", n_done, flush=True)


def smoke(ckpt, tiles, out, bag_only_key="bag.bag_only", batch=2):
    """Sequential single-process version of the pass for 1-2 tiles (no pools, no compile)."""
    from .seg.model import load_model
    from .seg.predict import segment_planar
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(ckpt, compile_model=False)
    res = []
    for x, y in tiles:
        t0 = time.time()
        job = prepare((x, y, bag_only_key))
        if job.get("error") or job.get("empty"):
            res.append(job)
            continue
        h, w = job["shape"]
        planar = _shm_take(job["shm"], (4, h, w))
        prob = segment_planar(model, planar, job["jobs"], batch=batch).cpu().numpy()
        t_seg = time.time() - t0
        df = tile_features(x, y, job["sc"], job["bounds"], prob, planar[3] > 0, job["small"])
        write_outputs(out, x, y, df, prob)
        res.append(dict(tile=f"{x}_{y}", n=len(df), windows=len(job["jobs"]), t_seg=round(t_seg, 1), t=round(time.time() - t0, 1)))
        print(json.dumps(res[-1]), flush=True)
    return res


def tiles_from_index(index_path) -> list:
    """All [x, y] lower-left tile corners of the imagery index (GeoJSON from the PDOK portal)."""
    feats = json.load(open(index_path))["features"]
    out = []
    for f in feats:
        xs = [c[0] for c in f["geometry"]["coordinates"][0]]
        ys = [c[1] for c in f["geometry"]["coordinates"][0]]
        out.append([int(round(min(xs))), int(round(min(ys)))])
    return out


def default_tiles():
    return json.load(open(config.get().path("national.tiles")))


def _env_note():
    for k in ("GDAL_CACHEMAX", "MALLOC_ARENA_MAX"):
        if k not in os.environ:
            print(f"warning: {k} is not set; see docs/REPRODUCE.md (national pass memory)", flush=True)
