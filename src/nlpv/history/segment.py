"""History pass: the 2026 model on earlier years' imagery, only where 2026 has PV.

plan : per 1 km tile, from the 2026 reference map (<ground run>/<x>_<y>_prob.png, roofs and ground):
       need = PV (p >= .5) dilated NEED_M (lean / registration allowance) at 1/8 resolution; blocks = the 200 m
       (2500 px) squares of the core tile plus the 64 px margin strips around it, kept when they touch need
       dilated by a further CONTEXT_M; windows = the 1024 px windows whose core touches need.
       2026: 32,539 tiles with PV, 437,764 blocks and 1,285,046 windows per year.
run  : per year: reader pool fetches the blocks (threads, range reads) into shared memory, the GPU segments
       the planned windows (pixels outside the fetched blocks are zero, >= CONTEXT_M from need), the writer
       pool writes per tile into <run>/<year>/:
         <x>_<y>_prob.png    core-tile probability (uint8, < 0.2 zeroed)
         <x>_<y>_white.png   1/8 resolution, 255 = no imagery (missing tile, unread, white / black fill)
         <x>_<y>_inst.parquet  per 2026 installation (closing 3 m, >= 1 m2; ids as nlpv.ground.national):
                             tile, inst, x, y (bbox centre), m2_2026, white (share of its PV without imagery)
       Tiles without 2026 PV get <x>_<y>.empty. Resumable.
Speed with the GPU shared with another job: ~3,900 tiles/h, ~9.5 h per year.
"""
from __future__ import annotations

import collections
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from .. import config
from ..national import _init_worker, _shm_attach, _shm_create
from ..raster import GSD
from .imagery import read_block

Image.MAX_IMAGE_PIXELS = None

M = 64                      # margin px around the 12,500 px core tile (as the national ground pass)
CORE = 12500
H = W = CORE + 2 * M
BLOCK = 2500
NEED_M = 8.0
CONTEXT_M = 5.12
EDGES = [0, M] + [M + i * BLOCK for i in range(1, 5)] + [M + CORE, H]


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def reference_dir() -> Path:
    return config.get().path("ground.run")


def run_dir() -> Path:
    return config.get().path("history.run")


def plan_tile(xy):
    """Plan file of one tile (need mask, blocks, windows); written atomically, reused across years."""
    from ..seg.predict import window_jobs
    x, y = xy
    out = run_dir() / "plan" / f"{x}_{y}.npz"
    if out.exists():
        return out
    p = reference_dir() / f"{x}_{y}_prob.png"
    pv = np.zeros((H + 8 - H % 8, W + 8 - W % 8), bool)
    if p.exists():
        pv[M:M + CORE, M:M + CORE] = np.asarray(Image.open(p)) >= 128
    pv8 = pv.reshape(pv.shape[0] // 8, 8, pv.shape[1] // 8, 8).any(axis=(1, 3))
    need8 = cv2.dilate(pv8.astype(np.uint8), _disk(int(round(NEED_M / GSD / 8)))) > 0
    ctx8 = cv2.dilate(need8.astype(np.uint8), _disk(int(round(CONTEXT_M / GSD / 8)))) > 0
    blocks = [(r0, r1, c0, c1) for r0, r1 in zip(EDGES[:-1], EDGES[1:]) for c0, c1 in zip(EDGES[:-1], EDGES[1:])
              if ctx8[r0 // 8:(r1 + 7) // 8, c0 // 8:(c1 + 7) // 8].any()]
    jobs = window_jobs(need8, H, W, scale=8) if pv8.any() else []
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, need8=need8, blocks=np.array(blocks, np.int32).reshape(-1, 4),
                            jobs=np.array(jobs, np.int32).reshape(-1, 2), pv_px=int(pv.sum()))
    os.replace(tmp, out)
    return out


def block_bounds(x, y, r0, r1, c0, c1):
    X0, Y1 = x - M * GSD, y + 1000 + M * GSD
    return (round(X0 + c0 * GSD, 2), round(Y1 - r1 * GSD, 2), round(X0 + c1 * GSD, 2), round(Y1 - r0 * GSD, 2))


def _fetch(args):
    return read_block(*args)


def prepare(args):
    """Reader: fetch the planned blocks of one tile-year into a (4, H, W) shared-memory canvas."""
    (x, y), year, threads = args
    try:
        z = np.load(plan_tile((x, y)))
        blocks, jobs = z["blocks"], [tuple(j) for j in z["jobs"]]
        if not len(jobs):
            return dict(x=x, y=y, empty=True)
        shm = _shm_create(H * W * 4)
        buf = np.ndarray((4, H, W), np.uint8, buffer=shm.buf)
        buf[:] = 0
        with ThreadPoolExecutor(threads) as ex:
            imgs = list(ex.map(_fetch, [(block_bounds(x, y, *bl), year) for bl in blocks]))
        for (r0, r1, c0, c1), (img, val) in zip(blocks, imgs):
            buf[:3, r0:r1, c0:c1] = img.transpose(2, 0, 1)
            buf[3, r0:r1, c0:c1] = val
        name = shm.name
        del buf
        shm.close()
        return dict(x=x, y=y, shm=name, jobs=jobs, n_blocks=len(blocks))
    except Exception as exc:  # noqa: BLE001 - logged, retried on resume
        return dict(x=x, y=y, error=repr(exc)[:300])


def installation_table(x, y, val):
    """Per 2026 installation of the tile: centre, area, and the share of its PV without imagery this year."""
    from scipy import ndimage
    from ..ground.national import group_installations
    p = reference_dir() / f"{x}_{y}_prob.png"
    if not p.exists():
        return []
    full = np.asarray(Image.open(p)) >= 128
    rr, cc = np.nonzero(full.any(axis=1))[0], np.nonzero(full.any(axis=0))[0]
    if not len(rr):
        return []
    # the PV bounding box + 64 px (> the closing radius) groups identically to the whole tile
    oy, ox = max(0, rr[0] - 64), max(0, cc[0] - 64)
    a = full[oy:min(CORE, rr[-1] + 65), ox:min(CORE, cc[-1] + 65)]
    n, lab = group_installations(a)
    tot = np.bincount(lab[a], minlength=n)
    rows = []
    for c, q in enumerate(ndimage.find_objects(lab), start=1):
        if q is None or tot[c] * GSD * GSD < 1.0:
            continue
        r0, r1, c0, c1 = q[0].start + oy, q[0].stop + oy, q[1].start + ox, q[1].stop + ox
        comp_pv = (lab[q] == c) & full[r0:r1, c0:c1]
        white = float((val[M + r0:M + r1, M + c0:M + c1][comp_pv] != 1).mean())
        rows.append(dict(tile=f"{x}_{y}", inst=int(c), x=round(x + (c0 + c1) / 2 * GSD, 2), y=round(y + 1000 - (r0 + r1) / 2 * GSD, 2),
                         m2_2026=round(float(tot[c] * GSD * GSD), 2), white=round(white, 3)))
    return rows


def postprocess(job):
    x, y, out = job["x"], job["y"], Path(job["out"])
    pshm = _shm_attach(job["shm_prob"])
    prob = np.ndarray((H, W), np.uint8, buffer=pshm.buf)[M:M + CORE, M:M + CORE].copy()
    pshm.close(); pshm.unlink()
    rshm = _shm_attach(job["shm_img"])
    val = np.ndarray((4, H, W), np.uint8, buffer=rshm.buf)[3]
    v = val[M:M + CORE, M:M + CORE]
    white = cv2.resize((v != 1).astype(np.uint8) * 255, (CORE // 8 + 1, CORE // 8 + 1), interpolation=cv2.INTER_AREA)
    rows = installation_table(x, y, val)
    fetched = float((v > 0).mean())
    del v, val
    rshm.close(); rshm.unlink()
    pd.DataFrame(rows).to_parquet(out / f"{x}_{y}_inst.parquet", index=False)
    prob[prob < 51] = 0
    Image.fromarray(white).save(out / f"{x}_{y}_white.png", compress_level=1)
    Image.fromarray(prob).save(out / f"{x}_{y}_prob.png", compress_level=1)   # written last: marks the tile done
    return dict(tile=f"{x}_{y}", pv_px=int((prob >= 128).sum()), fetched=round(fetched, 3))


def plan(tiles, procs=16):
    with mp.get_context("forkserver").Pool(procs, initializer=_init_worker, maxtasksperchild=200) as pool:
        for i, _ in enumerate(pool.imap_unordered(plan_tile, [tuple(t) for t in tiles], chunksize=8)):
            if i % 5000 == 0:
                print("planned", i, flush=True)
    nt = nb = nj = 0
    for t in tiles:
        z = np.load(run_dir() / "plan" / f"{t[0]}_{t[1]}.npz")
        if len(z["jobs"]):
            nt, nb, nj = nt + 1, nb + len(z["blocks"]), nj + len(z["jobs"])
    s = dict(tiles=nt, blocks=nb, windows=nj)
    json.dump(s, open(run_dir() / "plan_summary.json", "w"))
    print(f"tiles with PV {nt:,}, blocks {nb:,}, windows {nj:,} per year", flush=True)
    return s


def run(ckpt, tiles, years, readers=6, threads=4, writers=12, batch=12, compile_model=True):
    import torch
    from ..seg.model import load_model
    from ..seg.predict import segment_planar
    model = load_model(ckpt, compile_model=compile_model)
    ctx = mp.get_context("forkserver")
    tiles = [tuple(t) for t in tiles]
    for year in years:
        out = run_dir() / str(year)
        out.mkdir(parents=True, exist_ok=True)
        todo = collections.deque(t for t in tiles if not (out / f"{t[0]}_{t[1]}_prob.png").exists()
                                 and not (out / f"{t[0]}_{t[1]}.empty").exists())
        print(year, "tiles to do", len(todo), flush=True)
        log = open(out / "progress.jsonl", "a")
        t_start, n_done = time.time(), 0
        with ctx.Pool(readers, initializer=_init_worker, maxtasksperchild=100) as rpool, \
                ctx.Pool(writers, initializer=_init_worker, maxtasksperchild=100) as wpool:
            inflight, pending = collections.deque(), collections.deque()
            while todo or inflight:
                while todo and len(inflight) < 2 * readers:
                    inflight.append(rpool.apply_async(prepare, ((todo.popleft(), year, threads),)))
                job = inflight.popleft().get()
                if job.get("empty"):
                    (out / f"{job['x']}_{job['y']}.empty").touch()
                    continue
                if job.get("error"):
                    log.write(json.dumps(dict(tile=f"{job['x']}_{job['y']}", error=job["error"])) + "\n"); log.flush()
                    continue
                t0 = time.time()
                rshm = _shm_attach(job["shm"])
                planar = np.ndarray((4, H, W), np.uint8, buffer=rshm.buf)
                prob_t = segment_planar(model, planar, job["jobs"], batch=batch)
                wshm = _shm_create(H * W)
                warr = np.ndarray((H, W), np.uint8, buffer=wshm.buf)
                warr[:] = prob_t.cpu().numpy()
                wname = wshm.name
                del warr, planar, prob_t
                wshm.close(); rshm.close()
                log.write(json.dumps(dict(windows=len(job["jobs"]), blocks=job["n_blocks"], t_seg=round(time.time() - t0, 2))) + "\n")
                pending.append(wpool.apply_async(postprocess, (dict(x=job["x"], y=job["y"], shm_prob=wname, shm_img=job["shm"],
                                                                      out=str(out)),)))
                while len(pending) > writers * 2:
                    r = pending.popleft().get()
                    n_done += 1
                    log.write(json.dumps(dict(r, rate_tiles_h=round(n_done / (time.time() - t_start) * 3600, 1))) + "\n"); log.flush()
            for p in pending:
                r = p.get()
                n_done += 1
                log.write(json.dumps(dict(r, rate_tiles_h=round(n_done / (time.time() - t_start) * 3600, 1))) + "\n")
            log.flush()
        print(year, "done", n_done, flush=True)
    torch.cuda.empty_cache()
