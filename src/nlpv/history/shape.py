"""Shape-based presence of every 2026 installation in an earlier year (CPU, from the stored probability maps).

Why: an expert-style review of 100 'present 2024, absent 2025, present 2026' cases found ~59 % to be the 2025
model detecting the same array displaced 2-7 m by building lean (the flights lean roofs differently); the
zero-shift overlap missed them, and image registration often locked onto other roofs (shadows differ between
flights, terraced rows repeat). The detected PV shapes themselves are the most specific thing to match.

Per tile and year (16 cm masks: 2x max-pooled):
 1. installations = 2026 PV (reference map, p >= .5) grouped by closing 3 m gaps, >= 1 m2 (ids as nlpv.ground);
 2. pass 1: for every shift |s| <= SHIFT_M, Dice between the installation's PV shifted by s and the year's PV
    inside the installation's zone (its PV dilated ZONE_M) shifted by s; best shift (ties: smaller shift);
 2b. lean consensus: confident (Dice >= .7), clearly shifted (>= 1.5 m) matches within CONS_M vote a direction
    (nearby roofs lean the same way between two flights); where they agree (resultant >= .6 of >= 3 votes), the
    shift must lie within CONE_DEG of it or within STILL_M;
 3. pass 2 (one-to-one): installations in order of pass-1 Dice claim the year's PV pixels they explain; later
    ones search again on the unclaimed pixels only, so a new array cannot borrow its neighbour's older array.
 present (present_shape) = cover >= COVER_MIN (share of the installation's PV with year PV within 0.5 m at the
    shift) and Dice >= DICE_MIN, and Dice >= FAR_DICE for shifts > FAR_M.
Validated on two reviews of 100 cases each (docs/METHOD.md, "History"): of the cases where PV really was in
2025, 53 of 78 'lean' cases recovered (the rest: no 2025 detection at all); 0 of 78 truly absent cases called
present; the far-shift rule removed 4 of 11 wrong 'present' calls for 1 of 151 correct ones.
Writes <run>/<year>/<tile>_shape.parquet: tile, inst, m2_2026, dy_m, dx_m, dice, cover, dice0, cover0_shape, dice_p1.
"""
from __future__ import annotations

import multiprocessing as mp

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from ..raster import GSD
from .segment import CORE, reference_dir, run_dir

Image.MAX_IMAGE_PIXELS = None
F = 2                      # 16 cm working resolution
G = GSD * F
SHIFT_M = 10.0
ZONE_M = 1.5
COVER_MIN, DICE_MIN = 0.4, 0.3
CONS_M, CONE_DEG, STILL_M = 100.0, 35.0, 1.0
FAR_M, FAR_DICE = 6.0, 0.7


def pool(m):
    """2x max-pool of a bool mask (cv2 area resize: > 0 where any of the 2x2 pixels is set)."""
    h, w = -(-m.shape[0] // F), -(-m.shape[1] // F)
    p = np.zeros((h * F, w * F), np.uint8)
    p[:m.shape[0], :m.shape[1]] = m
    p *= 255                                 # 0/1 would average to 0 for a lone pixel
    return cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA) > 0


def disk(m):
    r = max(1, int(round(m / G)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def shape_tile(tile, years):
    """{year: rows}; the 2026 grouping (the expensive part) is done once for all years."""
    full = np.asarray(Image.open(reference_dir() / f"{tile}_prob.png")) >= 128
    rr, cc = np.nonzero(full.any(axis=1))[0], np.nonzero(full.any(axis=0))[0]
    if not len(rr):
        return {y: [] for y in years}
    oy, ox = max(0, rr[0] - 64), max(0, cc[0] - 64)
    a = full[oy:min(CORE, rr[-1] + 65), ox:min(CORE, cc[-1] + 65)]
    grp = cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (39, 39))) > 0
    n, lab = cv2.connectedComponents((grp | a).astype(np.uint8), connectivity=8)
    tot = np.bincount(lab[a], minlength=n)
    keep = [c for c in range(1, n) if tot[c] * GSD * GSD >= 1.0]
    if not keep:
        return {y: [] for y in years}
    sl = ndimage.find_objects(lab)
    S, Z = int(round(SHIFT_M / G)), int(round(ZONE_M / G))
    cands = {}
    for c in keep:
        sy, sx = sl[c - 1]
        comp = (lab[sy, sx] == c) & a[sy, sx]
        # 16 cm template on the tile grid
        r0, c0 = (sy.start + oy) // F, (sx.start + ox) // F
        A = np.zeros(((sy.stop - sy.start + F) // F + 1, (sx.stop - sx.start + F) // F + 1), bool)
        ys, xs = np.nonzero(comp)
        A[(ys + sy.start + oy) // F - r0, (xs + sx.start + ox) // F - c0] = True
        A = np.pad(A, Z)
        r0, c0 = r0 - Z, c0 - Z
        zone = cv2.dilate(A.astype(np.uint8), disk(ZONE_M)) > 0
        cands[c] = dict(A=A, zone=zone, r0=r0, c0=c0, nA=int(A.sum()), m2=float(tot[c] * GSD * GSD))

    k05 = disk(0.5)
    return {year: _match_year(tile, year, cands, S, k05) for year in years}


def _match_year(tile, year, cands, S, k05):
    b = pool(np.asarray(Image.open(run_dir() / str(year) / f"{tile}_prob.png")) >= 128)
    bd = cv2.dilate(b.astype(np.uint8), k05) > 0
    H2, W2 = b.shape

    yy, xx = np.mgrid[-S:S + 1, -S:S + 1]
    dist = np.hypot(yy, xx)
    ang = np.arctan2(yy, xx)

    def search(cd, claimed=None, allowed=None):
        A, zone, r0, c0 = cd["A"], cd["zone"], cd["r0"], cd["c0"]
        h, w = A.shape
        q0, p0 = r0 - S, c0 - S
        win = np.zeros((h + 2 * S, w + 2 * S), np.float32)
        wind = np.zeros_like(win)
        Q0, P0, Q1, P1 = max(0, q0), max(0, p0), min(H2, q0 + h + 2 * S), min(W2, p0 + w + 2 * S)
        if Q1 <= Q0 or P1 <= P0:
            return None
        wb, wbd = b[Q0:Q1, P0:P1], bd[Q0:Q1, P0:P1]
        if claimed is not None:            # only the window: claimed pixels (and 0.5 m around them) are not available
            cl = claimed[Q0:Q1, P0:P1]
            if not cl.any():
                return "same"
            wb = wb & ~cl
            wbd = wbd & ~(cv2.dilate(cl.astype(np.uint8), k05) > 0)
        win[Q0 - q0:Q1 - q0, P0 - p0:P1 - p0] = wb
        wind[Q0 - q0:Q1 - q0, P0 - p0:P1 - p0] = wbd
        Af, Zf = A.astype(np.float32), zone.astype(np.float32)
        ov = cv2.matchTemplate(win, Af, cv2.TM_CCORR)
        bs = cv2.matchTemplate(win, Zf, cv2.TM_CCORR)
        ovd = cv2.matchTemplate(wind, Af, cv2.TM_CCORR)
        dice = 2 * ov / (cd["nA"] + bs + 1e-6)
        ok = dist <= S if allowed is None else allowed
        score = np.where(ok, dice - 1e-4 * dist, -1)
        i = np.unravel_index(np.argmax(score), score.shape)
        return dict(dy=int(i[0] - S), dx=int(i[1] - S), dice=float(dice[i]), cover=float(ovd[i] / cd["nA"]),
                    dice0=float(dice[S, S]), cover0=float(ovd[S, S] / cd["nA"]))

    p1 = {c: search(cd) for c, cd in cands.items()}
    # lean consensus: between two flights nearby roofs shift in about the same direction (radial from each
    # photo's nadir; magnitude ~ height). Confident, clearly shifted pass-1 matches within CONS_M vote a direction;
    # an installation may then only shift within CONE_DEG of it (or stay within STILL_M of zero: ground, low roofs).
    cen = {c: (cd["r0"] + cd["A"].shape[0] / 2, cd["c0"] + cd["A"].shape[1] / 2) for c, cd in cands.items()}
    votes = [(cen[c], np.arctan2(p1[c]["dy"], p1[c]["dx"]), p1[c]["dice"]) for c in cands
             if p1[c] and p1[c]["dice"] >= 0.7 and np.hypot(p1[c]["dy"], p1[c]["dx"]) * G >= 1.5]
    allowed = {}
    if votes:
        vc = np.array([v[0] for v in votes])
        vu = np.array([[np.cos(v[1]), np.sin(v[1])] for v in votes]) * np.array([v[2] for v in votes])[:, None]
        R = CONS_M / G
        for c in cands:
            near = np.hypot(vc[:, 0] - cen[c][0], vc[:, 1] - cen[c][1]) <= R
            if near.sum() >= 3:
                m = vu[near].sum(axis=0)
                if np.hypot(*m) / np.linalg.norm(vu[near], axis=1).sum() >= 0.6:     # directions agree
                    th = np.arctan2(m[1], m[0])
                    d_ang = np.abs((ang - th + np.pi) % (2 * np.pi) - np.pi)
                    allowed[c] = (dist <= STILL_M / G) | ((d_ang <= np.radians(CONE_DEG)) & (dist <= S))
    p1 = {c: (search(cands[c], allowed=allowed[c]) if c in allowed and p1[c] else p1[c]) for c in cands}
    order = sorted(cands, key=lambda c: (-(p1[c]["dice"] if p1[c] else -1), abs(p1[c]["dy"]) + abs(p1[c]["dx"]) if p1[c] else 0))
    claimed = np.zeros_like(b)
    rows = []
    for c in order:
        cd = cands[c]
        r = search(cd, claimed, allowed.get(c)) if p1[c] else None
        if r == "same":
            r = p1[c]
        row = dict(tile=tile, inst=int(c), m2_2026=round(cd["m2"], 2), dy_m=np.nan, dx_m=np.nan, dice=0.0, cover=0.0,
                   dice0=np.nan, cover0_shape=np.nan, dice_p1=round(p1[c]["dice"], 3) if p1[c] else np.nan)
        if r:
            row.update(dy_m=round(r["dy"] * G, 2), dx_m=round(r["dx"] * G, 2), dice=round(r["dice"], 3), cover=round(r["cover"], 3),
                       dice0=round(p1[c]["dice0"], 3), cover0_shape=round(p1[c]["cover0"], 3))
            if r["cover"] >= COVER_MIN and r["dice"] >= DICE_MIN:     # claim the year PV this installation explains
                A = cd["A"]
                q0, p0 = cd["r0"] + r["dy"], cd["c0"] + r["dx"]
                Q0, P0, Q1, P1 = max(0, q0), max(0, p0), min(H2, q0 + A.shape[0]), min(W2, p0 + A.shape[1])
                if Q1 > Q0 and P1 > P0:
                    zz = cv2.dilate(A.astype(np.uint8), k05) > 0
                    claimed[Q0:Q1, P0:P1] |= zz[Q0 - q0:Q1 - q0, P0 - p0:P1 - p0] & b[Q0:Q1, P0:P1]
        rows.append(row)
    return rows


def present_shape(d):
    """Present in the year. Shifts beyond FAR_M (correct lean matches in the reviews: median 2.6 m, 75% < 3.9 m)
    need a closer shape match: on the agent-reviewed cases this removed 4 of 11 wrong 'present' calls (new arrays
    borrowing another roof's older array) for 1 of 151 correct ones."""
    shift = np.hypot(d.dy_m, d.dx_m)
    return (d.cover >= COVER_MIN) & (d.dice >= DICE_MIN) & ((shift <= FAR_M) | (d.dice >= FAR_DICE))


def _job(args):
    tile, years = args
    years = [y for y in years if not (run_dir() / str(y) / f"{tile}_shape.parquet").exists()
             and (run_dir() / str(y) / f"{tile}_prob.png").exists()]
    if not years or not (reference_dir() / f"{tile}_prob.png").exists():
        return 0
    n = 0
    for year, rows in shape_tile(tile, years).items():
        pd.DataFrame(rows).to_parquet(run_dir() / str(year) / f"{tile}_shape.parquet", index=False)
        n += len(rows)
    return n


def _init():
    cv2.setNumThreads(1)      # one thread per worker: OpenCV's pool otherwise oversubscribes (190 threads each)


def run(years, tiles=None, procs=16):
    """Shape matching for all tiles with a probability map in any of the years (resumable per tile-year).

    Run with OMP_NUM_THREADS=1; ~2.5 h for 5 years x 32,500 tiles with 40 processes."""
    years = [str(y) for y in years]
    if tiles:
        names = [f"{x}_{y}" for x, y in tiles]
    else:
        names = sorted({p.name[:-9] for y in years for p in (run_dir() / y).glob("*_prob.png")})
    n = 0
    with mp.get_context("forkserver").Pool(procs, initializer=_init, maxtasksperchild=50) as pool:
        for i, k in enumerate(pool.imap_unordered(_job, [(t, years) for t in names], chunksize=2)):
            n += k
            if i % 2000 == 0:
                print(i, "tiles", n, "installation-years", flush=True)
    print(len(names), "tiles,", n, "installation-years", flush=True)
