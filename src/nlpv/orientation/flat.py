"""Panel mounting geometry of flat-roof PV arrays from the AHN DSM.

Per array (group of owned PV pixels on a flat 3DBAG plane, rows <= 1.2 m apart joined):
  mount_type   east_west | single_facing | flat_or_unresolved | absent_in_ahn
  facing_az    deg clockwise from north of the panel normal's horizontal direction (= downslope);
               east_west: facing_az (the facing nearer east) and facing_az2 = facing_az + 180
  row_axis_az  direction of the rows (mod 180)
  tilt_deg     tilt calibrated against raw-point face fits (TILT_CAL); tilt_deg_raw = straight from the DSM
  ahn_year, confidence (0..1), reason, ahn_absent_frac (share of 4 x 4 m blocks that are bare roof)

Method (docs/METHOD.md, "Flat roofs"):
  1. ownership as in the national pass: 3DBAG planes displaced by the lean-selected camera (c0/c1),
     owned PV = prob >= .5 inside the target's displaced flat planes (slope < 6 deg);
  2. PV pixels are moved back to true position by -displacement of their plane and binned onto the
     0.5 m AHN grid; a cell is PV at >= 75 % cover and >= 1 m inside its flat plane;
  3. the plain roof (same plane, 1-5 m around the array, away from all PV) gives a robust roof plane:
     elevation of the PV surface above it, and bare-roof 4 x 4 m blocks (smooth and at roof level);
  4. de-trended DSM gradients give the facing axis (axial mean); per 12 x 12 m patch, the residual is
     analysed along that axis: 1-harmonic periodogram (period, variance share), 3-harmonic period
     refinement, and the phase-folded profile. Its asymmetry (third moment of the folded derivative)
     separates symmetric east-west tents from sawtooth single-facing rows and gives the facing side;
     periods < 2 m cannot hold an east-west pair (2 x module width) and are single-facing rows;
  5. image cross-check: structure-tensor axis of the RGB inside the mosaic PV mask, disambiguated
     against the module-frame grid by the stronger 1.2-6 m periodicity (img_axis_fft).
Also: pitched_plane_check() verifies the 3DBAG b3_azimut / b3_hellingshoek convention on the DSM.

Conventions: x east, y north (RD New). Raster rows go south. A surface z(x, y) with gradient
(gx, gy) = (dz/dx, dz/dy) faces az = atan2(-gx, -gy) (clockwise from north).

Reads the area pass outputs (<x>_<y>.parquet, <x>_<y>_prob.png) and writes <out>/<x>_<y>.parquet
(one row per array). Single-threaded per worker, no GPU; resumable (finished tiles are skipped).
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from shapely.affinity import translate

from ..buildings import scene
from ..imagery import read_window
from ..ownership import bag_window, lean_scores, owner_map
from ..parallax import cameras, candidate_cameras, displacement
from ..raster import GSD, fill
from . import ahn

RES = 0.5                      # AHN cell (m)
CELL_PX = (RES / GSD) ** 2     # 8 cm pixels per AHN cell (39.06)
FLAT_SLOPE = 6.0               # 3DBAG plane slope (deg) treated as flat
P_PV = 128                     # prob >= .5
COVER = 0.75                   # AHN cell is PV when >= 75% of its 8 cm pixels are PV
MIN_ARRAY_M2 = 2.0             # arrays smaller than this are not analysed


# ----------------------------------------------------------------------------- inputs

class ProbTiles:
    """Small LRU cache of decoded core probability tiles (12500 x 12500 uint8 PNG)."""

    def __init__(self, root, max_tiles=3):
        self.root = Path(root)
        self.max = max_tiles
        self.cache: OrderedDict = OrderedDict()

    def tile(self, tx, ty):
        key = (tx, ty)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        p = self.root / f"{tx}_{ty}_prob.png"
        a = np.asarray(Image.open(p)) if p.exists() else None
        self.cache[key] = a
        while len(self.cache) > self.max:
            self.cache.popitem(last=False)
        return a

    def window(self, bounds):
        """uint8 prob window at 8 cm and a 'known' mask (False where no stored tile)."""
        minx, miny, maxx, maxy = bounds
        w = int(round((maxx - minx) / GSD)); h = int(round((maxy - miny) / GSD))
        out = np.zeros((h, w), np.uint8)
        known = np.zeros((h, w), bool)
        for tx in range(int(math.floor(minx / 1000)) * 1000, int(math.ceil(maxx / 1000)) * 1000, 1000):
            for ty in range(int(math.floor(miny / 1000)) * 1000, int(math.ceil(maxy / 1000)) * 1000, 1000):
                l, b, r, t = max(minx, tx), max(miny, ty), min(maxx, tx + 1000), min(maxy, ty + 1000)
                if l >= r or b >= t:
                    continue
                a = self.tile(tx, ty)
                if a is None:
                    continue
                c0 = int(round((l - minx) / GSD)); c1 = int(round((r - minx) / GSD))
                r0 = int(round((maxy - t) / GSD)); r1 = int(round((maxy - b) / GSD))
                sc0 = int(round((l - tx) / GSD)); sr0 = int(round((ty + 1000 - t) / GSD))
                hh, ww = min(r1 - r0, a.shape[0] - sr0), min(c1 - c0, a.shape[1] - sc0)
                out[r0:r0 + hh, c0:c0 + ww] = a[sr0:sr0 + hh, sc0:sc0 + ww]
                known[r0:r0 + hh, c0:c0 + ww] = True
        return out, known


def read_dsm(bounds):
    z, src = ahn.read(bounds, RES)
    return z, src, ahn.year_map(bounds, src, RES)


def snap(bounds, pad=0.0):
    minx, miny, maxx, maxy = bounds
    return (math.floor((minx - pad) / RES) * RES, math.floor((miny - pad) / RES) * RES,
            math.ceil((maxx + pad) / RES) * RES, math.ceil((maxy + pad) / RES) * RES)


# ----------------------------------------------------------------------------- geometry helpers

def robust_plane(x, y, z, iters=4, floor=0.02):
    """z = a + b x + c y, iteratively trimmed at 2.5 robust sigma. Returns (coef, sigma, inlier mask)."""
    ok = np.isfinite(z)
    coef = np.array([np.nanmedian(z) if ok.any() else 0.0, 0.0, 0.0])
    sig = np.nan
    for _ in range(iters):
        if ok.sum() < 6:
            break
        A = np.column_stack([np.ones(ok.sum()), x[ok], y[ok]])
        coef, *_ = np.linalg.lstsq(A, z[ok], rcond=None)
        r = z - (coef[0] + coef[1] * x + coef[2] * y)
        sig = 1.4826 * np.nanmedian(np.abs(r[ok] - np.nanmedian(r[ok])))
        ok = np.isfinite(z) & (np.abs(r) < 2.5 * max(sig, floor))
    return coef, sig, ok


def axial_mean(az_deg, w):
    """Weighted axial (mod 180) mean direction and resultant length."""
    a = np.deg2rad(2 * az_deg)
    C, S = (w * np.cos(a)).sum(), (w * np.sin(a)).sum()
    tot = w.sum()
    return (np.rad2deg(np.arctan2(S, C)) / 2) % 180, float(np.hypot(C, S) / tot) if tot > 0 else 0.0


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def axdiff(a, b):
    """Smallest difference between two axes (mod 180), in [0, 90]."""
    d = abs((a - b) % 180)
    return min(d, 180 - d)


def angdiff(a, b):
    d = abs((a - b) % 360)
    return min(d, 360 - d)


# ----------------------------------------------------------------------------- scene / ownership

def building_context(pid, fp, probs: ProbTiles):
    """Ownership of 2026 PV pixels for one building, as in the national pass (lean-selected camera)."""
    b = bag_window(fp)
    sc = scene(b, margin=10)
    if pid not in sc or not sc[pid]["planes"]:
        return None
    img, valid = read_window(b)
    prob, known = probs.window(b)
    ids = list(sc.keys())
    cams, _ = cameras()
    cents = np.array([[sc[q]["footprint"].centroid.x, sc[q]["footprint"].centroid.y] for q in ids])
    idx, dist = candidate_cameras(cents[:, 0], cents[:, 1])
    hw = img.shape[:2]
    maps = [owner_map(sc, ids, b, hw, [cams.iloc[idx[i, j]] if np.isfinite(dist[i, j]) else None for i in range(len(ids))])
            for j in (0, 1)]
    cpx = np.column_stack([(cents[:, 0] - b[0]) / GSD, (b[3] - cents[:, 1]) / GSD])
    lean = lean_scores(img, maps, cpx, radius_px=min(500, hw[0] // 2))
    sel = [0 if lean[i, 0] >= lean[i, 1] else 1 for i in range(len(ids))]
    rows = [cams.iloc[idx[i, sel[i]]] if np.isfinite(dist[i, sel[i]]) else None for i in range(len(ids))]
    cs = owner_map(sc, ids, b, hw, rows)
    k = ids.index(pid)
    cam = rows[k]
    r = sc[pid]
    zg = r["ground_z_m"] or 0.0
    planes = sorted(r["planes"], key=lambda p: p["height_p50_m"])
    pmap = np.zeros(hw, np.int32)
    shifts = []
    for i, pl in enumerate(planes, 1):
        g = pl["geometry"]
        dx = dy = 0.0
        if cam is not None:
            c = g.centroid
            dx, dy = displacement(c.x, c.y, pl["height_p50_m"], zg, cam.X, cam.Y, cam.Z)
        shifts.append((dx, dy))
        fill(pmap, translate(g, dx, dy), b, GSD, i, holes=False)
    pmap[cs != k + 1] = 0
    return dict(pid=pid, bounds=b, img=img, valid=valid & known, prob=prob, cs=cs, k=k + 1, planes=planes,
                shifts=shifts, pmap=pmap, cam_sel=sel[k], lean=lean[k].tolist(), sc=sc, cam=cam)


def flat_arrays(ctx, link_m=1.2, min_m2=MIN_ARRAY_M2):
    """Connected PV groups on the target's flat planes (pixels within link_m joined: rows of one array).

    Returns (label image, [(label, (r0, r1, c0, c1)), ...]) for groups of at least min_m2."""
    flat_ids = [i for i, pl in enumerate(ctx["planes"], 1) if pl["slope_deg"] is not None and pl["slope_deg"] < FLAT_SLOPE]
    if not flat_ids:
        return None, []
    onflat = np.isin(ctx["pmap"], flat_ids)
    pv = (ctx["prob"] >= P_PV) & onflat & ctx["valid"]
    if pv.sum() * GSD * GSD < min_m2:
        return None, []
    r = max(1, int(round(link_m / GSD / 2)))
    grown = cv2.dilate(pv.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    n, lab = cv2.connectedComponents(grown, connectivity=8)
    lab[~pv] = 0
    out = []
    areas = np.bincount(lab.ravel(), minlength=n)
    objs = ndimage.find_objects(lab)
    for j in range(1, n):
        if areas[j] * GSD * GSD >= min_m2 and objs[j - 1] is not None:
            sl = objs[j - 1]
            out.append((j, (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)))
    return lab, out


def array_mask(lab, j, bb, pad=0):
    """Crop of array j (bool) and its offset (r0, c0) in the window."""
    r0, r1, c0, c1 = bb
    r0, c0 = max(0, r0 - pad), max(0, c0 - pad)
    r1, c1 = min(lab.shape[0], r1 + pad), min(lab.shape[1], c1 + pad)
    return lab[r0:r1, c0:c1] == j, (r0, c0)


def to_true_cells(ctx, mask, dsm_bounds, shape, off=(0, 0)):
    """Coverage (0..1) of each AHN cell by mask pixels moved to true position (per-plane shift).
    mask may be a crop of the window starting at off=(row, col)."""
    b = ctx["bounds"]
    rr, cc = np.nonzero(mask)
    rr, cc = rr + off[0], cc + off[1]
    pl = ctx["pmap"][rr, cc]
    sh = np.array([(0.0, 0.0)] + list(ctx["shifts"]))
    xs = b[0] + (cc + 0.5) * GSD - sh[pl, 0]
    ys = b[3] - (rr + 0.5) * GSD - sh[pl, 1]
    ci = np.floor((xs - dsm_bounds[0]) / RES).astype(np.int64)
    ri = np.floor((dsm_bounds[3] - ys) / RES).astype(np.int64)
    ok = (ci >= 0) & (ci < shape[1]) & (ri >= 0) & (ri < shape[0])
    cov = np.bincount(ri[ok] * shape[1] + ci[ok], minlength=shape[0] * shape[1]).reshape(shape) / CELL_PX
    return np.minimum(cov, 1.0)


def plane_cells(geoms, dsm_bounds, shape):
    m = np.zeros(shape, np.uint8)
    for g in geoms:
        fill(m, g, dsm_bounds, RES, 1, holes=True)
    return m > 0


# ----------------------------------------------------------------------------- DSM analysis

SLOPE_THR = math.tan(math.radians(4.0))   # |signed slope| above this counts for a lobe
PERIODS = np.arange(1.2, 8.01, 0.02)   # compact single-facing rows reach ~1.4 m pitch


def grid_xy(bounds, shape):
    H, W = shape
    X = bounds[0] + (np.arange(W) + 0.5) * RES
    Y = bounds[3] - (np.arange(H) + 0.5) * RES
    return np.meshgrid(X, Y)


def central_gradient(r, valid):
    """dz/dx (east) and dz/dy (north) by central differences; NaN unless both neighbours valid."""
    gx = np.full(r.shape, np.nan, np.float32)
    gy = np.full(r.shape, np.nan, np.float32)
    v = valid & np.isfinite(r)
    okx = v[:, 2:] & v[:, :-2] & v[:, 1:-1]
    oky = v[:-2, :] & v[2:, :] & v[1:-1, :]
    gx[:, 1:-1] = np.where(okx, (r[:, 2:] - r[:, :-2]) / (2 * RES), np.nan)
    gy[1:-1, :] = np.where(oky, (r[:-2, :] - r[2:, :]) / (2 * RES), np.nan)  # row-1 is north
    return gx, gy


def periodogram(u, r, periods=PERIODS):
    """Fraction of variance explained by a sinusoid of each period along u (r zero-mean)."""
    n = len(u)
    ss = float((r ** 2).sum())
    if n < 10 or ss <= 0:
        return np.zeros(len(periods)), ss
    out = np.empty(len(periods))
    for i0 in range(0, len(periods), 64):
        w = 2 * np.pi / periods[i0:i0 + 64]
        ph = np.outer(w, u)
        c = np.cos(ph) @ r; s = np.sin(ph) @ r
        out[i0:i0 + 64] = 2 * (c ** 2 + s ** 2) / (n * ss)
    return out, ss


def harmonics(u, r, period):
    """Complex Fourier coefficients (amplitude e^{i phase}) of harmonics 1..3 of r(u)."""
    w = 2 * np.pi / period
    return [2.0 / len(u) * (r * np.exp(-1j * k * w * u)).sum() for k in (1, 2, 3)]


def peak_period(pg, periods=PERIODS):
    """Period at the strongest periodogram peak, preferring the fundamental over its 2x/3x multiples' aliases."""
    i = int(np.argmax(pg))
    return float(periods[i]), float(pg[i])


def fold_profile(u, r, P, nb=16):
    """Mean of r in nb phase bins of period P (empty bins interpolated circularly)."""
    ph = np.floor((u % P) / P * nb).astype(int) % nb
    cnt = np.bincount(ph, minlength=nb)
    prof = np.bincount(ph, weights=r, minlength=nb) / np.maximum(cnt, 1)
    if (cnt == 0).any() and (cnt > 0).sum() >= 3:
        k = np.nonzero(cnt > 0)[0]
        prof = np.interp(np.arange(nb), np.concatenate([k - nb, k, k + nb]), np.tile(prof[k], 3))
    return prof, cnt


def fold_asym(prof):
    """Third moment of the circular derivative of a folded profile, in [-1, 1].
    > 0: steep rises / gentle descents along +u, i.e. the surface faces +u; 0 for symmetric tents."""
    d = np.roll(prof, -1) - prof
    den = (d ** 2).sum() ** 1.5
    return float((d ** 3).sum() / den) if den > 0 else 0.0


PATCH = 24          # periodicity patch size in cells (12 m)
PATCH_MIN = 200     # min PV cells in a patch


def _robust_sigma(v):
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) else np.nan


def _patches(C, X, Y, z, xc, yc):
    """Square patches of the array (or the whole array when it has fewer than two full patches),
    each de-trended by its own robust plane. Yields (x, y, residual) with x, y relative to (xc, yc)."""
    H, W = C.shape
    out = []
    for i0 in range(0, H, PATCH):
        for j0 in range(0, W, PATCH):
            m = C[i0:i0 + PATCH, j0:j0 + PATCH] & np.isfinite(z[i0:i0 + PATCH, j0:j0 + PATCH])
            if m.sum() >= PATCH_MIN:
                out.append((slice(i0, i0 + PATCH), slice(j0, j0 + PATCH), m))
    if len(out) < 2:
        m = C & np.isfinite(z)
        out = [(slice(0, H), slice(0, W), m)]
    res = []
    for si, sj, m in out:
        x = X[si, sj][m] - xc; y = Y[si, sj][m] - yc; zz = z[si, sj][m]
        coef, sig, ok = robust_plane(x - x.mean(), y - y.mean(), zz, floor=0.25)
        r = zz - (coef[0] + coef[1] * (x - x.mean()) + coef[2] * (y - y.mean()))
        r = np.clip(r - np.median(r), -1.0, 1.0)
        res.append((x, y, r))
    return res


def dsm_features(z, C, R, X, Y):
    """Height-model features of one array.

    z: DSM (NaN nodata); C: PV cells (true position); R: plain-roof reference cells of the same plane.
    """
    f = {}
    xc, yc = float(X[C].mean()), float(Y[C].mean())
    f["n_cells"] = int(C.sum())
    f["nan_frac"] = float(np.isnan(z[C]).mean())
    # plain roof: prefer a local ring (1-5 m around the array) over the whole plane
    ring = (cv2.dilate(C.astype(np.uint8), _disk(10)) > 0) & ~(cv2.dilate(C.astype(np.uint8), _disk(2)) > 0)
    Rl = R & ring
    Ru = Rl if Rl.sum() >= 40 else R
    f["n_ref"] = int(Ru.sum())
    f["ref_local"] = bool(Rl.sum() >= 40)
    roof = None
    if Ru.sum() >= 30:
        coef, sig, ok = robust_plane(X[Ru] - xc, Y[Ru] - yc, z[Ru])
        roof = coef
        f["roof_sigma"] = float(sig)
        f["roof_slope_deg"] = float(np.degrees(np.arctan(np.hypot(coef[1], coef[2]))))
        f["roof_plane_az"] = float(np.degrees(np.arctan2(-coef[1], -coef[2])) % 360)
        rr = z - (coef[0] + coef[1] * (X - xc) + coef[2] * (Y - yc))
        f["elev_m"] = float(np.nanmedian(rr[C]))
        f["elev_p90_m"] = float(np.nanpercentile(rr[C], 90)) if np.isfinite(rr[C]).any() else np.nan
        f["elev_frac"] = float(np.nanmean(rr[C] > 0.10))
        # registration check: mean roof-relative height under the PV cells shifted by up to +-2 m
        best = (-np.inf, 0, 0)
        rz = np.where(np.isfinite(rr), np.clip(rr, -1, 2), np.nan)
        ci, cj = np.nonzero(C)
        for di in range(-4, 5):
            for dj in range(-4, 5):
                ii, jj = ci + di, cj + dj
                ok_ = (ii >= 0) & (ii < C.shape[0]) & (jj >= 0) & (jj < C.shape[1])
                v_ = rz[ii[ok_], jj[ok_]]
                if ok_.mean() > 0.8 and np.isfinite(v_).any():
                    mv = float(np.nanmean(v_))
                    if mv > best[0]:
                        best = (mv, dj * RES, -di * RES)
        f["elev_shift_best"] = best[0] if np.isfinite(best[0]) else np.nan
        f["shift_best_dx"], f["shift_best_dy"] = best[1], best[2]
        f["elev_mean0"] = float(np.nanmean(rz[C]))
        gxr, gyr = central_gradient(rr, Ru)
        gm = np.hypot(gxr, gyr)[Ru]
        f["roof_grad_med"] = float(np.nanmedian(gm)) if np.isfinite(gm).any() else np.nan
    else:
        for k in ("roof_sigma", "roof_slope_deg", "elev_m", "elev_p90_m", "roof_grad_med", "elev_frac", "elev_shift_best",
                  "elev_mean0", "shift_best_dx", "shift_best_dy"):
            f[k] = np.nan
    # PV surface de-trended by its own robust plane (loose trimming: the racks are the signal)
    coef, sig, ok = robust_plane(X[C] - xc, Y[C] - yc, z[C], floor=0.25)
    r = z - (coef[0] + coef[1] * (X - xc) + coef[2] * (Y - yc))
    r[~C] = np.nan
    f["pv_sigma_global"] = _robust_sigma(r[C])
    f["pv_plane_slope_deg"] = float(np.degrees(np.arctan(np.hypot(coef[1], coef[2]))))
    f["pv_plane_az"] = float(np.degrees(np.arctan2(-coef[1], -coef[2])) % 360)     # downslope azimuth
    patches = _patches(C, X, Y, z, xc, yc)
    f["n_patches"] = len(patches)
    # presence per 4 x 4 m block: share of PV cells in blocks whose de-trended surface is smooth
    # (panels partly installed after the AHN flight leave smooth blocks inside a textured array)
    # a block counts as bare roof when it is smooth AND (with a roof reference) not raised above the roof;
    # low-amplitude racks (AHN5 2023 sheets) are smooth-ish but stay ~0.15 m above the roof plane
    bs, nsm, ntot = 8, 0, 0
    for i0 in range(0, C.shape[0], bs):
        for j0 in range(0, C.shape[1], bs):
            m = C[i0:i0 + bs, j0:j0 + bs] & np.isfinite(z[i0:i0 + bs, j0:j0 + bs])
            if m.sum() < 32:
                continue
            x_ = X[i0:i0 + bs, j0:j0 + bs][m]; y_ = Y[i0:i0 + bs, j0:j0 + bs][m]; z_ = z[i0:i0 + bs, j0:j0 + bs][m]
            cf, sg, _ = robust_plane(x_ - x_.mean(), y_ - y_.mean(), z_, floor=0.25)
            rs = z_ - (cf[0] + cf[1] * (x_ - x_.mean()) + cf[2] * (y_ - y_.mean()))
            ntot += m.sum()
            if roof is not None:
                el = float(np.median(z_ - (roof[0] + roof[1] * (x_ - xc) + roof[2] * (y_ - yc))))
                bare = _robust_sigma(rs) < 0.03 and abs(el) < 0.07
            else:
                bare = _robust_sigma(rs) < 0.02
            if bare:
                nsm += m.sum()
    f["n_block_cells"] = int(ntot)
    f["smooth_block_frac"] = float(nsm / ntot) if ntot else np.nan
    f["pv_sigma"] = float(np.median([_robust_sigma(p[2]) for p in patches]))   # local roughness
    gx, gy = central_gradient(r, C)
    core = np.isfinite(gx) & np.isfinite(gy)
    f["n_core"] = int(core.sum())
    out = dict(resid=r, gx=gx, gy=gy, core=core, roof=roof, xc=xc, yc=yc)
    if core.sum() < 8:
        return f, out
    gxc, gyc = gx[core], gy[core]
    gm = np.hypot(gxc, gyc)
    f["grad_med"] = float(np.median(gm))
    f["grad_p75"] = float(np.percentile(gm, 75))
    az = np.degrees(np.arctan2(-gxc, -gyc)) % 360
    w = np.minimum(gm, 1.0) ** 2
    ax, R1 = axial_mean(az, w)
    f["axis_az"] = float(ax)          # facing axis (across rows), mod 180
    f["axis_R"] = R1                  # axial resultant (0 isotropic .. 1 all aligned)
    n = np.array([math.sin(math.radians(ax)), math.cos(math.radians(ax))])
    s = -(gxc * n[0] + gyc * n[1])    # >0: surface descends toward ax (faces ax)
    t = np.abs(s)
    pos, neg = s > SLOPE_THR, s < -SLOPE_THR
    f["n_pos"], f["n_neg"] = int(pos.sum()), int(neg.sum())
    f["lobe_frac"] = float((pos.sum() + neg.sum()) / len(s))
    f["pos_share"] = float(pos.sum() / max(1, pos.sum() + neg.sum()))
    f["slope_pos_med"] = float(np.degrees(np.arctan(np.median(s[pos])))) if pos.any() else np.nan
    f["slope_neg_med"] = float(np.degrees(np.arctan(np.median(-s[neg])))) if neg.any() else np.nan
    q05, q10, q50, q90, q95 = np.percentile(s, [5, 10, 50, 90, 95])
    # quantile asymmetry: >0 when the steep (back) side of rows faces +axis, i.e. panels face axis+180
    f["s_qskew"] = float((q90 + q10 - 2 * q50) / max(1e-9, q90 - q10))
    f["tilt_grad_p75"] = float(np.degrees(np.arctan(np.percentile(t, 75))))
    f["tilt_grad_med_lobe"] = float(np.degrees(np.arctan(np.median(t[t > SLOPE_THR])))) if (t > SLOPE_THR).any() else np.nan
    q = -(gxc * n[1] - gyc * n[0])
    f["cross_slope_med"] = float(np.degrees(np.arctan(np.median(np.abs(q)))))
    # ---- periodicity along the facing axis, per patch (incoherent average: robust to phase jumps
    # between blocks and to small axis errors over long rows). The axis is refined (+-8 deg) first.
    rng = np.random.default_rng(0)
    sub = []
    for x_, y_, r_ in patches:
        k = rng.choice(len(r_), min(len(r_), max(60, 3000 // len(patches))), replace=False)
        sub.append((x_[k], y_[k], r_[k]))
    def mean_pg(a_deg, items):
        a = math.radians(a_deg)
        acc, wsum = 0.0, 0.0
        for x_, y_, r_ in items:
            pg_, ss = periodogram(x_ * math.sin(a) + y_ * math.cos(a), r_ - r_.mean())
            acc = acc + pg_ * len(r_); wsum += len(r_)
        return acc / max(wsum, 1)
    best = (-1, ax)
    for da in np.arange(-8, 8.1, 2.0):
        pg_ = mean_pg(ax + da, sub)
        if pg_.max() > best[0]:
            best = (pg_.max(), ax + da)
    a0 = best[1]
    full = [(x_, y_, r_) if len(r_) <= 4000 else tuple(v[rng.choice(len(r_), 4000, replace=False)] for v in (x_, y_, r_))
            for x_, y_, r_ in patches]
    best = (-1, a0, None)
    for da in (-1.0, 0.0, 1.0):
        pg_ = mean_pg(a0 + da, full)
        if pg_.max() > best[0]:
            best = (pg_.max(), a0 + da, pg_)
    f["axis_az_refined"] = float(best[1] % 180)
    P0, fve = peak_period(best[2])
    f["period_fve"] = fve
    f["period_pg_m"] = P0
    a = math.radians(best[1])
    nb = 16
    uu = [x_ * math.sin(a) + y_ * math.cos(a) for x_, y_, r_ in full]
    rr_ = [r_ - r_.mean() for x_, y_, r_ in full]
    U, RV = np.concatenate(uu), np.concatenate(rr_)
    if len(U) > 12000:
        k = rng.choice(len(U), 12000, replace=False)
        Uc, RVc = U[k], RV[k]
    else:
        Uc, RVc = U, RV

    def h3score(groups, Pc):
        w0 = 2 * np.pi / Pc
        sc_ = 0.0
        for u_, r_ in groups:
            for kk in (1, 2, 3):
                ph = kk * w0 * u_
                sc_ += (float(np.cos(ph) @ r_) ** 2 + float(np.sin(ph) @ r_) ** 2) / len(r_)
        return sc_
    # period refinement with a 3-harmonic periodogram (sharper for sawtooth profiles): coherent over
    # the whole array, and incoherent over patches (for arrays whose blocks have different phases)
    grid = P0 * (1 + np.linspace(-0.15, 0.15, 61))
    Pc = float(grid[int(np.argmax([h3score([(Uc, RVc)], g) for g in grid]))])
    Pp = float(grid[int(np.argmax([h3score(list(zip(uu, rr_)), g) for g in grid]))]) if len(full) > 1 else Pc
    amps_c = [abs(harmonics(u_, r_, Pc)[0]) for u_, r_ in zip(uu, rr_)]
    coh = float(abs(harmonics(Uc, RVc, Pc)[0]) / max(1e-9, np.median(amps_c)))
    f["coherence"] = coh
    if coh >= 0.7 or len(full) < 2:
        P, src = Pc, "coherent"
    else:
        P, src = Pp, "patches"
    f["period_m"], f["A3_src"] = P, src
    A3s, ws, amps, pps = [], [], [], []
    for u_, r_ in zip(uu, rr_):
        prof, cnt = fold_profile(u_, r_, P, nb)
        A3s.append(fold_asym(prof)); ws.append(len(r_))
        amps.append(abs(harmonics(u_, r_, P)[0])); pps.append(prof.max() - prof.min())
    A3s, ws = np.array(A3s), np.array(ws, float)
    order = np.argsort(A3s)
    cw = np.cumsum(ws[order]) / ws.sum()
    f["fold_A3"] = float(A3s[order][min(len(cw) - 1, np.searchsorted(cw, 0.5))])   # weighted median over patches
    f["fold_A3_agree"] = float(ws[np.sign(A3s) == np.sign(f["fold_A3"])].sum() / ws.sum())
    f["fold_pp"] = float(np.median(pps))
    h1 = float(np.median(amps))
    f["h1_amp"] = h1
    att = math.sin(math.pi * RES / P) / (math.pi * RES / P)
    f["tilt_h1"] = float(np.degrees(np.arctan(h1 * math.pi ** 2 / (2 * P) / att)))
    x_all = np.concatenate([p_[0] for p_ in full]); y_all = np.concatenate([p_[1] for p_ in full])
    v = -x_all * math.cos(a) + y_all * math.sin(a)
    half = v < np.median(v)
    u, rv = U, RV
    f["fold_A3_h1"] = fold_asym(fold_profile(u[half], rv[half], P, nb)[0]) if half.sum() > 30 else np.nan
    f["fold_A3_h2"] = fold_asym(fold_profile(u[~half], rv[~half], P, nb)[0]) if (~half).sum() > 30 else np.nan
    f["fold_A3_coherent"] = fold_asym(fold_profile(u, rv, P, nb)[0])
    hh = harmonics(u, rv, P)
    f["h21"] = float(abs(hh[1]) / max(1e-9, abs(hh[0])))
    if src == "coherent":
        f["A3"] = f["fold_A3_coherent"]
        h_1, h_2 = f["fold_A3_h1"], f["fold_A3_h2"]
        f["A3_agree"] = 1.0 if (not np.isfinite(h_1) or not np.isfinite(h_2) or np.sign(h_1) == np.sign(h_2) == np.sign(f["A3"])) else 0.5
    else:
        f["A3"], f["A3_agree"] = f["fold_A3"], f["fold_A3_agree"]
    out.update(u=u, rv=rv, n=n, prof=fold_profile(u, rv, P, nb)[0])
    return f, out


def image_features(img, mask, axis_hint=None, period_hint=None, max_pts=8000):
    """Row axis (structure tensor) and dominant period of the 2026 image inside the mosaic PV mask.

    img and mask are crops of the same extent. Also folds the grey values at the DSM axis/period
    (hints) and reports the dark fraction of the folded profile (E-W tents: two halves of different
    brightness -> ~.5; single-facing rows: one bright plateau and a short dark back/shadow strip)."""
    f = {}
    m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if m.sum() < 200:
        return f
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    ix = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    iy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    e, nn = ix[m], -iy[m]                       # east, north components
    az = np.degrees(np.arctan2(e, nn)) % 360
    ax, R1 = axial_mean(az, e ** 2 + nn ** 2)
    f["img_axis_az"], f["img_axis_R"] = float(ax), R1
    rr, cc = np.nonzero(m)
    xs, ys = cc * GSD, -rr * GSD
    xs, ys = xs - xs.mean(), ys - ys.mean()
    gv = g[rr, cc]
    if len(gv) > max_pts:
        k = np.random.default_rng(0).choice(len(gv), max_pts, replace=False)
        xs, ys, gv = xs[k], ys[k], gv[k]
    gv = gv - gv.mean()
    # the structure tensor cannot tell the row direction from the orthogonal module-frame grid:
    # keep the tensor axis or its perpendicular, whichever has the stronger 1.2-6 m periodicity
    best = (-1.0, ax, np.nan)
    for cand in (ax, (ax + 90) % 180):
        n = (math.sin(math.radians(cand)), math.cos(math.radians(cand)))
        pg, _ = periodogram(xs * n[0] + ys * n[1], gv, np.arange(1.2, 6.01, 0.02))
        i = int(np.argmax(pg))
        if pg[i] > best[0]:
            best = (float(pg[i]), float(cand), float(1.2 + 0.02 * i))
    f["img_axis_fft"], f["img_fft_fve"], f["img_fft_period_m"] = best[1], best[0], best[2]
    for tag, a in (("img", ax), ("imgdsm", axis_hint)):
        if a is None or not np.isfinite(a):
            continue
        n = (math.sin(math.radians(a)), math.cos(math.radians(a)))
        u = xs * n[0] + ys * n[1]
        pg, _ = periodogram(u, gv, np.arange(0.8, 8.01, 0.02))
        i = int(np.argmax(pg))
        f[f"{tag}_period_m"], f[f"{tag}_period_fve"] = float(0.8 + 0.02 * i), float(pg[i])
        if tag == "imgdsm" and period_hint and np.isfinite(period_hint):
            nb = 24
            ph = np.floor((u % period_hint) / period_hint * nb).astype(int)
            prof = np.bincount(ph, weights=gv, minlength=nb) / np.maximum(1, np.bincount(ph, minlength=nb))
            mid = (prof.max() + prof.min()) / 2
            f["img_dark_frac"] = float((prof < mid).mean())
            f["img_fold_pp"] = float(prof.max() - prof.min())
    # mask fill: share of the closed array region covered by PV pixels (wide row gaps -> low)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    closed = cv2.morphologyEx(np.pad(mask.astype(np.uint8), 16), cv2.MORPH_CLOSE, k) > 0
    f["mask_fill"] = float(mask.sum() / max(1, closed.sum()))
    return f


# ----------------------------------------------------------------------------- per building

def analyse_building(pid, footprint, probs: ProbTiles, keep_debug=False):
    """Rows (one per flat-roof PV array) for one BAG; optionally the debug arrays for rendering."""
    ctx = building_context(pid, footprint, probs)
    if ctx is None:
        return [], None
    lab, arrays = flat_arrays(ctx)
    if not arrays:
        return [], None
    db = snap(ctx["bounds"], pad=4.0)
    z, src, yr = read_dsm(db)
    X, Y = grid_xy(db, z.shape)
    planes = ctx["planes"]
    flat_ids = [i for i, pl in enumerate(planes, 1) if pl["slope_deg"] is not None and pl["slope_deg"] < FLAT_SLOPE]
    flat_true = plane_cells([planes[i - 1]["geometry"] for i in flat_ids], db, z.shape)
    # interior of each flat plane (1 m from its outline): drops parapets, roof edges and steps between planes
    flat_inner = np.zeros(z.shape, bool)
    for i in flat_ids:
        flat_inner |= cv2.erode(plane_cells([planes[i - 1]["geometry"]], db, z.shape).astype(np.uint8), _disk(2)) > 0
    pv_all = (ctx["prob"] >= P_PV) & (ctx["pmap"] > 0)
    cov_all = to_true_cells(ctx, pv_all, db, z.shape)
    pv_excl = cv2.dilate((cov_all > 0.05).astype(np.uint8), _disk(3)) > 0
    b = ctx["bounds"]
    rows, dbg = [], []
    for j, (lj, bb) in enumerate(arrays):
        m, off = array_mask(lab, lj, bb)
        cov = to_true_cells(ctx, m, db, z.shape, off)
        C0 = cov >= COVER
        C = C0 & flat_inner
        pl_ids = np.bincount(ctx["pmap"][off[0]:off[0] + m.shape[0], off[1]:off[1] + m.shape[1]][m], minlength=len(planes) + 1)
        p_main = int(np.argmax(pl_ids[1:]) + 1)
        sh = ctx["shifts"][p_main - 1]
        rr, cc = np.nonzero(m)
        row = dict(pand_id=pid, array=j, area_m2=round(float(m.sum() * GSD * GSD), 2),
                   x=round(float(b[0] + (cc.mean() + off[1] + 0.5) * GSD - sh[0]), 2),
                   y=round(float(b[3] - (rr.mean() + off[0] + 0.5) * GSD - sh[1]), 2),
                   plane_slope_3dbag=planes[p_main - 1]["slope_deg"], plane_h=planes[p_main - 1]["height_p50_m"],
                   plane_az_3dbag=planes[p_main - 1]["azimuth_deg"],
                   shift_dx=round(sh[0], 2), shift_dy=round(sh[1], 2), cam_sel=ctx["cam_sel"],
                   on_flat_frac=float((C0 & flat_true).sum() / max(1, C0.sum())), interior_frac=float(C.sum() / max(1, C0.sum())),
                   n_arrays_bldg=len(arrays))
        yrs = yr[C0]
        yrs = yrs[yrs > 0]
        row["ahn_year"] = int(np.bincount(yrs).argmax()) if len(yrs) else 0
        row["ahn_version"] = 6 if row["ahn_year"] == 2025 else (5 if row["ahn_year"] else 0)
        o, sl = {}, None
        if C.sum() >= 6:
            ys_, xs_ = np.nonzero(C)
            sl = (slice(max(0, ys_.min() - 32), ys_.max() + 33), slice(max(0, xs_.min() - 32), xs_.max() + 33))
            Pm = plane_cells([planes[p_main - 1]["geometry"]], db, z.shape)[sl]
            Cs = C[sl]
            R = (cv2.erode(Pm.astype(np.uint8), _disk(2)) > 0) & ~pv_excl[sl] & np.isfinite(z[sl])
            if R.sum() < 30:   # array covers its plane: fall back to a lightly eroded ring
                R = (cv2.erode(Pm.astype(np.uint8), _disk(1)) > 0) & ~(cv2.dilate((cov_all[sl] > 0.05).astype(np.uint8), _disk(1)) > 0) & np.isfinite(z[sl])
                row["ref_fallback"] = True
            near = cv2.dilate(Cs.astype(np.uint8), _disk(30)) > 0
            if (R & near).sum() >= 60:
                R &= near
            f, o = dsm_features(z[sl], Cs, R, X[sl], Y[sl])
        else:
            f = dict(n_cells=int(C.sum()))
        row.update(f)
        pad = 8
        mi, offi = array_mask(lab, lj, bb, pad=pad)
        crop = ctx["img"][offi[0]:offi[0] + mi.shape[0], offi[1]:offi[1] + mi.shape[1]]
        row.update(image_features(crop, mi, axis_hint=f.get("axis_az_refined"), period_hint=f.get("period_m")))
        row.update(classify(row))
        rows.append(row)
        if keep_debug:
            dbg.append(dict(mask=mi, off=offi, C=C, o=o, sl=sl, shift=sh))
    debug = dict(ctx=ctx, z=z, db=db, X=X, Y=Y, arrays=dbg) if keep_debug else None
    return rows, debug


# thresholds (tuned on the pilot, see report)
T = dict(
    min_core=24,          # >= 24 interior AHN cells (~6 m2) to attempt an orientation
    axis_R=0.45,          # axial coherence of DSM gradients
    fve=0.10,             # periodogram peak (share of residual variance at the row period)
    a3_sf=0.20,           # |folded-profile asymmetry| at or above which rows are single-facing
    a3_ew=0.12,           # ... at or below which they are east-west tents
    p_ew_min=2.0,         # an east-west tent pair needs 2 x module width (>= 1.0 m) x cos(tilt) + gaps: shorter
                          # periods are single-facing rows (one landscape module + gap)
    a3_sign=0.15,         # minimum |asymmetry| to take a single-facing facing from the profile (else south prior)
    partial_lo=0.25,      # bare-block share above which a resolved array is flagged partly absent in AHN
    roof_sigma_max=0.10,  # plain-roof reference with a larger robust sigma is unreliable (other levels)
    axis_R_periodic=0.30, # weaker axis coherence accepted when the row period is strong (fve >= fve_strong)
    fve_strong=0.30,
    flush_slope=3.0,      # locally smooth surface sloped >= 3 deg: panels flush on a low-pitch roof
    guard_shift=1.0,      # misregistration guard: raised surface within this shift (m)
    min_pp=0.05,          # folded-profile peak-to-peak (m) below which a period is not a rack signal
    absent_block_frac=0.75,  # share of bare-roof 4 x 4 m blocks above which the whole array is absent
    absent_elev=0.07,     # median PV-cell height above the plain-roof plane (m)
    absent_sigma=0.03,    # robust sigma of de-trended PV cells (m) for a smooth surface
)


# Tilt calibration against per-face plane fits on raw AHN points (LAZ study 6 Oct 2026, 726 arrays on
# one AHN5-2023 sheet, one AHN5-2024 sheet and three AHN6-2025 tiles; flat_orientation_laz.py):
# true tilt = a + b * DSM tilt (Theil-Sen), per mount type and year-independent. Leave-one-file-out median
# absolute error 1.2 deg (E-W) / 1.3 deg (single-facing); no consistent AHN-year effect (per-file bias
# within +-0.8 deg except one 12-array tile), so the earlier per-year scaling (1.33/1.10/1.0) was dropped.
# East-west: DSM = harmonic tent amplitude (tilt_h1); single-facing: panel-face lobe slope.
TILT_CAL = {"east_west": (3.75, 0.81), "single_facing": (6.32, 0.888)}


def _conf(x, lo, hi):
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def _nan(x):
    return x is None or (isinstance(x, float) and not np.isfinite(x))


def classify(f, t=T):
    """Mount type, facing, tilt and confidence from the per-array features (pure function of the row)."""
    out = dict(mount_type="flat_or_unresolved", facing_az=np.nan, facing_az2=np.nan, row_axis_az=np.nan,
               tilt_deg=np.nan, confidence=0.0, reason="")
    n = f.get("n_core", 0) or 0
    if _nan(n) or n < 8:
        out["reason"] = "too_few_cells"
        return out
    ax = f.get("axis_az_refined", np.nan)
    R = f.get("axis_R", 0.0)
    fve = f.get("period_fve", 0.0)
    sig = f.get("pv_sigma", np.nan)
    rsig = f.get("roof_sigma", np.nan)
    elev = f.get("elev_m", np.nan)
    has_ref = not _nan(rsig) and not _nan(elev) and rsig <= t["roof_sigma_max"]
    R_min = t["axis_R_periodic"] if fve >= t["fve_strong"] else t["axis_R"]
    pp = f.get("fold_pp", np.nan)
    structured = R >= R_min and fve >= t["fve"] and (_nan(pp) or pp >= t["min_pp"])
    smooth = sig < t["absent_sigma"]
    sb = f.get("smooth_block_frac", np.nan)
    if has_ref and not _nan(sb) and sb >= t["absent_block_frac"] and abs(elev) < t["absent_elev"]:
        out.update(mount_type="absent_in_ahn", reason="bare_roof_blocks", ahn_absent_frac=float(sb),
                   confidence=0.5 + 0.5 * _conf(sb, t["absent_block_frac"], 1.0) * _conf(n, 8, 60))
        return out
    # flush panels on a low-pitch roof that 3DBAG models as flat: locally smooth, but sloped
    gm = f.get("grad_med", np.nan)
    ps = f.get("pv_plane_slope_deg", np.nan)
    if smooth and not structured and not _nan(ps) and ps >= t["flush_slope"]:
        out.update(mount_type="single_facing", facing_az=f.get("pv_plane_az", np.nan), tilt_deg=ps,
                   row_axis_az=np.nan, reason="flush_on_sloped_roof", confidence=0.5 * _conf(n, 8, 100))
        return out
    if smooth and not structured and not _nan(gm) and gm >= math.tan(math.radians(t["flush_slope"])) and R >= 0.6:
        ps_ = f.get("pos_share", 0.5)
        tilt = float(np.degrees(np.arctan(gm)))
        if 0.3 <= ps_ <= 0.7:       # two halves (gable / barrel): dual facing
            f1, f2 = sorted([ax % 360, (ax + 180) % 360], key=lambda v: angdiff(v, 90))
            out.update(mount_type="east_west", facing_az=float(f1), facing_az2=float(f2), tilt_deg=tilt,
                       reason="flush_on_sloped_roof", confidence=0.5 * _conf(n, 8, 100))
        else:
            out.update(mount_type="single_facing", facing_az=float(ax % 360 if ps_ > 0.5 else (ax + 180) % 360), tilt_deg=tilt,
                       reason="flush_on_sloped_roof", confidence=0.5 * _conf(n, 8, 100))
        return out
    # panels missing from the DSM: smooth, no orientation, not raised above the plain roof
    if smooth and not structured:
        eb = f.get("elev_shift_best", np.nan)
        dsh = math.hypot(f.get("shift_best_dx", 0) or 0, f.get("shift_best_dy", 0) or 0)
        if has_ref and abs(elev) < t["absent_elev"] and not _nan(eb) and eb >= t["absent_elev"] + 0.05 and dsh <= t["guard_shift"]:
            out.update(reason="smooth_but_raised_nearby", confidence=0.2)   # PV mask probably misregistered
            return out
        if has_ref and abs(elev) < t["absent_elev"]:
            out.update(mount_type="absent_in_ahn", reason="smooth_at_roof_level",
                       confidence=0.5 + 0.5 * _conf(t["absent_elev"] - abs(elev), 0, t["absent_elev"]) * _conf(n, 8, 60))
            return out
        if not has_ref:
            out.update(mount_type="absent_in_ahn", reason="smooth_no_reference", confidence=0.35 * _conf(n, 8, 60))
            return out
        out.update(reason="smooth_raised", confidence=0.3)   # raised but untextured: flat-lying panels or roof change
        return out
    if n < t["min_core"] or R < R_min:
        out["reason"] = "no_dominant_axis" if n >= t["min_core"] else "small"
        return out
    out["row_axis_az"] = float((ax + 90) % 180)
    c_axis = _conf(R, t["axis_R"], 0.8) * _conf(n, t["min_core"], 200)
    a3 = f.get("A3", np.nan)
    agree = f.get("A3_agree", 1.0)
    kind = None
    P = f.get("period_m", np.nan)
    if fve >= t["fve"] and not _nan(a3) and not _nan(P) and P < t["p_ew_min"]:
        # too short for an east-west pair: single-facing rows; facing from the profile asymmetry,
        # else from the slope skew, else the axis direction nearer south (prior, low confidence)
        reason = "short_period"
        c_per = _conf(fve, t["fve"], 0.4)
        sgn, strength = np.sign(a3), _conf(abs(a3), 0.0, 0.4)
        kind = "single_facing"
    elif fve >= t["fve"] and not _nan(a3):
        if abs(a3) >= t["a3_sf"] and agree >= 0.7:
            kind, sgn, strength = "single_facing", np.sign(a3), _conf(abs(a3), t["a3_sf"], 0.5)
        elif abs(a3) <= t["a3_ew"]:
            kind, strength = "east_west", _conf(t["a3_ew"] - abs(a3), 0, t["a3_ew"])
        reason = "folded_profile"
        c_per = _conf(fve, t["fve"], 0.4)
    else:                                   # no resolved period: no mount type (cell slope skew is unreliable)
        reason = "no_period"
        c_per = 0.0
    out["facing_src"] = ""
    if kind == "single_facing":
        # facing: the profile asymmetry when strong (86-87 % agreement with the south half on the pilot),
        # else the axis direction nearer south (NL single-facing rows face SE..SW)
        if abs(a3) >= t["a3_sign"] and agree >= 0.6:
            out["facing_src"] = "profile"
        else:
            sgn = 1.0 if angdiff(ax % 360, 180) < 90 or (angdiff(ax % 360, 180) == 90 and ax % 360 > 180) else -1.0
            strength = 0.0
            out["facing_src"] = "south_prior"
        face = ax % 360 if sgn > 0 else (ax + 180) % 360
        lobe = f.get("slope_pos_med") if sgn > 0 else f.get("slope_neg_med")
        out.update(mount_type="single_facing", facing_az=float(face), tilt_deg=lobe if not _nan(lobe) else np.nan,
                   confidence=float(c_axis * (0.5 + 0.5 * strength) * (0.6 + 0.4 * c_per)), reason=reason)
    elif kind == "east_west":
        f1, f2 = sorted([ax % 360, (ax + 180) % 360], key=lambda v: angdiff(v, 90))
        out.update(mount_type="east_west", facing_az=float(f1), facing_az2=float(f2), tilt_deg=f.get("tilt_h1", np.nan),
                   confidence=float(c_axis * (0.5 + 0.5 * strength) * (0.5 + 0.5 * c_per)), reason=reason)
    else:
        out.update(reason="ambiguous_" + reason, confidence=0.2)
    out["ahn_absent_frac"] = float(sb) if not _nan(sb) else np.nan
    out["tilt_deg_raw"] = out["tilt_deg"]
    if out["reason"] != "flush_on_sloped_roof" and not _nan(out["tilt_deg"]) and out["mount_type"] in TILT_CAL:
        a, b = TILT_CAL[out["mount_type"]]
        out["tilt_deg"] = float(np.clip(a + b * out["tilt_deg"], 0.0, 45.0))
    if out["mount_type"] in ("east_west", "single_facing") and not _nan(sb) and sb >= t["partial_lo"]:
        out["reason"] += "+partly_absent"
        out["confidence"] *= (1 - sb)
    return out


# ----------------------------------------------------------------------------- rendering

def _put(img, lines, org=(6, 16), scale=0.45):
    for i, t in enumerate(lines):
        y = org[1] + i * int(22 * scale / 0.45)
        cv2.putText(img, t, (org[0], y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t, (org[0], y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _crop_img(img, bounds_img, cb, size):
    """Crop RGB (8 cm, bounds_img) to geographic box cb (minx, miny, maxx, maxy), resized to size x size."""
    c0 = int(round((cb[0] - bounds_img[0]) / GSD)); c1 = int(round((cb[2] - bounds_img[0]) / GSD))
    r0 = int(round((bounds_img[3] - cb[3]) / GSD)); r1 = int(round((bounds_img[3] - cb[1]) / GSD))
    H, W = img.shape[:2]
    pad = max(0, -c0, -r0, c1 - W, r1 - H)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        c0, c1, r0, r1 = c0 + pad, c1 + pad, r0 + pad, r1 + pad
    return cv2.resize(np.ascontiguousarray(img[r0:r1, c0:c1]), (size, size), interpolation=cv2.INTER_AREA if c1 - c0 > size else cv2.INTER_CUBIC)


def _crop_cells(a, db, cb, size, interp=cv2.INTER_NEAREST):
    c0 = int(round((cb[0] - db[0]) / RES)); c1 = int(round((cb[2] - db[0]) / RES))
    r0 = int(round((db[3] - cb[3]) / RES)); r1 = int(round((db[3] - cb[1]) / RES))
    H, W = a.shape[:2]
    pad = max(0, -c0, -r0, c1 - W, r1 - H)
    if pad:
        a = np.pad(a, [(pad, pad), (pad, pad)] + [(0, 0)] * (a.ndim - 2))
        c0, c1, r0, r1 = c0 + pad, c1 + pad, r0 + pad, r1 + pad
    return cv2.resize(np.ascontiguousarray(a[r0:r1, c0:c1]), (size, size), interpolation=interp)


def _profile_panel(o, row, ctx_img, mask, bounds_img, sh, size):
    """Phase-folded DSM residual (white) and image grey (orange) over two periods along the facing axis.
    x axis: distance along axis_az_refined (arrow = that direction); the class arrow shows the facing."""
    pan = np.zeros((size, size, 3), np.uint8) + 25
    P = row.get("period_m")
    if o.get("u") is None or not P or not np.isfinite(P):
        return pan
    u, rv = o["u"], o["rv"]
    nb = 24
    ph = np.floor((u % P) / P * nb).astype(int)
    prof = np.bincount(ph, weights=rv, minlength=nb) / np.maximum(1, np.bincount(ph, minlength=nb))
    # image grey folded with the same axis/period; u origin differs (mosaic vs true) -> shift by displacement
    a = math.radians(row["axis_az_refined"])
    m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    rr, cc = np.nonzero(m)
    if len(rr) > 60000:
        k = np.random.default_rng(0).choice(len(rr), 60000, replace=False)
        rr, cc = rr[k], cc[k]
    g = cv2.cvtColor(ctx_img, cv2.COLOR_RGB2GRAY).astype(np.float32)[rr, cc]
    xs = bounds_img[0] + (cc + 0.5) * GSD - sh[0] - o["xc"]
    ys = bounds_img[3] - (rr + 0.5) * GSD - sh[1] - o["yc"]
    ui = xs * math.sin(a) + ys * math.cos(a)
    phi = np.floor((ui % P) / P * nb).astype(int)
    gp = np.bincount(phi, weights=g, minlength=nb) / np.maximum(1, np.bincount(phi, minlength=nb))
    x0, x1, y0, y1 = 30, size - 10, 60, size - 40
    def plot(vals, lo, hi, col):
        v2 = np.concatenate([vals, vals])
        pts = [(int(x0 + (x1 - x0) * (i + 0.5) / (2 * nb)), int(y1 - (y1 - y0) * (vv - lo) / max(1e-9, hi - lo))) for i, vv in enumerate(v2)]
        cv2.polylines(pan, [np.array(pts, np.int32)], False, col, 2, cv2.LINE_AA)
    lo, hi = min(prof.min(), -0.05), max(prof.max(), 0.05)
    plot(prof, lo - 0.02, hi + 0.02, (255, 255, 255))
    plot(gp, gp.min() - 2, gp.max() + 2, (255, 160, 40))
    cv2.arrowedLine(pan, (x0, size - 20), (x0 + 60, size - 20), (200, 200, 200), 2, tipLength=0.3)
    _put(pan, [f"along {row['axis_az_refined']:.0f} deg ->  2 periods = {2 * P:.2f} m",
               f"DSM p-p {prof.max() - prof.min():.2f} m (white), image grey (orange)"], org=(6, 16), scale=0.42)
    return pan


def render_array(debug, j, row, path, size=400, zoom_m=7.0):
    ctx, z, db = debug["ctx"], debug["z"], debug["db"]
    d = debug["arrays"][j]
    C, sh = d["C"], d["shift"]
    o = dict(d["o"])
    if d["sl"] is not None:
        for key in ("resid", "gx", "gy", "core"):
            if o.get(key) is not None:
                full_ = np.zeros(z.shape, bool) if key == "core" else np.full(z.shape, np.nan, np.float32)
                full_[d["sl"]] = o[key]
                o[key] = full_
    mask_full = np.zeros(ctx["img"].shape[:2], bool)
    mo = d["off"]
    mask_full[mo[0]:mo[0] + d["mask"].shape[0], mo[1]:mo[1] + d["mask"].shape[1]] = d["mask"]
    d = dict(d, mask=mask_full)
    ys, xs = np.nonzero(C) if C.any() else np.nonzero(d["mask"])
    if C.any():
        tb = (db[0] + xs.min() * RES, db[3] - (ys.max() + 1) * RES, db[0] + (xs.max() + 1) * RES, db[3] - ys.min() * RES)
    else:
        b = ctx["bounds"]
        tb = (b[0] + xs.min() * GSD - sh[0], b[3] - ys.max() * GSD - sh[1], b[0] + xs.max() * GSD - sh[0], b[3] - ys.min() * GSD - sh[1])
    cx, cy = (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2
    half = max(tb[2] - tb[0], tb[3] - tb[1]) / 2 + 3.0
    box = (cx - half, cy - half, cx + half, cy + half)
    if o.get("core") is not None and o["core"].any():
        core = o["core"]
        dist = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 3)
        zy, zx = np.unravel_index(np.argmax(dist), dist.shape)
        zc = (db[0] + (zx + 0.5) * RES, db[3] - (zy + 0.5) * RES)
    else:
        zc = (cx, cy)
    zb = (zc[0] - zoom_m / 2, zc[1] - zoom_m / 2, zc[0] + zoom_m / 2, zc[1] + zoom_m / 2)
    img = ctx["img"].copy()
    cnts, _ = cv2.findContours(d["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    over = img.copy()
    cv2.drawContours(over, cnts, -1, (255, 40, 40), max(1, int(round(2 * half / GSD / size))))
    shb = lambda bb: (bb[0] + sh[0], bb[1] + sh[1], bb[2] + sh[0], bb[3] + sh[1])  # true -> mosaic
    p_img = _crop_img(over, ctx["bounds"], shb(box), size)
    # zoom box outline on the overview
    zx0 = int((zb[0] - box[0]) / (2 * half) * size); zx1 = int((zb[2] - box[0]) / (2 * half) * size)
    zy0 = int((box[3] - zb[3]) / (2 * half) * size); zy1 = int((box[3] - zb[1]) / (2 * half) * size)
    cv2.rectangle(p_img, (zx0, zy0), (zx1, zy1), (255, 255, 0), 1)
    p_zimg = _crop_img(img, ctx["bounds"], shb(zb), size)
    r = o.get("resid")
    if r is None:
        r = np.full(z.shape, np.nan)
    if o.get("roof") is not None:
        c = o["roof"]
        full = z - (c[0] + c[1] * (debug["X"] - o["xc"]) + c[2] * (debug["Y"] - o["yc"]))
        lo, hi = -0.2, 0.8
    else:
        full = r
        lo, hi = -0.4, 0.4
    v = np.clip((full - lo) / (hi - lo), 0, 1)
    v = np.where(np.isfinite(v), v, 0)
    cm = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[..., ::-1]
    edge = (C.astype(np.uint8) - cv2.erode(C.astype(np.uint8), np.ones((3, 3), np.uint8))) > 0
    cm2 = cm.copy()
    cm2[edge] = (255, 40, 40)
    p_dsm = _crop_cells(cm2, db, box, size)
    vz = np.clip((r - np.nanpercentile(r, 2)) / max(1e-6, np.nanpercentile(r, 98) - np.nanpercentile(r, 2)), 0, 1) if np.isfinite(r).any() else np.zeros(z.shape)
    vz = np.where(np.isfinite(vz), vz, 0)
    cmz = cv2.applyColorMap((vz * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[..., ::-1]
    p_zdsm = _crop_cells(cmz, db, zb, size)
    gx, gy = o.get("gx"), o.get("gy")
    asp = np.zeros(z.shape + (3,), np.uint8)
    if gx is not None:
        ok = np.isfinite(gx) & np.isfinite(gy)
        azm = (np.degrees(np.arctan2(-gx, -gy)) % 360)
        sl = np.degrees(np.arctan(np.hypot(gx, gy)))
        hsv = np.zeros(z.shape + (3,), np.uint8)
        hsv[..., 0] = np.where(ok, azm / 2, 0).astype(np.uint8)
        hsv[..., 1] = 255
        hsv[..., 2] = np.where(ok, np.clip(sl / 20, 0, 1) * 255, 0).astype(np.uint8)
        asp = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    p_asp = _crop_cells(asp, db, box, size)
    for a_, lab in ((0, "N"), (90, "E"), (180, "S"), (270, "W")):
        hsv1 = np.uint8([[[a_ / 2, 255, 255]]])
        col = tuple(int(v_) for v_ in cv2.cvtColor(hsv1, cv2.COLOR_HSV2RGB)[0, 0])
        px = int(size - 40 + 22 * math.sin(math.radians(a_))); py = int(40 - 22 * math.cos(math.radians(a_)))
        cv2.putText(p_asp, lab, (px - 5, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2, cv2.LINE_AA)
    # facing arrow(s) on the aspect panel
    for key in ("facing_az", "facing_az2"):
        fa = row.get(key)
        if fa is not None and np.isfinite(fa):
            c0 = (size // 2, size // 2)
            c1 = (int(c0[0] + 60 * math.sin(math.radians(fa))), int(c0[1] - 60 * math.cos(math.radians(fa))))
            cv2.arrowedLine(p_asp, c0, c1, (255, 255, 255), 2, tipLength=0.25)
    p_prof = _profile_panel(o, row, ctx["img"], d["mask"], ctx["bounds"], sh, size)
    g = lambda k, fmt="{:.2f}": (fmt.format(row[k]) if row.get(k) is not None and not (isinstance(row[k], float) and not np.isfinite(row[k])) else "-")
    lines = [f"{row['pand_id']} a{row['array']}  {row['area_m2']:.0f} m2  AHN{row.get('ahn_version')} {row.get('ahn_year')}   "
             f"CLASS {row.get('mount_type')}  conf {g('confidence')}  facing {g('facing_az', '{:.0f}')}/{g('facing_az2', '{:.0f}')}  tilt {g('tilt_deg', '{:.1f}')}",
             f"axis dsm {g('axis_az_refined', '{:.0f}')} img {g('img_axis_fft', '{:.0f}')} R {g('axis_R')}/{g('img_axis_R')}  "
             f"period dsm {g('period_m')} ({g('period_fve')}) img {g('imgdsm_period_m')} ({g('imgdsm_period_fve')})  qskew {g('s_qskew', '{:+.2f}')} h2/h1 {g('h21')}",
             f"elev {g('elev_m')} pv_sig {g('pv_sigma', '{:.3f}')} roof_sig {g('roof_sigma', '{:.3f}')} grad {g('grad_med', '{:.3f}')}/{g('roof_grad_med', '{:.3f}')} "
             f"cells {row.get('n_core', 0)} fill {g('mask_fill')}  overview {2 * half:.0f} m, zoom {zoom_m:.0f} m (yellow box)",
             "top: 2026 image (mosaic) | DSM rel. roof -0.2..0.8 m (true pos.) | aspect hue=facing (N red,E yellow-green,S cyan,W blue), bright=slope 0-20",
             "bottom: zoom image | zoom DSM (stretched) | folded profile"]
    txt = np.zeros((118, 3 * size, 3), np.uint8) + 30
    _put(txt, lines, scale=0.45)
    top = np.concatenate([p_img, p_dsm, p_asp], 1)
    bot = np.concatenate([p_zimg, p_zdsm, p_prof], 1)
    out = np.concatenate([top, bot, txt], 0)
    Image.fromarray(out).save(path)
    return path


# ----------------------------------------------------------------------------- 3DBAG azimuth convention

def pitched_plane_check(bounds, min_area=15.0, min_slope=15.0, max_slope=60.0, erode_m=0.5):
    """Fit a plane to the AHN DSM inside each pitched 3DBAG LoD2.2 plane (true position, eroded) and
    compare its downslope azimuth / slope with b3_azimut / b3_hellingshoek."""
    sc = scene(bounds, margin=0)
    db = snap(bounds, pad=2.0)
    z, src, yr = read_dsm(db)
    X, Y = grid_xy(db, z.shape)
    rows = []
    for pid, r in sc.items():
        for pl in r["planes"]:
            g = pl["geometry"]
            if pl["slope_deg"] is None or not (min_slope <= pl["slope_deg"] <= max_slope) or g.area < min_area:
                continue
            ge = g.buffer(-erode_m)
            if ge.is_empty or ge.area < 4:
                continue
            m = plane_cells([ge], db, z.shape) & np.isfinite(z)
            if m.sum() < 12:
                continue
            xc, yc = X[m].mean(), Y[m].mean()
            coef, sig, ok = robust_plane(X[m] - xc, Y[m] - yc, z[m], floor=0.05)
            gx, gy = coef[1], coef[2]
            rows.append(dict(pand_id=pid, area=g.area, n=int(m.sum()), slope_3dbag=pl["slope_deg"], az_3dbag=pl["azimuth_deg"],
                             slope_dsm=float(np.degrees(np.arctan(np.hypot(gx, gy)))),
                             az_dsm_downslope=float(np.degrees(np.arctan2(-gx, -gy)) % 360), sigma=float(sig),
                             ahn_year=int(np.bincount(yr[m][yr[m] > 0]).argmax()) if (yr[m] > 0).any() else 0))
    d = pd.DataFrame(rows)
    if len(d):
        d["d_az_downslope"] = [(a - b + 180) % 360 - 180 for a, b in zip(d.az_3dbag, d.az_dsm_downslope)]
        d["d_slope"] = d.slope_3dbag - d.slope_dsm
    return d


# ----------------------------------------------------------------------------- CLI

def candidates(tx, ty, prob_dir, min_area=2.0):
    """Flat-roof PV buildings of one tile from the national per-BAG features (cs_area_phys/cs_area < 1.03)."""
    p = Path(prob_dir) / f"{tx}_{ty}.parquet"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_parquet(p, columns=["pand_id", "x", "y", "has_lod22", "cs_area", "cs_area_phys", "footprint_m2", "greenhouse"])
    if not len(d):
        return d
    d = d[d.has_lod22 & ~d.greenhouse & (d.cs_area >= min_area)]
    return d[(d.cs_area_phys / d.cs_area) < 1.03]


def run_tile(args):
    tx, ty, prob_dir, out, min_area, render_p, render_min, seed = args
    os.environ.setdefault("GDAL_CACHEMAX", "256")
    import warnings
    warnings.filterwarnings("ignore")
    Image.MAX_IMAGE_PIXELS = None
    cv2.setNumThreads(1)
    out = Path(out)
    dst = out / f"{tx}_{ty}.parquet"
    if dst.exists():
        return dict(tile=f"{tx}_{ty}", skipped=True)
    t0 = time.time()
    cand = candidates(tx, ty, prob_dir, min_area)
    probs = ProbTiles(prob_dir, max_tiles=3)
    rng = np.random.default_rng(seed + tx * 7 + ty)
    rows, nerr = [], 0
    for r in cand.itertuples():
        try:
            sc0 = scene((r.x - 1, r.y - 1, r.x + 1, r.y + 1), margin=0)
            if r.pand_id not in sc0:
                continue
            want = render_p > 0 and rng.random() < render_p
            t1 = time.time()
            rs, dbg = analyse_building(r.pand_id, sc0[r.pand_id]["footprint"], probs, keep_debug=want)
            for j, row in enumerate(rs):
                row.update(tile=f"{tx}_{ty}", bldg_cs_area=float(r.cs_area), footprint_m2=float(r.footprint_m2),
                           t_bldg=round(time.time() - t1, 2))
                if want and row["area_m2"] >= render_min:
                    (out / "renders").mkdir(exist_ok=True, parents=True)
                    row["render"] = render_array(dbg, j, row, out / "renders" / f"{row['pand_id']}_{j}.png")
            rows += rs
        except Exception as e:  # noqa: BLE001 - recorded per building
            nerr += 1
            rows.append(dict(pand_id=r.pand_id, tile=f"{tx}_{ty}", error=repr(e)[:300]))
    df = pd.DataFrame(rows)
    if "render" in df:
        df["render"] = df["render"].astype(str)
    df.to_parquet(dst, index=False)
    return dict(tile=f"{tx}_{ty}", n_bldg=len(cand), n_rows=len(df), errors=nerr, t=round(time.time() - t0, 1))


def run(tiles, prob_dir, out, workers=4, min_area=2.0, render_p=0.0, render_min=10.0, seed=0):
    """Flat-roof orientation for a list of tiles (<= 4 workers: memory / IO pressure)."""
    import multiprocessing as mp
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(tx, ty, str(prob_dir), str(out), min_area, render_p, render_min, seed) for tx, ty in tiles]
    log = open(out / "progress.jsonl", "a")
    workers = max(1, min(4, workers))
    if workers == 1:
        it = map(run_tile, jobs)
    else:
        pool = mp.get_context("forkserver").Pool(workers, maxtasksperchild=4)
        it = pool.imap_unordered(run_tile, jobs)
    for res in it:
        log.write(json.dumps(res) + "\n")
        log.flush()
        print(res, flush=True)
