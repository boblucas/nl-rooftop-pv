"""LAZ calibration of the flat-roof DSM tilt (optional; needs `pip install nlpv[laz]` and AHN point clouds).

Per-face plane fits on raw AHN points for the flat-roof arrays found by `orientation.flat`:
  1. cells:  the arrays' true-position AHN cells (PV cover >= 75 % on a flat plane, plus the 1 m-inner
             subset) and plain-roof reference cells, exactly as in flat.analyse_building;
  2. points: one chunked pass over a LAZ file keeping only points in those 0.5 m cells
             (sorted-key lookup; never loads the whole file);
  3. faces:  per array, the row axis and period from the points themselves (1-harmonic periodogram over
             axes, 3-harmonic period refinement) and the folded point profile across the rows
             (asymmetry pf_A3 -> mount type and facing, classify_points); per 3-6 m window along the
             rows a median cross-row profile gives ridges/valleys, and a plane is fitted robustly to
             the points of the central 60 % of each flank -> panel tilt (unbiased on synthetic racks).
`fit_tilt_calibration` turns the matched arrays into the affine DSM tilt correction used by
flat.TILT_CAL (2026: east-west 3.75 + 0.81 x DSM, single-facing 6.32 + 0.888 x DSM).
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import flat as fo

RES = fo.RES
KEY_SHIFT = 21


def cell_keys(ix, iy):
    return (np.asarray(ix, np.int64) << KEY_SHIFT) | np.asarray(iy, np.int64)


# ----------------------------------------------------------------------------- 1. cells

def building_cells(pid, footprint, probs):
    """Cells per array of one building: list of dict(array, keys, kind) with kind 1 = inner PV cell,
    0 = other PV cell (cover >= .75 on a flat plane), 2 = plain-roof reference cell."""
    ctx = fo.building_context(pid, footprint, probs)
    if ctx is None:
        return []
    lab, arrays = fo.flat_arrays(ctx)
    if not arrays:
        return []
    db = fo.snap(ctx["bounds"], pad=4.0)
    shape = (int(round((db[3] - db[1]) / RES)), int(round((db[2] - db[0]) / RES)))
    planes = ctx["planes"]
    flat_ids = [i for i, pl in enumerate(planes, 1) if pl["slope_deg"] is not None and pl["slope_deg"] < fo.FLAT_SLOPE]
    flat_true = fo.plane_cells([planes[i - 1]["geometry"] for i in flat_ids], db, shape)
    flat_inner = np.zeros(shape, bool)
    for i in flat_ids:
        flat_inner |= cv2.erode(fo.plane_cells([planes[i - 1]["geometry"]], db, shape).astype(np.uint8), fo._disk(2)) > 0
    pv_all = (ctx["prob"] >= fo.P_PV) & (ctx["pmap"] > 0)
    cov_all = fo.to_true_cells(ctx, pv_all, db, shape)
    pv_excl = cv2.dilate((cov_all > 0.05).astype(np.uint8), fo._disk(3)) > 0
    ix0 = int(round(db[0] / RES))
    iy_top = int(round(db[3] / RES))
    out = []
    for j, (lj, bb) in enumerate(arrays):
        m, off = fo.array_mask(lab, lj, bb)
        cov = fo.to_true_cells(ctx, m, db, shape, off)
        C0 = (cov >= fo.COVER) & flat_true
        if not C0.any():
            continue
        C = C0 & flat_inner
        pl_ids = np.bincount(ctx["pmap"][off[0]:off[0] + m.shape[0], off[1]:off[1] + m.shape[1]][m], minlength=len(planes) + 1)
        p_main = int(np.argmax(pl_ids[1:]) + 1)
        Pm = fo.plane_cells([planes[p_main - 1]["geometry"]], db, shape)
        R = (cv2.erode(Pm.astype(np.uint8), fo._disk(2)) > 0) & ~pv_excl
        ring = (cv2.dilate(C0.astype(np.uint8), fo._disk(10)) > 0)
        if (R & ring).sum() >= 40:
            R &= ring
        keys, kinds = [], []
        for arr, kind in ((C0 & ~C, 0), (C, 1), (R, 2)):
            rr, cc = np.nonzero(arr)
            keys.append(cell_keys(ix0 + cc, iy_top - rr - 1))
            kinds.append(np.full(len(rr), kind, np.int8))
        out.append(dict(pand_id=pid, array=j, keys=np.concatenate(keys), kinds=np.concatenate(kinds),
                        n_c0=int(C0.sum()), n_c=int(C.sum()), n_r=int(R.sum())))
    return out


# ----------------------------------------------------------------------------- 2. points

def extract_points(laz_path, keys, uids, kinds, chunk=4_000_000, log=None):
    """One pass over the LAZ file; returns a dict of arrays for points whose 0.5 m cell is in `keys`."""
    import laspy
    order = np.argsort(keys, kind="stable")
    keys, uids, kinds = keys[order], uids[order], kinds[order]
    uk, first = np.unique(keys, return_index=True)          # a cell listed twice keeps its first owner
    uids, kinds = uids[first], kinds[first]
    ixs, iys = uk >> KEY_SHIFT, uk & ((1 << KEY_SHIFT) - 1)
    bx0, bx1 = ixs.min() * RES, (ixs.max() + 1) * RES
    by0, by1 = iys.min() * RES, (iys.max() + 1) * RES
    cols = dict(x=[], y=[], z=[], cls=[], ret=[], nret=[], inten=[], psid=[], uid=[], kind=[])
    n_seen = 0
    t0 = time.time()
    with laspy.open(laz_path) as f:
        for pts in f.chunk_iterator(chunk):
            n_seen += len(pts)
            x = np.asarray(pts.x); y = np.asarray(pts.y)
            sel = (x >= bx0) & (x < bx1) & (y >= by0) & (y < by1)
            if not sel.any():
                continue
            idx = np.nonzero(sel)[0]
            k = cell_keys(np.floor(x[idx] / RES).astype(np.int64), np.floor(y[idx] / RES).astype(np.int64))
            pos = np.searchsorted(uk, k)
            pos = np.minimum(pos, len(uk) - 1)
            hit = uk[pos] == k
            if not hit.any():
                continue
            idx, pos = idx[hit], pos[hit]
            cols["x"].append(x[idx]); cols["y"].append(y[idx])
            cols["z"].append(np.asarray(pts.z)[idx].astype(np.float64))
            cols["cls"].append(np.asarray(pts.classification)[idx].astype(np.uint8))
            cols["ret"].append(np.asarray(pts.return_number)[idx].astype(np.uint8))
            cols["nret"].append(np.asarray(pts.number_of_returns)[idx].astype(np.uint8))
            cols["inten"].append(np.asarray(pts.intensity)[idx].astype(np.uint16))
            cols["psid"].append(np.asarray(pts.point_source_id)[idx].astype(np.uint16))
            cols["uid"].append(uids[pos]); cols["kind"].append(kinds[pos])
            if log is not None:
                log(f"{n_seen / 1e6:.0f} M points read, {sum(len(a) for a in cols['x'])} kept, {time.time() - t0:.0f} s")
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}


# ----------------------------------------------------------------------------- 3. faces

def _hk_power(u, r, periods, harmonics=(1,)):
    out = np.zeros(len(periods))
    for i0 in range(0, len(periods), 64):
        w = 2 * np.pi / periods[i0:i0 + 64]
        for k in harmonics:
            ph = np.outer(k * w, u)
            out[i0:i0 + 64] += (np.cos(ph) @ r) ** 2 + (np.sin(ph) @ r) ** 2
    return out / max(1, len(u))


def point_axis_period(x, y, z, periods=np.arange(1.2, 6.01, 0.02), max_pts=3000, rng=None):
    """Row-normal axis (deg, mod 180) and fundamental period from the points: 1-harmonic periodogram over
    axes (5 deg, then +-4 deg at 1 deg), period refined with 3 harmonics within +-15 % (sharper for
    sawtooth rows; a 3-harmonic search over all periods would alias to 2x/3x multiples).
    Returns (axis, period, variance share of the fundamental)."""
    rng = rng or np.random.default_rng(0)
    if len(z) > max_pts:
        k = rng.choice(len(z), max_pts, replace=False)
        x, y, z = x[k], y[k], z[k]
    coef, sig, ok = fo.robust_plane(x - x.mean(), y - y.mean(), z, floor=0.25)
    r = z - (coef[0] + coef[1] * (x - x.mean()) + coef[2] * (y - y.mean()))
    r = np.clip(r - np.median(r), -1, 1)
    ss = float((r ** 2).sum()) / len(r)
    best = (-1, 0.0, 2.0)
    for a in np.arange(0, 180, 5.0):
        ar = math.radians(a)
        p = _hk_power(x * math.sin(ar) + y * math.cos(ar), r, periods[::2])
        i = int(np.argmax(p))
        if p[i] > best[0]:
            best = (p[i], a, periods[::2][i])
    a0 = best[1]
    for a in np.arange(a0 - 4, a0 + 4.1, 1.0):
        ar = math.radians(a)
        p = _hk_power(x * math.sin(ar) + y * math.cos(ar), r, periods)
        i = int(np.argmax(p))
        if p[i] > best[0]:
            best = (p[i], a, periods[i])
    ar = math.radians(best[1])
    u = x * math.sin(ar) + y * math.cos(ar)
    grid = best[2] * (1 + np.linspace(-0.15, 0.15, 61))
    P = float(grid[int(np.argmax(_hk_power(u, r, grid, (1, 2, 3))))])
    return float(best[1] % 180), P, float(2 * best[0] / (len(r) * ss)) if ss > 0 else 0.0   # share of residual variance


def _robust_lin(A, z, iters=3, floor=0.02):
    ok = np.ones(len(z), bool)
    coef = None
    for _ in range(iters):
        if ok.sum() < A.shape[1] + 3:
            return None, None, ok
        coef, *_ = np.linalg.lstsq(A[ok], z[ok], rcond=None)
        r = z - A @ coef
        s = 1.4826 * np.median(np.abs(r[ok] - np.median(r[ok])))
        ok = np.abs(r) < 2.5 * max(s, floor)
    r = z - A @ coef
    return coef, float(np.sqrt(np.mean(r[ok] ** 2))), ok


def face_fits(x, y, z, axis_deg, period, win_len=None, bin_m=0.08):
    """Per-face plane fits along the rows. Returns a DataFrame of flanks (accepted or not)."""
    a = math.radians(axis_deg)
    xc, yc = x.mean(), y.mean()
    u = (x - xc) * math.sin(a) + (y - yc) * math.cos(a)
    v = -(x - xc) * math.cos(a) + (y - yc) * math.sin(a)
    dens = len(z) / max(1.0, (u.max() - u.min()) * (v.max() - v.min()))
    if win_len is None:
        win_len = float(np.clip(150 / max(dens, 1) / max(1.0, min(period, u.max() - u.min())), 3.0, 6.0))
    coef, sig, ok = fo.robust_plane(u, v, z, floor=0.25)
    zd = z - (coef[0] + coef[1] * u + coef[2] * v)
    rows = []
    v0 = v.min()
    nwin = max(1, int(math.ceil((v.max() - v0) / win_len)))
    for wi in range(nwin):
        sel = (v >= v0 + wi * win_len) & (v < v0 + (wi + 1) * win_len)
        if sel.sum() < 40:
            continue
        uu, vv, zz, dd = u[sel], v[sel], z[sel], zd[sel]
        ub = np.floor((uu - uu.min()) / bin_m).astype(int)
        nb = ub.max() + 1
        if nb < 6:
            continue
        prof = np.full(nb, np.nan)
        for b in np.unique(ub):
            prof[b] = np.median(dd[ub == b])
        good = np.isfinite(prof)
        if good.sum() < 6:
            continue
        prof = np.interp(np.arange(nb), np.nonzero(good)[0], prof[good])
        sm = gaussian_filter1d(prof, 1.0)
        dist = max(2, int(0.35 * period / bin_m))
        pk, _ = find_peaks(sm, distance=dist, prominence=0.03)
        vl, _ = find_peaks(-sm, distance=dist, prominence=0.03)
        ext = sorted([(p, 1) for p in pk] + [(p, -1) for p in vl])
        # keep alternating extrema (the more extreme of two same-type neighbours)
        alt = []
        for p, t in ext:
            if alt and alt[-1][1] == t:
                if (t == 1 and sm[p] > sm[alt[-1][0]]) or (t == -1 and sm[p] < sm[alt[-1][0]]):
                    alt[-1] = (p, t)
                continue
            alt.append((p, t))
        for (p1, t1), (p2, t2) in zip(alt[:-1], alt[1:]):
            u1 = uu.min() + (p1 + 0.5) * bin_m
            u2 = uu.min() + (p2 + 0.5) * bin_m
            L = u2 - u1
            inner = (uu >= u1 + 0.2 * L) & (uu <= u2 - 0.2 * L)
            row = dict(win=wi, u1=u1, u2=u2, L=L, dh=float(sm[p2] - sm[p1]), n=int(inner.sum()), descending=t1 == 1)
            if inner.sum() >= 8:
                A = np.column_stack([np.ones(inner.sum()), uu[inner], vv[inner] - vv[inner].mean()])
                cf, rms, okk = _robust_lin(A, zz[inner])
                if cf is not None:
                    b, c = cf[1], cf[2]
                    gx = b * math.sin(a) - c * math.cos(a)
                    gy = b * math.cos(a) + c * math.sin(a)
                    row.update(b=float(b), c=float(c), rms=rms, n_fit=int(okk.sum()),
                               tilt=float(math.degrees(math.atan(math.hypot(b, c)))),
                               face_az=float(math.degrees(math.atan2(-gx, -gy)) % 360))
            rows.append(row)
    return pd.DataFrame(rows)


def array_from_faces(fl, axis_deg, period, min_faces=3):
    """Aggregate flanks into mount type, facing, tilt."""
    f = dict(n_flanks=len(fl))
    if not len(fl) or "tilt" not in fl:
        f.update(n_faces=0, pt_mount="none")
        return f
    acc = fl[fl.tilt.notna() & (fl.rms <= 0.035) & (fl.n_fit >= 8) & (fl.L >= 0.3) & (fl.tilt <= 45)]
    f["n_faces"] = len(acc)
    # side +: descending along +u (faces axis), side -: faces axis + 180
    pos = acc[acc.b < 0]; neg = acc[acc.b > 0]
    allpos = fl[fl.descending]; allneg = fl[~fl.descending]
    f.update(n_pos=len(pos), n_neg=len(neg), L_pos=float(pos.L.sum()), L_neg=float(neg.L.sum()),
             Lmed_desc=float(allpos.L.median()) if len(allpos) else np.nan, Lmed_asc=float(allneg.L.median()) if len(allneg) else np.nan,
             tilt_pos=float(pos.tilt.median()) if len(pos) else np.nan, tilt_neg=float(neg.tilt.median()) if len(neg) else np.nan,
             rms_med=float(acc.rms.median()) if len(acc) else np.nan)
    if len(acc) < min_faces:
        f["pt_mount"] = "few_faces"
        return f
    Lp, Ln = f["L_pos"], f["L_neg"]
    side_ratio = min(Lp, Ln) / max(Lp, Ln) if max(Lp, Ln) > 0 else 0
    lr = (min(f["Lmed_desc"], f["Lmed_asc"]) / max(f["Lmed_desc"], f["Lmed_asc"])) if np.isfinite(f["Lmed_desc"]) and np.isfinite(f["Lmed_asc"]) else np.nan
    f["side_ratio"], f["flank_len_ratio"] = side_ratio, lr
    if side_ratio >= 0.5 and (np.isnan(lr) or lr >= 0.7):
        f["pt_mount"] = "east_west"
        f["pt_tilt"] = float(acc.tilt.median())
        f["pt_facing"] = float(axis_deg % 360) if Lp >= Ln else float((axis_deg + 180) % 360)
    elif side_ratio < 0.35:
        f["pt_mount"] = "single_facing"
        dom = pos if Lp > Ln else neg
        f["pt_tilt"] = float(dom.tilt.median())
        f["pt_facing"] = float(axis_deg % 360) if Lp > Ln else float((axis_deg + 180) % 360)
        f["pt_face_az_med"] = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(dom.face_az))))) % 360)
    else:
        f["pt_mount"] = "ambiguous"
        f["pt_tilt"] = float(acc.tilt.median())
    return f


PT = dict(min_faces=2, flat_pp=0.06, flat_tilt=4.0, ew_a3=0.04, ew_slope_ratio=0.65, sf_a3=0.08,
          min_share=0.10, max_period=6.0)


def classify_points(f, t=PT):
    """Mount type / facing / tilt from the point features of one array (pure function).

    The folded point profile across the rows (pf_*) decides: east-west tents are symmetric
    (|A3| <= 0.04, gentle/steep folded slopes within 35 %), single-facing rows asymmetric (|A3| >= 0.08,
    both array halves with the same sign); the sign gives the facing. Panels lying flat (folded
    peak-to-peak < 6 cm and plane-fit tilt < 4 deg) are 'flat'. Tilt = median plane-fit tilt of the
    faces on the panel side(s) (face_fits), else the folded slope."""
    out = dict(pc_mount="unresolved", pc_facing=np.nan, pc_facing2=np.nan, pc_tilt=np.nan, pc_tilt_src="")
    ax = f.get("pt_axis", np.nan)
    a3 = f.get("pf_A3", np.nan)
    if not np.isfinite(ax) or not np.isfinite(a3):
        return out
    tp, tn = f.get("tilt_pos", np.nan), f.get("tilt_neg", np.nan)
    npos, nneg = f.get("n_pos") or 0, f.get("n_neg") or 0
    sd, sa = f.get("pf_slope_desc", np.nan), f.get("pf_slope_asc", np.nan)
    pp = f.get("pf_pp", np.nan)
    face_t = np.nanmedian([tp, tn]) if (npos + nneg) and np.isfinite([tp, tn]).any() else np.nan
    if np.isfinite(pp) and pp < t["flat_pp"] and (not np.isfinite(face_t) or face_t < t["flat_tilt"]):
        out.update(pc_mount="flat", pc_tilt=float(face_t) if np.isfinite(face_t) else np.nan, pc_tilt_src="faces")
        return out
    if (f.get("pt_period_share") or 0) < t["min_share"] or (f.get("pt_period") or 99) > t["max_period"]:
        return out                                # no row periodicity in the points
    sr = min(sd, sa) / max(sd, sa) if np.isfinite(sd) and np.isfinite(sa) and max(sd, sa) > 0 else np.nan
    h1, h2 = f.get("pf_A3_h1", np.nan), f.get("pf_A3_h2", np.nan)
    halves = [h for h in (h1, h2) if np.isfinite(h)]
    if abs(a3) <= t["ew_a3"] and (np.isnan(sr) or sr >= t["ew_slope_ratio"]):
        f1, f2 = sorted([ax % 360, (ax + 180) % 360], key=lambda v: fo.angdiff(v, 90))
        if npos + nneg >= t["min_faces"]:
            tilt, src = float(np.nanmedian([tp, tn])), "faces"
        else:
            tilt, src = float(np.nanmean([sd, sa])), "fold"
        out.update(pc_mount="east_west", pc_facing=float(f1), pc_facing2=float(f2), pc_tilt=tilt, pc_tilt_src=src)
    elif abs(a3) >= t["sf_a3"] and all(np.sign(h) == np.sign(a3) for h in halves):
        face_pos = a3 > 0                         # surface faces +axis
        tf, nf = (tp, npos) if face_pos else (tn, nneg)
        if nf >= 1 and np.isfinite(tf):
            tilt, src = float(tf), "faces"
        else:
            tilt, src = float(sd if face_pos else sa), "fold"
        out.update(pc_mount="single_facing", pc_facing=float(ax % 360 if face_pos else (ax + 180) % 360), pc_tilt=tilt, pc_tilt_src=src)
    return out


def analyse_points(P, uid, roof_area_cells):
    """Point features of one array: density, class mix, axis/period, face fits."""
    sel = P["uid"] == uid
    k = P["kind"][sel]
    pv = k <= 1
    x, y, z = P["x"][sel][pv], P["y"][sel][pv], P["z"][sel][pv]
    cls = P["cls"][sel][pv]
    out = dict(n_pts_pv=int(pv.sum()), n_pts_roof=int((k == 2).sum()))
    out["cls6_share"] = float((cls == 6).mean()) if len(cls) else np.nan
    out["cls1_share"] = float((cls == 1).mean()) if len(cls) else np.nan
    out["multi_ret_share"] = float((P["nret"][sel][pv] > 1).mean()) if pv.any() else np.nan
    keep = np.isin(cls, (1, 6, 26)) if len(cls) else np.zeros(0, bool)
    x, y, z = x[keep], y[keep], z[keep]
    if len(z) < 60:
        out["pt_mount"] = "few_points"
        return out
    ax, per, share = point_axis_period(x, y, z)
    out.update(pt_axis=ax, pt_period=per, pt_period_share=share)
    out.update(point_fold(x, y, z, ax, per))
    fl = face_fits(x, y, z, ax, per)
    out.update(array_from_faces(fl, ax, per))
    return out


def point_fold(x, y, z, axis_deg, period, bin_m=0.1):
    """Folded point profile along the row normal at fine resolution: asymmetry (fo.fold_asym convention,
    > 0 = surface faces +axis), the same per half of the array, peak-to-peak and the robust slope of the
    gentler and steeper flanks of the folded profile."""
    a = math.radians(axis_deg)
    xc, yc = x.mean(), y.mean()
    u = (x - xc) * math.sin(a) + (y - yc) * math.cos(a)
    v = -(x - xc) * math.cos(a) + (y - yc) * math.sin(a)
    coef, sig, ok = fo.robust_plane(u, v, z, floor=0.25)
    r = np.clip(z - (coef[0] + coef[1] * u + coef[2] * v), -1, 1)
    nb = int(np.clip(round(period / bin_m), 10, 40))
    f = {}
    prof, cnt = fo.fold_profile(u, r - np.median(r), period, nb)
    prof = np.convolve(np.r_[prof[-1], prof, prof[0]], [0.25, 0.5, 0.25], "valid")
    f["pf_A3"] = fo.fold_asym(prof)
    f["pf_pp"] = float(prof.max() - prof.min())
    half = v < np.median(v)
    for tag, m in (("pf_A3_h1", half), ("pf_A3_h2", ~half)):
        if m.sum() > 40:
            pr, _ = fo.fold_profile(u[m], r[m] - np.median(r[m]), period, nb)
            f[tag] = fo.fold_asym(np.convolve(np.r_[pr[-1], pr, pr[0]], [0.25, 0.5, 0.25], "valid"))
        else:
            f[tag] = np.nan
    d = (np.roll(prof, -1) - prof) / (period / nb)
    f["pf_slope_desc"] = float(np.degrees(np.arctan(np.median(-d[d < 0])))) if (d < 0).any() else np.nan
    f["pf_slope_asc"] = float(np.degrees(np.arctan(np.median(d[d > 0])))) if (d > 0).any() else np.nan
    f["pf_frac_desc"] = float((d < 0).mean())
    return f


# ----------------------------------------------------------------------------- driver

def run(laz, arrays_path, prob_dir, out_dir, year=None, log_every=50):
    """Point features for the arrays (flat-orientation output rows) inside one LAZ file."""
    import warnings
    warnings.filterwarnings("ignore")
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    from ..buildings import scene
    import laspy
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(laz).stem
    logf = open(out / f"{name}.log", "a")
    log = lambda s: (logf.write(time.strftime("%H:%M:%S ") + s + "\n"), logf.flush())  # noqa: E731
    with laspy.open(laz) as f:
        mins, maxs = f.header.mins, f.header.maxs
    A = pd.read_parquet(arrays_path)
    A = A[(A.x >= mins[0]) & (A.x < maxs[0]) & (A.y >= mins[1]) & (A.y < maxs[1])]
    if year:
        A = A[A.ahn_year == year]
    log(f"{len(A)} arrays in {A.pand_id.nunique()} buildings")
    cells_pq = out / f"{name}_cells.npz"
    if not cells_pq.exists():
        pos = A.groupby("pand_id")[["x", "y"]].mean()   # array centroids (true position) locate the building
        probs = fo.ProbTiles(prob_dir, max_tiles=4)
        recs, keys, uids, kinds = [], [], [], []
        for i, pid in enumerate(sorted(A.pand_id.unique())):
            bx, by = pos.loc[pid, ["x", "y"]]
            sc0 = scene((bx - 1, by - 1, bx + 1, by + 1), margin=0)
            if pid not in sc0:
                continue
            for c in building_cells(pid, sc0[pid]["footprint"], probs):
                uid = len(recs)
                recs.append(dict(uid=uid, pand_id=pid, array=c["array"], n_c0=c["n_c0"], n_c=c["n_c"], n_r=c["n_r"]))
                keys.append(c["keys"]); uids.append(np.full(len(c["keys"]), uid, np.int32)); kinds.append(c["kinds"])
            if i % log_every == 0:
                log(f"cells: building {i}")
        np.savez(cells_pq, keys=np.concatenate(keys), uids=np.concatenate(uids), kinds=np.concatenate(kinds))
        pd.DataFrame(recs).to_parquet(out / f"{name}_arrays.parquet", index=False)
    cz = np.load(cells_pq)
    recs = pd.read_parquet(out / f"{name}_arrays.parquet")
    pts_path = out / f"{name}_points.npz"
    if not pts_path.exists():
        P = extract_points(laz, cz["keys"], cz["uids"], cz["kinds"], log=log)
        np.savez(pts_path, **P)
    P = dict(np.load(pts_path))
    log(f"{len(P['z'])} points kept")
    rows = []
    for r in recs.itertuples():
        try:
            f = analyse_points(P, r.uid, r.n_r)
        except Exception as e:  # noqa: BLE001
            f = dict(error=repr(e)[:200])
        f.update(pand_id=r.pand_id, array=r.array, n_c0=r.n_c0, n_c=r.n_c, n_r=r.n_r, laz=name)
        rows.append(f)
    res = pd.DataFrame(rows)
    res["dens_pv"] = res.n_pts_pv / (res.n_c0 * RES * RES)
    res["dens_roof"] = res.n_pts_roof / (res.n_r.clip(lower=1) * RES * RES)
    res.to_parquet(out / f"{name}_faces.parquet", index=False)
    log("done")
    return res


def evaluate(faces_parquets, arrays_path, min_density=5.0) -> pd.DataFrame:
    """Join point features with the DSM classification and classify the points (pc_* columns)."""
    F = pd.concat([pd.read_parquet(p) for p in faces_parquets], ignore_index=True)
    A = pd.read_parquet(arrays_path)
    m = F.merge(A, on=["pand_id", "array"], how="inner", suffixes=("", "_dsm"))
    m = m[m.dens_pv > min_density].copy()
    pc = pd.DataFrame([classify_points(r) for r in m.to_dict("records")], index=m.index)
    for c in pc:
        m[c] = pc[c]
    return m


def fit_tilt_calibration(evaluated: pd.DataFrame) -> dict:
    """Affine DSM -> point tilt calibration per mount type (Theil-Sen), on arrays where DSM and points
    agree on mount type and facing (E-W axis within 20 deg, single-facing facing within 45 deg)."""
    from scipy.stats import theilslopes
    out = {}
    for mount in ("east_west", "single_facing"):
        d = evaluated[(evaluated.mount_type == mount) & (evaluated.pc_mount == mount)]
        if mount == "east_west":
            ok = [fo.axdiff(a, b) <= 20 for a, b in zip(d.facing_az, d.pc_facing)]
        else:
            ok = [fo.angdiff(a, b) <= 45 for a, b in zip(d.facing_az, d.pc_facing)]
        d = d[np.asarray(ok, bool) & d.pc_tilt.notna() & d.tilt_deg_raw.notna() & (d.pc_tilt_src == "faces")]
        if len(d) < 10:
            continue
        slope, intercept, lo, hi = theilslopes(d.pc_tilt.values, d.tilt_deg_raw.values)
        out[mount] = dict(a=float(intercept), b=float(slope), b_ci=(float(lo), float(hi)), n=int(len(d)))
    return out
