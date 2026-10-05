"""Roof ownership of PV pixels: 3DBAG roof planes displaced towards the lean-selected camera.

Owner maps are int32 rasters (0 = no building, k = 1-based index into the scene's id list). Planes
are drawn in order of increasing height so higher roofs occlude lower ones, as in the photograph.
Buildings without LoD2.2 planes use their footprint at ground + 3 m as a weak height proxy.

Per-BAG features (`owner_stats`) are shared by the national pass and the per-building
cross-validation path so that the presence classifier transfers between them.
"""
from __future__ import annotations

import cv2
import numpy as np
from shapely.affinity import translate

from .parallax import candidate_cameras, cameras, displacement
from .raster import GSD, PIX, fill

P_LO, P_MID, P_HI = 77, 128, 204   # 0.3 / 0.5 / 0.8 on the uint8 probability scale
ATTACH_DIST = 1.5                  # m: unowned PV components attached to the nearest owned roof
FOOTPRINT_PROXY_H = 3.0            # m above ground for buildings without roof planes


# ----------------------------------------------------------------------------- owner maps

def roof_items(sc: dict, ids: list[str]):
    """(height, k, plane, ground_z) for every plane, sorted by height (draw order)."""
    items = []
    for k, pid in enumerate(ids, 1):
        r = sc[pid]
        planes = r["planes"] or [dict(geometry=r["footprint"], height_p50_m=(r["ground_z_m"] or 0) + FOOTPRINT_PROXY_H)]
        for pl in planes:
            items.append((pl["height_p50_m"], k, pl, r["ground_z_m"] or 0.0))
    items.sort(key=lambda t: t[0])
    return items


def shifted(geom, z, zg, cam):
    if cam is None:
        return geom
    c = geom.centroid
    dx, dy = displacement(c.x, c.y, z, zg, cam.X, cam.Y, cam.Z)
    return translate(geom, dx, dy)


def owner_map(sc, ids, bounds, shape_hw, cam_rows):
    """cam_rows: per-BAG camera row (or None = no displacement) used to displace that BAG's planes."""
    arr = np.zeros(shape_hw, np.int32)
    for z, k, pl, zg in roof_items(sc, ids):
        fill(arr, shifted(pl["geometry"], z, zg, cam_rows[k - 1]), bounds, GSD, k, holes=False)
    return arr


def footprint_map(sc, ids, bounds, shape_hw):
    fp = np.zeros(shape_hw, np.int32)
    for k, pid in enumerate(ids, 1):
        fill(fp, sc[pid]["footprint"], bounds, GSD, k)
    return fp


def centroids(sc, ids):
    return np.array([[sc[q]["footprint"].centroid.x, sc[q]["footprint"].centroid.y] for q in ids]).reshape(-1, 2)


def candidate_rows(idx, dist, j, cams):
    """Camera row of candidate j per building (None where no candidate within range)."""
    return [cams.iloc[idx[i, j]] if np.isfinite(dist[i, j]) else None for i in range(len(idx))]


def lean_choice(lean):
    """0 (nearest camera) or 1 (opposite strip) per building: the better-aligned roof outlines."""
    return np.where(lean[:, 0] >= lean[:, 1], 0, 1)


# ----------------------------------------------------------------------------- lean selection

def lean_scores(img, owner_maps, centres_px, radius_px=500):
    """Pooled edge alignment of displaced roof outlines under each candidate camera.

    For each owner map the roof-outline pixels are weighted by the image gradient magnitude; the
    score is the box-filtered mean over a (2r+1)^2 neighbourhood at each BAG centre.
    Returns float32 [n_bags, n_maps]."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    gm = cv2.magnitude(gx, gy)
    h, w = gm.shape
    ys = np.clip(centres_px[:, 1].astype(int), 0, h - 1)
    xs = np.clip(centres_px[:, 0].astype(int), 0, w - 1)
    out = np.zeros((len(centres_px), len(owner_maps)), np.float32)
    k = 2 * radius_px + 1
    for j, om in enumerate(owner_maps):
        b = np.zeros(om.shape, np.uint8)
        b[:, 1:] |= (om[:, 1:] != om[:, :-1]).astype(np.uint8)
        b[1:, :] |= (om[1:, :] != om[:-1, :]).astype(np.uint8)
        num = cv2.boxFilter(gm * b, cv2.CV_32F, (k, k), normalize=False)
        den = cv2.boxFilter(b.astype(np.float32), cv2.CV_32F, (k, k), normalize=False)
        out[:, j] = num[ys, xs] / np.maximum(den[ys, xs], 1.0)
    return out


def window_ownership(sc, ids, bounds, img):
    """Per-building-window path (CV features, review outlines, flat-roof orientation).

    Returns dict(idx, dist, cams, maps=[c0, c1, c2], lean, sel, cs)."""
    cams_df, _ = cameras()
    hw = img.shape[:2]
    cents = centroids(sc, ids)
    idx, dist = candidate_cameras(cents[:, 0], cents[:, 1])
    maps = [owner_map(sc, ids, bounds, hw, candidate_rows(idx, dist, j, cams_df)) for j in range(3)]
    cpx = np.column_stack([(cents[:, 0] - bounds[0]) / GSD, (bounds[3] - cents[:, 1]) / GSD])
    lean = lean_scores(img, maps[:2], cpx, radius_px=min(500, hw[0] // 2))
    sel = lean_choice(lean)
    rows = [cams_df.iloc[idx[i, sel[i]]] if np.isfinite(dist[i, sel[i]]) else None for i in range(len(ids))]
    cs = owner_map(sc, ids, bounds, hw, rows)
    return dict(idx=idx, dist=dist, cams=cams_df, maps=maps, lean=lean, sel=sel, rows=rows, cs=cs)


def bag_window(fp, margin=24.0, min_half=32.0):
    """Square window around a footprint (8 cm aligned half-size)."""
    b = fp.bounds
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    half = max(min_half, max(b[2] - b[0], b[3] - b[1]) / 2 + margin)
    half = round(half / GSD) * GSD
    return (cx - half, cy - half, cx + half, cy + half)


# ----------------------------------------------------------------------------- per-BAG features

def _bc(idx, w=None, n=None):
    return np.bincount(idx, weights=w, minlength=n)


def owner_stats(prob, owner_maps, fpmap, nmax, tags=None):
    """Owned-PV statistics per owner id: dict feature_name -> array[nmax].

    owner_maps[0] is the primary (lean-selected) map; component and annex features use it.
    `tags` name each owner map (default c0..cN); the footprint map is tagged 'fp'."""
    cand = prob >= P_LO
    pc = prob[cand]
    feats = {}
    tags = (list(tags) if tags else [f"c{j}" for j in range(len(owner_maps))]) + ["fp"]
    t0 = tags[0]
    for tag, om in zip(tags, list(owner_maps) + [fpmap]):
        oc = om[cand]
        feats[f"{tag}_area"] = _bc(oc, (pc >= P_MID).astype(np.float64), nmax) * PIX
        feats[f"{tag}_lo"] = _bc(oc, None, nmax) * PIX
        feats[f"{tag}_hi"] = _bc(oc, (pc >= P_HI).astype(np.float64), nmax) * PIX
        feats[f"{tag}_soft"] = _bc(oc, pc.astype(np.float64) / 255, nmax) * PIX
        feats[f"{tag}_roof"] = _bc(om.ravel(), None, nmax) * PIX
    mx = np.zeros(nmax, np.float64)
    np.maximum.at(mx, owner_maps[0][cand], pc.astype(np.float64) / 255)
    feats[f"{t0}_max"] = mx
    # component-level ownership on the primary map
    pv = (prob >= P_MID).astype(np.uint8)
    ncomp, comp = cv2.connectedComponents(pv, connectivity=8)
    maj = np.zeros(nmax); share = np.zeros(nmax); maxcomp = np.zeros(nmax); ncomps = np.zeros(nmax)
    if ncomp > 1:
        sel = pv > 0
        cs = comp[sel].astype(np.int64)
        os_ = owner_maps[0][sel].astype(np.int64)
        tot = np.bincount(cs, minlength=ncomp)
        pair = cs * nmax + os_
        u, cnt = np.unique(pair, return_counts=True)
        ci, oi = u // nmax, u % nmax
        keep = oi > 0
        ci, oi, cnt = ci[keep], oi[keep], cnt[keep]
        sh = cnt / tot[ci]
        np.maximum.at(share, oi, sh)
        np.maximum.at(maxcomp, oi, cnt * PIX)
        np.add.at(maj, oi, np.where(sh >= 0.5, cnt * PIX, 0.0))
        np.add.at(ncomps, oi, 1)
    feats[f"{t0}_majority"] = maj
    feats[f"{t0}_sharemax"] = share
    feats[f"{t0}_maxcomp"] = maxcomp
    feats[f"{t0}_ncomp"] = ncomps
    # PV components lying mostly on unowned surface (annexes without BAG, overhangs):
    # attached to the nearest owned roof if within ATTACH_DIST
    attached = np.zeros(nmax)
    if ncomp > 1:
        om0 = owner_maps[0]
        unowned = np.bincount(comp[pv > 0], weights=(om0[pv > 0] == 0).astype(np.float64), minlength=ncomp)
        tot = np.bincount(comp[pv > 0], minlength=ncomp)
        frac_un = unowned / np.maximum(tot, 1)
        cand_c = np.nonzero((frac_un >= 0.6) & (tot * PIX >= 0.5))[0]
        cand_c = cand_c[cand_c > 0]
        if len(cand_c) and (om0 > 0).any():
            src = (om0 == 0).astype(np.uint8)
            dist, lab = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            owner_of_label = np.concatenate([[0], om0[om0 > 0]])  # labels enumerate zero pixels in raster order
            sel = np.isin(comp, cand_c) & (om0 == 0)
            near_owner = owner_of_label[np.clip(lab[sel], 0, len(owner_of_label) - 1)]
            near_d = dist[sel] * GSD
            csel = comp[sel]
            ok = near_d <= ATTACH_DIST
            if ok.any():
                pair = csel[ok].astype(np.int64) * nmax + near_owner[ok]
                u, cnt = np.unique(pair, return_counts=True)
                ci, oi = u // nmax, u % nmax
                order = np.lexsort((-cnt, ci))     # majority owner per component
                ci, oi, cnt = ci[order], oi[order], cnt[order]
                first = np.r_[True, ci[1:] != ci[:-1]]
                for c_, o_ in zip(ci[first], oi[first]):
                    if o_ > 0:
                        attached[o_] += tot[c_] * PIX
    feats[f"{t0}_attached"] = attached
    # share of owned PV within 0.5 m of an owner boundary (neighbour-array slivers)
    om0 = owner_maps[0]
    bnd = np.zeros(om0.shape, np.uint8)
    bnd[:, 1:] |= (om0[:, 1:] != om0[:, :-1]).astype(np.uint8)
    bnd[1:, :] |= (om0[1:, :] != om0[:-1, :]).astype(np.uint8)
    near = cv2.dilate(bnd, np.ones((13, 13), np.uint8)) > 0
    pvb = pv > 0
    own_pv = np.bincount(om0[pvb], minlength=nmax).astype(np.float64)
    edge_pv = np.bincount(om0[pvb & near], minlength=nmax).astype(np.float64)
    feats[f"{t0}_edgefrac"] = np.where(own_pv > 0, edge_pv / np.maximum(own_pv, 1), 0.0)
    return feats


def projected_roof(pid, footprint):
    """Lean-corrected roof outline of one BAG: its roof planes displaced by its lean-selected camera.

    This is the outline shown to reviewers (they judge PV on the projected roof, not the raw footprint).
    Returns None when the building has no LoD2.2 planes or no camera within range."""
    from shapely.ops import unary_union
    from .buildings import scene
    from .imagery import read_window
    b = bag_window(footprint)
    sc = scene(b, margin=10)
    if pid not in sc or not sc[pid]["planes"]:
        return None
    img, _ = read_window(b)
    ids = list(sc.keys())
    cams_df, _ = cameras()
    cents = centroids(sc, ids)
    idx, dist = candidate_cameras(cents[:, 0], cents[:, 1])
    maps = [owner_map(sc, ids, b, img.shape[:2], candidate_rows(idx, dist, j, cams_df)) for j in (0, 1)]
    k = ids.index(pid)
    cpx = np.array([[(cents[k, 0] - b[0]) / GSD, (b[3] - cents[k, 1]) / GSD]])
    lean = lean_scores(img, maps, cpx, radius_px=min(500, img.shape[0] // 2))[0]
    j = 0 if lean[0] >= lean[1] else 1
    if not np.isfinite(dist[k, j]):
        return None
    cam = cams_df.iloc[idx[k, j]]
    r = sc[pid]
    parts = [shifted(pl["geometry"], pl["height_p50_m"], r["ground_z_m"] or 0.0, cam).buffer(0) for pl in r["planes"]]
    return unary_union(parts).buffer(0.05).buffer(-0.05)
