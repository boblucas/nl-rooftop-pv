"""Ground-PV accuracy in installation terms: presence (precision / recall / F1) and area.

Unit = installation: connected truth PV (label == 1) after closing gaps < GAP_M.
- recall: a truth installation is detected when predicted PV (p >= .5) covers >= DET_FRAC of it;
- precision: a predicted component (>= MIN_M2) is a false installation when < FP_FRAC of it lies near truth
  PV and most of it lies on verified not-PV pixels (label 0); components on unknown pixels (255: buildings,
  rooftop PV, unlabelled) are not judged;
- area: per truth installation, predicted PV inside its zone (truth dilated ZONE_M, nearest installation)
  vs truth area -> median |relative error| and total bias.
whole=True (the reported numbers): installation semantics on a window — truth fragments < 5 m2 touching
the window border are not counted (the installation lies mostly outside), and predicted components within
3 m of truth PV belong to that installation (an area error, not a false installation).

Test set: the `ground_test` samples of the label release (200 windows, model-independent: agent-built masks
reviewed and corrected by the dataset author, never used for training or model selection of the rooftop
models). Window presence: predicted PV >= 2 m2 on known pixels vs the window verdict.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from ..raster import GSD

GAP_M = 3.0
DET_FRAC = 0.5
FP_FRAC = 0.2
MIN_M2 = 2.0
ZONE_M = 1.5
MIN_INST_M2 = 1.0


def installations(lab):
    T = lab == 1
    k = int(round(GAP_M / GSD / 2))
    C = ndimage.binary_closing(T, structure=np.ones((3, 3)), iterations=k) | T
    L, n = ndimage.label(C)
    return np.where(T, L, 0), n


def window_metrics(p, lab, thr=0.5, whole=True):
    P = p >= thr
    inst, n = installations(lab)
    out = dict(inst=[], fp=0, pred_comp=0)
    zone_id = np.zeros(lab.shape, np.int32)
    if n:
        d, (iy, ix) = ndimage.distance_transform_edt(inst == 0, return_indices=True)
        zone_id = np.where(d * GSD <= ZONE_M, inst[iy, ix], 0)
    for k in range(1, n + 1):
        t = inst == k
        ta = t.sum() * GSD * GSD
        if ta < MIN_INST_M2:
            continue
        if whole and ta < 5.0 and (t[:2].any() or t[-2:].any() or t[:, :2].any() or t[:, -2:].any()):
            continue
        pa = (P & (zone_id == k)).sum() * GSD * GSD
        out["inst"].append(dict(truth_m2=ta, pred_m2=pa, cover=float(P[t].mean())))
    pl, pn = ndimage.label(P)
    if pn:
        sz = np.bincount(pl.ravel())
        Td = ndimage.binary_dilation(lab == 1, iterations=int(round((3.0 if whole else 1.0) / GSD)))
        on_t = ndimage.sum(Td, pl, range(1, pn + 1))
        on_neg = ndimage.sum(lab == 0, pl, range(1, pn + 1))
        for k in range(1, pn + 1):
            if sz[k] * GSD * GSD < MIN_M2:
                continue
            out["pred_comp"] += 1
            if on_t[k - 1] < FP_FRAC * sz[k] and on_neg[k - 1] > 0.5 * sz[k]:
                out["fp"] += 1
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def summarize(rows):
    inst = pd.DataFrame([dict(win=r["win"], stratum=r.get("stratum"), **i) for r in rows for i in r["inst"]])
    fp = sum(r["fp"] for r in rows)
    res = {}
    groups = [("all", inst)] + ([(s, g) for s, g in inst.groupby("stratum")] if len(inst) and inst.stratum.notna().any() else [])
    for name, g in groups:
        if not len(g):
            continue
        det = g.cover >= DET_FRAC
        tp = int(det.sum())
        fpn = fp if name == "all" else sum(r["fp"] for r in rows if r.get("stratum") == name)
        rec = tp / len(g)
        prec = tp / max(1, tp + fpn)
        e = (g.pred_m2 - g.truth_m2) / g.truth_m2
        ed = e[det]
        res[name] = dict(n_inst=len(g), recall=rec, precision=prec, f1=2 * prec * rec / max(1e-9, prec + rec), fp=fpn,
                         recall_ci=wilson(tp, len(g)), precision_ci=wilson(tp, tp + fpn),
                         area_med_abs=float(ed.abs().median()) if len(ed) else float("nan"),
                         area_bias=float(g.pred_m2.sum() / g.truth_m2.sum() - 1))
    return res, inst


def test_windows(labels_dir):
    """(sample row, label uint8) for every ground test window of the label release (labels only)."""
    from ..labels.build import load_release, rasterize_sample
    S, P, R = load_release(labels_dir)
    S = S[S.kind == "ground_test"]
    polys: dict = {}
    for r in P[P.sample_id.isin(set(S.sample_id))].itertuples():
        polys.setdefault(r.sample_id, {})[r.cls] = r.geometry
    for row in S.drop(columns="geometry").to_dict("records"):
        lab, _ = rasterize_sample(row, polys.get(row["sample_id"], {}), None, edge_rings=False)
        yield row, lab


def score(ckpt, labels_dir, out=None, whole=True):
    """Installation presence / area and window presence of one checkpoint on the ground test set."""
    import torch
    from ..imagery import read_window
    from ..seg.model import load_model
    from ..seg.predict import predict
    model = load_model(ckpt, channels_last=False)
    rows = []
    for row, lab in test_windows(labels_dir):
        img, valid = read_window((row["minx"], row["miny"], row["maxx"], row["maxy"]))
        lab = lab.copy()
        lab[~valid] = 255
        with torch.no_grad():
            p = predict(model, img, tta=False)
        r = window_metrics(p, lab, whole=whole)
        P = (p >= 0.5) & (lab != 255)
        r.update(win=row["sample_id"], stratum=row["stratum"], truth=bool(row["truth"]), pred_m2_known=float(P.sum() * GSD * GSD))
        rows.append(r)
    res, inst = summarize(rows)
    wd = pd.DataFrame([{k: v for k, v in r.items() if k != "inst"} for r in rows])
    wd["pred_present"] = wd.pred_m2_known >= 2.0
    tp = int((wd.pred_present & wd.truth).sum()); fp = int((wd.pred_present & ~wd.truth).sum())
    fn = int((~wd.pred_present & wd.truth).sum())
    print(f"windows {len(wd)} (present {int(wd.truth.sum())}) | window presence TP {tp} FP {fp} FN {fn} F1 {2 * tp / max(1, 2 * tp + fp + fn):.3f}")
    for k, v in res.items():
        print(f"  {k:8s} inst {v['n_inst']:4d} | R {v['recall']:.3f} [{v['recall_ci'][0]:.2f},{v['recall_ci'][1]:.2f}] "
              f"P {v['precision']:.3f} [{v['precision_ci'][0]:.2f},{v['precision_ci'][1]:.2f}] F1 {v['f1']:.3f} (FP {v['fp']}) "
              f"| area med|err| {v['area_med_abs'] * 100:5.1f}% bias {v['area_bias'] * 100:+.1f}%", flush=True)
    if out:
        inst.to_csv(f"{out}_inst.csv", index=False)
        wd.to_csv(f"{out}_windows.csv", index=False)
    return res
