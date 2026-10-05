"""Per-BAG presence classifier on owned-PV features (logistic regression).

Fitted on out-of-fold features of the expert buildings (every row predicted by a segmenter that
never saw the building's 2 km block); the decision threshold maximises the pooled leave-one-fold-out
F1. Applied to the national per-tile features to give p_pv / pv per BAG pand.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluate.metrics import average_precision, best_f1, f1_at

AREA = ["cs_area", "c0_area", "c1_area", "c2_area", "fp_area", "cs_lo", "cs_hi", "cs_soft", "cs_majority", "cs_maxcomp",
        "c1_lo", "fp_lo", "cs_roof", "footprint_m2", "cs_attached"]
OTHER = ["cs_max", "cs_sharemax", "cs_ncomp", "height_m", "cam_dist", "n_planes", "lean_diff", "cs_edgefrac"]
PRODUCT_COLS = ["pand_id", "x", "y", "tile", "p_pv", "pv", "pv_area_m2", "kwp_est", "footprint_m2", "build_year", "valid_frac",
                "has_lod22", "cs_area", "c0_area", "c1_area", "fp_area", "cs_max", "cs_attached", "lean_diff"]


def design(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for c in AREA:
        X[c] = np.log1p(10 * df[c].fillna(0).astype(float))
    for c in OTHER:
        X[c] = df[c].fillna(0).astype(float)
    X["frac"] = df["cs_area"].fillna(0) / df["cs_roof"].clip(lower=1)
    cams = df[["c0_area", "c1_area", "c2_area"]].fillna(0)
    X["cam_min"] = np.log1p(10 * cams.min(axis=1))
    X["cam_max"] = np.log1p(10 * cams.max(axis=1))
    return X


def make(kind="logreg"):
    if kind == "gbm":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_depth=3, max_iter=300, learning_rate=0.04, l2_regularization=1.0, min_samples_leaf=20)
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=0.5, max_iter=5000)


def lofo(df, kind="logreg"):
    """Leave-one-fold-out probabilities and per-fold thresholds (inner CV on the training folds)."""
    X = design(df).values
    y = df.truth.values.astype(int)
    p = np.zeros(len(df)); thr = np.zeros(len(df))
    for f in sorted(df.fold.unique()):
        tr = df.fold.values != f
        te = ~tr
        p[te] = make(kind).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        inner = np.zeros(tr.sum())
        ftr = df.fold.values[tr]
        for g in np.unique(ftr):
            a = ftr != g
            inner[~a] = make(kind).fit(X[tr][a], y[tr][a]).predict_proba(X[tr][~a])[:, 1]
        thr[te] = best_f1(inner, y[tr])["thr"]
    return p, thr


def load_oof(csvs, truth_map: dict | None = None) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    miss = df.get("missing", pd.Series(False, index=df.index)).fillna(False).astype(bool)
    df = df[~miss].reset_index(drop=True)
    if truth_map:
        df["truth"] = [truth_map.get(s, t) for s, t in zip(df.sample_id, df.truth)]
    return df


def report(df: pd.DataFrame) -> dict:
    """Rule baselines and LOFO classifiers on OOF features (prints and returns the summary)."""
    t = df.truth.values.astype(bool)
    out = dict(n=int(len(df)), positives=int(t.sum()))
    for c, a in [("cs_area", 1.0), ("c0_area", 1.0), ("fp_area", 1.0)]:
        out[f"rule_{c}>={a}"] = f1_at(df[c].fillna(0).values, t, a)
    for kind in ("logreg", "gbm"):
        p, thr = lofo(df, kind)
        dec = p >= thr
        tp = int((dec & t).sum()); fp = int((dec & ~t).sum()); fn = int((~dec & t).sum())
        out[kind] = dict(ap=average_precision(p, t), f1=2 * tp / max(1, 2 * tp + fp + fn), precision=tp / max(1, tp + fp),
                         recall=tp / max(1, tp + fn), fp=fp, fn=fn)
        if "sample_id" in df:   # per source: bag- = expert buildings on 2026 imagery, nat-/nat2- = national review rounds
            src = df.sample_id.astype(str).str.split("-").str[0]
            for g in sorted(src.unique()):
                m = (src == g).values
                tp_, fp_, fn_ = int((dec & t & m).sum()), int((dec & ~t & m).sum()), int((~dec & t & m).sum())
                out[kind][f"by_source_{g}"] = dict(n=int(m.sum()), f1=2 * tp_ / max(1, 2 * tp_ + fp_ + fn_),
                                                   precision=tp_ / max(1, tp_ + fp_), recall=tp_ / max(1, tp_ + fn_))
    print(json.dumps(out, indent=1))
    return out


def fit(csvs, out_path, truth_map=None, kind="logreg"):
    import joblib
    df = load_oof(csvs, truth_map)
    t = df.truth.values.astype(int)
    p, _ = lofo(df, kind)
    thr = best_f1(p, t)["thr"]   # threshold maximising pooled out-of-fold F1
    clf = make(kind).fit(design(df).values, t)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(clf=clf, thr=float(thr), n=len(df), kind=kind, features=list(design(df.head(1)).columns)), out_path)
    print(f"classifier {kind}: n={len(df)} threshold={thr:.4f} -> {out_path}", flush=True)
    return clf, float(thr)


def apply(run_dir, classifier_path, out_dir, kwp_per_m2=0.20):
    """Presence product of one national run: one row per BAG pand (dedup by best image coverage)."""
    import joblib
    obj = joblib.load(classifier_path)
    clf, thr = obj["clf"], obj["thr"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    for f in sorted(glob.glob(f"{run_dir}/*_*.parquet")):
        d = pd.read_parquet(f)
        if len(d):
            d["tile"] = Path(f).stem
            parts.append(d)
    nat = pd.concat(parts, ignore_index=True)
    nat = nat.sort_values("valid_frac", ascending=False).drop_duplicates("pand_id")
    nat["p_pv"] = clf.predict_proba(design(nat).values)[:, 1]
    nat["pv"] = nat.p_pv >= thr
    nat["pv_area_m2"] = np.where(nat.pv, nat[["cs_area", "cs_attached"]].fillna(0).sum(axis=1), 0.0)
    nat["kwp_est"] = nat.pv_area_m2 * kwp_per_m2   # uncalibrated; the artifact calibrates kWp to CBS
    nat[PRODUCT_COLS].to_parquet(out / "national_pv.parquet", index=False)
    summary = dict(bags=int(len(nat)), pv_bags=int(nat.pv.sum()), pv_share=float(nat.pv.mean()),
                   pv_area_m2=float(nat.pv_area_m2.sum()), threshold=thr, tiles=int(nat.tile.nunique()))
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    return out / "national_pv.parquet"
