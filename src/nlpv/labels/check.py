"""Round-trip checks: rebuilt training rasters vs an existing training directory (e.g. the 2026 research data)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .build import load_release, rasterize_sample, sample_image


def check_human(labels_dir, reference_dir, n=40, seed=0, images=True, edge_rings=True, kinds=None) -> pd.DataFrame:
    """Rebuild `n` random samples (stratified by kind) and compare label / region / image with reference npz."""
    S, P, R = load_release(labels_dir, ground=False)   # rooftop samples (ground windows: tools/export_ground_labels.py)
    if kinds:
        S = S[S.kind.isin(kinds)]
    k = max(1, n // S.kind.nunique())
    S = pd.concat([g.sample(min(len(g), k), random_state=seed) for _, g in S.groupby("kind")])
    polys: dict = {}
    for r in P[P.sample_id.isin(S.sample_id)].itertuples():
        polys.setdefault(r.sample_id, {})[r.cls] = r.geometry
    regions = dict(zip(R.sample_id, R.geometry))
    rows = []
    for row in S.drop(columns="geometry").to_dict("records"):
        sid = row["sample_id"]
        z = np.load(Path(reference_dir) / "human" / f"{sid}.npz")
        lab, reg = rasterize_sample(row, polys.get(sid, {}), regions.get(sid), edge_rings)
        rec = dict(sample_id=sid, kind=row["kind"], label_equal=bool((lab == z["label"]).all()),
                   label_px_diff=int((lab != z["label"]).sum()), region_equal=bool((reg == z["region"].astype(bool)).all()))
        if images:
            img, valid = sample_image(row)
            d = np.abs(img.astype(np.int16) - z["image"].astype(np.int16))
            rec.update(image_equal=bool((d == 0).all()), image_mean_abs_diff=float(d.mean()), image_max_abs_diff=int(d.max()))
        rows.append(rec)
    df = pd.DataFrame(rows)
    print(df.groupby("kind").agg(n=("sample_id", "size"), labels_exact=("label_equal", "mean"), regions_exact=("region_equal", "mean"),
                                 **({"images_exact": ("image_equal", "mean"), "image_mean_abs": ("image_mean_abs_diff", "mean")} if images else {})))
    return df


def check_external(chips_csv, utrecht_root, emmen_root, reference_dir, n=50, seed=0) -> pd.DataFrame:
    """Rebuild random Utrecht / Emmen chips from the original downloads and compare with reference npy rows."""
    from .external import _read_masks, emmen_chip, utrecht_chip, utrecht_name
    chips = pd.read_csv(chips_csv)
    rows = []
    rng = np.random.default_rng(seed)
    masks = {}
    for source in ("utrecht", "emmen"):
        c = chips[chips.source == source].reset_index(drop=True)
        ref_meta = json.load(open(Path(reference_dir) / f"{source}.json"))
        assert [m["sample_id"] for m in ref_meta] == list(c.sample_id), f"{source}: chip list/order differs from reference"
        imgs = np.load(Path(reference_dir) / f"{source}_images.npy", mmap_mode="r")
        labs = np.load(Path(reference_dir) / f"{source}_labels.npy", mmap_mode="r")
        for k in rng.choice(len(c), min(n, len(c)), replace=False):
            r = c.iloc[k]
            if source == "utrecht":
                split, name = utrecht_name(r.sample_id)
                if split not in masks:
                    masks[split] = _read_masks(utrecht_root, split)
                img, lab = utrecht_chip(utrecht_root, split, name, masks[split], bool(r.dense), int(r.size_px))
            else:
                img, lab = emmen_chip(emmen_root, r.sample_id, int(r.size_px))
            s = img.shape[0]
            rows.append(dict(source=source, sample_id=r.sample_id, truth=bool(r.truth), dense=bool(r.dense),
                             image_equal=bool((np.asarray(imgs[k, :s, :s]) == img).all()),
                             label_equal=bool((np.asarray(labs[k, :s, :s]) == lab).all())))
    df = pd.DataFrame(rows)
    print(df.groupby("source")[["image_equal", "label_equal"]].mean())
    return df
