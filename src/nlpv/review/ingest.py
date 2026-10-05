"""Turn answered review queues into (a) validation numbers and (b) new label samples.

score():  answers vs a national product (pv per pand): TP/FP/FN/TN per stratum, with Wilson intervals.
ingest(): a new label release = the base release + one sample per present/absent answer, built with
          the 2026 rules (labels/rules.py) and vectorised exactly like the original release.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from shapely.geometry import MultiPolygon, Polygon, box, shape

from ..labels.rules import answer_label, edge_ring, rasterize_region
from ..labels.schema import POSITION_MOSAIC_2026
from ..raster import GSD, vectorize


def answers(queue) -> pd.DataFrame:
    q = Path(queue)
    rv = json.load(open(q / "review.json"))["labels"]
    feats = {f["properties"]["label_id"]: f for f in json.load(open(q / "labels.geojson"))["features"]}
    wins = pd.read_parquet(q / "windows.parquet").set_index("window")
    rows = []
    for lid, v in rv.items():
        if v.get("verdict") not in ("present", "absent", "unsure"):
            continue
        f = feats[lid]
        w = wins.loc[f["properties"]["window"]]
        rings = [[(w.origin_x + px * w.px_m, w.origin_y + w.window_m - py * w.px_m) for px, py in r]
                 for r in v.get("drawn_mask_rings") or [] if len(r) >= 3]
        rows.append(dict(label_id=lid, pand_id=v["pand_id"], window=f["properties"]["window"], verdict=v["verdict"],
                         stratum=f["properties"].get("stratum", ""), date=v.get("ts", "")[:10], rings_rd=rings,
                         outline=shape(f["geometry"]), origin_x=w.origin_x, origin_y=w.origin_y, window_m=w.window_m))
    return pd.DataFrame(rows)


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def score(queue, product) -> pd.DataFrame:
    a = answers(queue)
    a = a[a.verdict != "unsure"]
    p = pd.read_parquet(product, columns=["pand_id", "pv"])
    m = a.merge(p, on="pand_id", how="left")
    m["pv"] = m.pv.fillna(False).astype(bool)
    m["truth"] = m.verdict == "present"
    out = []
    for name, g in [("all", m)] + list(m.groupby("stratum")):
        tp = int((g.pv & g.truth).sum()); fp = int((g.pv & ~g.truth).sum())
        fn = int((~g.pv & g.truth).sum()); tn = int((~g.pv & ~g.truth).sum())
        pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
        out.append(dict(stratum=name or "-", n=len(g), tp=tp, fp=fp, fn=fn, tn=tn, precision=pr, recall=rc,
                        f1=2 * tp / max(1, 2 * tp + fp + fn), precision_ci=wilson(tp, tp + fp), recall_ci=wilson(tp, tp + fn)))
    df = pd.DataFrame(out)
    print(df.to_string(index=False))
    return df


def _raster_rings(rings, bounds, shape_hw):
    im = Image.new("L", (shape_hw[1], shape_hw[0]), 0)
    d = ImageDraw.Draw(im)
    for r in rings:
        d.polygon([((x - bounds[0]) / GSD, (bounds[3] - y) / GSD) for x, y in r], fill=1)
    return np.array(im, bool)


def ingest(queue, base_labels, out_labels, prefix, source_round, kind="national2026", edge_rings=True):
    """Copy the base release to out_labels and append one sample per present/absent answer."""
    import geopandas as gpd
    from ..imagery import read_window
    from ..labels.schema import FILES
    base, out = Path(base_labels), Path(out_labels)
    out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if (base / f).exists():
            shutil.copy2(base / f, out / f)
    S = gpd.read_parquet(out / "samples.parquet")
    P = gpd.read_parquet(out / "label_polygons.parquet")
    R = gpd.read_parquet(out / "target_regions.parquet")
    E = gpd.read_parquet(out / "expert_answers.parquet")
    a = answers(queue)
    new_s, new_p, new_r, new_e = [], [], [], []
    for r in a.itertuples():
        new_e.append(dict(round=source_round, pand_id=r.pand_id, verdict=r.verdict, stratum=r.stratum, date=r.date,
                          position=POSITION_MOSAIC_2026, owned_pv_m2=np.nan,
                          drawn_pv_m2=float(sum(Polygon(x).area for x in r.rings_rd)),
                          geometry=MultiPolygon([Polygon(x) for x in r.rings_rd]) if r.rings_rd else None))
        if r.verdict == "unsure":
            continue
        c = r.outline.centroid
        cx, cy = round(c.x / GSD) * GSD, round(c.y / GSD) * GSD
        b = (cx - 32, cy - 32, cx + 32, cy + 32)
        img, valid = read_window(b)
        hw = img.shape[:2]
        region = rasterize_region(r.outline, b, hw)
        drawn = _raster_rings(r.rings_rd, b, hw)
        lab, dense = answer_label(b, hw, r.verdict == "present", drawn, region, valid)
        ring = edge_ring(lab, region) if edge_rings else np.zeros(hw, bool)
        sid = f"{prefix}-{r.pand_id}"
        masks = {"pv": lab == 1, "not_pv": lab == 0, "not_pv_edge_ring": ring}
        for cls, mk in masks.items():
            polys = vectorize(mk, b)
            if polys:
                new_p.append(dict(sample_id=sid, cls=cls, geometry=MultiPolygon(polys)))
        rp = vectorize(region, b)
        if rp:
            new_r.append(dict(sample_id=sid, geometry=MultiPolygon(rp)))
        present = r.verdict == "present"
        new_s.append(dict(sample_id=sid, pand_id=r.pand_id, kind=kind, source_round=source_round, subset="train",
                          verdict=r.verdict, truth=present, dense=dense,
                          label_type="mask" if present and dense else "presence_only" if present else "absent",
                          trusted_outline=True, stratum=r.stratum, recheck_2026_10_02="", trueortho_rejudged_2026_10_05=False,
                          minx=b[0], miny=b[1], maxx=b[2], maxy=b[3], width_px=hw[1], height_px=hw[0], gsd_m=GSD,
                          image_source="ortho_2026_tiles", image_layer="", image_source_px=hw[1], label_position=POSITION_MOSAIC_2026,
                          label_date=r.date, footprint_wkb=r.outline.wkb, n_pv_px=int(masks["pv"].sum()),
                          n_not_pv_px=int(masks["not_pv"].sum()), n_ring_px=int(ring.sum()), n_region_px=int(region.sum()),
                          national_random_sample="", geometry=box(*b)))
    S = pd.concat([S, gpd.GeoDataFrame(new_s, crs=28992)], ignore_index=True)
    P = pd.concat([P, gpd.GeoDataFrame(new_p, crs=28992)], ignore_index=True)
    R = pd.concat([R, gpd.GeoDataFrame(new_r, crs=28992)], ignore_index=True)
    E = pd.concat([E, gpd.GeoDataFrame(new_e, crs=28992)], ignore_index=True)
    for df, name in ((S, "samples"), (P, "label_polygons"), (R, "target_regions"), (E, "expert_answers")):
        gpd.GeoDataFrame(df, geometry="geometry", crs=28992).to_parquet(out / f"{name}.parquet", index=False)
    man = json.load(open(out / "manifest.json")) if (out / "manifest.json").exists() else {}
    man.setdefault("history", []).append(dict(round=source_round, queue=str(queue), samples_added=len(new_s), answers=len(new_e)))
    man["n_samples"] = len(S)
    json.dump(man, open(out / "manifest.json", "w"), indent=1)
    print(f"added {len(new_s)} samples ({len(new_e)} answers) -> {out}", flush=True)
    return out
