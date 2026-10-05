"""Export the 2026 research labels into the versioned vector release (run once by the dataset author).

Reads the research training data (data v10 = final labels, v9 for the edge-ring split), the per-sample
geometry metadata, the area truth table, the expert review answers and the external-chip lists, and
writes GeoParquet / CSV files that `nlpv labels build` turns back into training rasters.

Every label raster is vectorised to pixel-edge polygons and immediately re-rasterised; the export
aborts if any sample does not round-trip bit-exactly. Free-text reviewer comments are never exported.

    python tools/export_labels.py --research DIR --out DIR [--workers 2]

DIR layout expected under --research (the 2026 research tree):
    pvseg/data/v10, pvseg/data/v9, pvseg/runs/area_eval_v8.csv, pvseg/review_v1/*, srcview/review_to1/*,
    annotations/random_review_1000_round3_selection.csv (from the research repository; pass --annotations)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import wkb
from shapely.geometry import MultiPolygon, box, mapping, shape

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nlpv.labels.schema import (CLASSES, LABEL_VERSION, POSITION_MOSAIC_2026, POSITION_ORTHO_2023,  # noqa: E402
                                SOURCE_ROUND_DATES)
from nlpv.raster import rasterize_exact, vectorize  # noqa: E402

V10 = V9 = None


def _multi(polys):
    polys = [p for p in polys if not p.is_empty]
    return MultiPolygon(polys) if polys else None


def source_round(m):
    sid = m["sample_id"]
    if sid.startswith("nat2-"):
        return "national_r2"
    if sid.startswith("nat-"):
        return "national_r1"
    return m["kind"]  # local2026 | human2023


def export_sample(m):
    """Vectorise one sample; returns (sample row, label polygon rows, region row) or raises on mismatch."""
    sid = m["sample_id"]
    z10 = np.load(V10 / "human" / f"{sid}.npz")
    lab10, region = z10["label"], z10["region"].astype(bool)
    lab9 = np.load((V9 / "human" / f"{sid}.npz").resolve())["label"]
    g = json.load(open(m["geometry_path"]))
    b = tuple(float(v) for v in g["bounds"])
    h, w = lab10.shape
    gsd = (b[2] - b[0]) / w
    assert abs(gsd - 0.08) < 1e-9 and abs((b[3] - b[1]) / h - 0.08) < 1e-9, (sid, gsd)
    ring = (lab10 == 0) & (lab9 == 255)
    assert ((lab10 != lab9) == ring).all(), f"{sid}: v9 -> v10 changed more than ring pixels"
    masks = {"pv": lab10 == 1, "not_pv": (lab10 == 0) & ~ring, "not_pv_edge_ring": ring}
    geoms = {k: _multi(vectorize(v, b, gsd)) for k, v in masks.items()}
    reg = _multi(vectorize(region, b, gsd))
    # bit-exact round trip
    rec = np.full((h, w), 255, np.uint8)
    for k in ("not_pv", "not_pv_edge_ring"):
        if geoms[k] is not None:
            rasterize_exact([geoms[k]], b, gsd, out=rec, value=0)
    if geoms["pv"] is not None:
        rasterize_exact([geoms["pv"]], b, gsd, out=rec, value=1)
    rr = rasterize_exact([reg], b, gsd).astype(bool) if reg is not None else np.zeros((h, w), bool)
    if not ((rec == lab10).all() and (rr == region).all()):
        raise AssertionError(f"{sid}: round trip mismatch ({int((rec != lab10).sum())} label px, {int((rr != region).sum())} region px)")
    kind = m["kind"]
    if kind == "human2023":
        from PIL import Image
        with Image.open(g["raw_path"]) as im:
            src_px = im.size[0]
        image_source, image_layer, position = "pdok_wms_2023", "2023_orthoHR", POSITION_ORTHO_2023
    else:
        src_px, image_source, image_layer, position = w, "ortho_2026_tiles", "", POSITION_MOSAIC_2026
    rnd = source_round(m)
    truth, dense = bool(m["truth"]), bool(m["dense"])
    row = dict(sample_id=sid, pand_id=str(m["pand_id"]).zfill(16), kind=kind, source_round=rnd, subset=m.get("subset", "train"),
               verdict="present" if truth else "absent", truth=truth, dense=dense,
               label_type=("mask" if truth and dense else "presence_only" if truth else "absent"),
               trusted_outline=bool(m.get("trusted", False)), stratum=m.get("stratum", ""),
               recheck_2026_10_02=m.get("recheck") or "", trueortho_rejudged_2026_10_05=bool(m.get("to1", False)),
               minx=b[0], miny=b[1], maxx=b[2], maxy=b[3], width_px=w, height_px=h, gsd_m=0.08,
               image_source=image_source, image_layer=image_layer, image_source_px=int(src_px), label_position=position,
               label_date=SOURCE_ROUND_DATES[rnd], footprint_wkb=shape(g["geometry"]).wkb,
               n_pv_px=int(masks["pv"].sum()), n_not_pv_px=int(masks["not_pv"].sum()), n_ring_px=int(ring.sum()),
               n_region_px=int(region.sum()))
    polys = [dict(sample_id=sid, cls=k, geometry=geoms[k]) for k in CLASSES if geoms[k] is not None]
    return row, polys, dict(sample_id=sid, geometry=reg)


def windows_rings_to_rd(rings, wrow):
    out = []
    for ring in rings or []:
        pts = [(wrow.origin_x + px * wrow.px_m, wrow.origin_y + wrow.window_m - py * wrow.px_m) for px, py in ring]
        if len(pts) >= 3:
            out.append(pts)
    return out


def expert_answers(research: Path, annotations: Path):
    """One row per expert answer of the October 2026 review rounds (verdicts + drawn PV, no comments)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    rows = []
    q = research / "pvseg/review_v1"
    for rnd, queue, items in (("national_r1", "national_q1_queue", "national_q1_items.csv"),
                              ("national_r2", "national_q2_queue", "national_q2_items.csv"),
                              ("blind_recheck", "recheck_v1_queue", "recheck_v1_items.csv")):
        rv = json.load(open(q / queue / "review.json"))["labels"]
        wins = pd.read_parquet(q / queue / "windows.parquet").set_index("window")
        it = pd.read_csv(q / items, dtype={"pand_id": str}).drop_duplicates("pand_id").set_index("pand_id")
        for v in rv.values():
            if v.get("verdict") not in ("present", "absent", "unsure"):
                continue
            rings = windows_rings_to_rd(v.get("drawn_mask_rings"), wins.loc[v["window"]])
            polys = [Polygon(r).buffer(0) for r in rings]
            geom = unary_union(polys) if polys else None
            pid = v["pand_id"]
            strat = it.stratum[pid] if "stratum" in it and pid in it.index else (it.reason[pid] if "reason" in it and pid in it.index else "")
            rows.append(dict(round=rnd, pand_id=pid.zfill(16), verdict=v["verdict"], stratum=str(strat) if isinstance(strat, str) else "",
                             date=v.get("ts", "")[:10], position=POSITION_MOSAIC_2026, owned_pv_m2=np.nan,
                             drawn_pv_m2=float(geom.area) if geom is not None else 0.0, geometry=geom))
    to1 = json.load(open(research / "srcview/review_to1/review_to1_truth.geojson"))
    for f in to1["features"]:
        p = f["properties"]
        geom = shape(f["geometry"]) if f.get("geometry") else None
        verdict = p.get("verdict") or ("present" if float(p.get("owned_pv_m2") or 0) > 0 else "")
        rows.append(dict(round="trueortho_rereview", pand_id=str(p["pand_id"]).zfill(16), verdict=verdict, stratum=p.get("stratum", ""),
                         date=str(p.get("ts", ""))[:10], position="true_position", owned_pv_m2=float(p.get("owned_pv_m2") or 0.0),
                         drawn_pv_m2=float(geom.area) if geom is not None else 0.0, geometry=geom))
    return rows


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    global V10, V9
    import geopandas as gpd
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", required=True, help="research data root (contains pvseg/ and srcview/)")
    ap.add_argument("--annotations", required=True, help="research repository annotations/ directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    research = Path(a.research)
    V10, V9 = research / "pvseg/data/v10", research / "pvseg/data/v9"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta = json.load(open(V10 / "human.json"))
    if a.limit:
        meta = meta[:a.limit]
    with Pool(a.workers, initializer=_init, initargs=(str(V10), str(V9))) as p:
        res = p.map(export_sample, meta, chunksize=8)
    rows = [r[0] for r in res]
    polys = [x for r in res for x in r[1]]
    regs = [r[2] for r in res if r[2]["geometry"] is not None]
    print(f"vectorised {len(rows)} samples, round trip exact for all ({time.time() - t0:.0f} s)", flush=True)
    sel = pd.read_csv(Path(a.annotations) / "random_review_1000_round3_selection.csv", dtype={"pand_id": str})
    strata = dict(zip(sel.pand_id.str.zfill(16), sel.sampling_stratum))
    S = pd.DataFrame(rows)
    S["national_random_sample"] = S.pand_id.map(strata).fillna("")
    S = gpd.GeoDataFrame(S, geometry=[box(r.minx, r.miny, r.maxx, r.maxy) for r in S.itertuples()], crs=28992)
    S.to_parquet(out / "samples.parquet", index=False)
    gpd.GeoDataFrame(pd.DataFrame(polys), geometry="geometry", crs=28992).to_parquet(out / "label_polygons.parquet", index=False)
    gpd.GeoDataFrame(pd.DataFrame(regs), geometry="geometry", crs=28992).to_parquet(out / "target_regions.parquet", index=False)
    t = pd.read_csv(research / "pvseg/runs/area_eval_v8.csv")
    t = t.rename(columns={"sid": "sample_id", "truth": "truth_m2"})[["sample_id", "src", "truth_m2", "inside", "truth_src"]]
    t.insert(1, "pand_id", t.sample_id.str.split("-").str[-1].str.zfill(16))
    t.to_csv(out / "area_truth.csv", index=False)
    ea = pd.DataFrame(expert_answers(research, Path(a.annotations)))
    gpd.GeoDataFrame(ea, geometry="geometry", crs=28992).to_parquet(out / "expert_answers.parquet", index=False)
    ext = []
    for kind in ("utrecht", "emmen"):
        for m in json.load(open(V10 / f"{kind}.json")):
            ext.append(dict(sample_id=m["sample_id"], source=kind, truth=bool(m["truth"]), dense=bool(m["dense"]), size_px=int(m["size"])))
    pd.DataFrame(ext).to_csv(out / "external_chips.csv", index=False)
    files = {f.name: dict(bytes=f.stat().st_size, sha256=sha256(f)) for f in sorted(out.iterdir()) if f.suffix in (".parquet", ".csv")}
    manifest = dict(label_version=LABEL_VERSION, crs="EPSG:28992", created=time.strftime("%Y-%m-%d"), n_samples=len(S),
                    samples_by_kind=S.kind.value_counts().to_dict(), samples_by_round=S.source_round.value_counts().to_dict(),
                    n_area_truth=len(t), n_expert_answers=len(ea), n_external_chips=len(ext), files=files,
                    notes=["Label polygons follow 8 cm pixel edges and rasterise back bit-exactly (GDAL pixel-centre rule).",
                           "label_position: mosaic_2026 = as seen in the 2026 orthomosaic (roofs lean); ortho_2023_hr = 2023 PDOK HR mosaic; "
                           "expert_answers position true_position = source-photo true ortho (no lean).",
                           "Free-text reviewer comments are not included."])
    json.dump(manifest, open(out / "manifest.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=1))
    for k, v in files.items():
        print(f"{k:28s} {v['bytes'] / 1e6:8.1f} MB  {v['sha256'][:16]}")


def _init(v10, v9):
    global V10, V9
    V10, V9 = Path(v10), Path(v9)


if __name__ == "__main__":
    main()
