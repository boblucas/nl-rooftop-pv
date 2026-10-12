"""Export the 2026 ground-PV labels into the vector release (run once by the dataset author).

Four sets, all 8 cm windows on the 2026 orthomosaic, written next to the rooftop label release as
ground_samples.parquet, ground_label_polygons.parquet, ground_target_regions.parquet, ground_manifest.json:

  ground_g1           200 windows (48 m) around ground PV candidates (parks, fields, gardens, hard negatives).
                      Masks made with SAM3 + per-window OpenCV recipes and corrected over three review rounds
                      until the author approved every window. Labels as trained ("full negatives"): 1 = PV,
                      0 = everything else off the building union, 255 = building union, a 1 px band around PV,
                      invalid pixels, and model-detected PV components outside the labelled rows' envelope
                      (unlabelled parts of a park are unknown, not not-PV).
  ground_g3_agent     247 windows (68 m; strata garden / hard negative / special / random) labelled by an AI
                      agent with the same toolkit (proposal masks, not yet reviewed). The published ground model
                      was trained with these.
  ground_g3_reviewed  246 of those windows after the author's review (46 corrected, one skipped as unsure).
  ground_test         200 held-out windows (68 m), model-independent (agent masks reviewed and corrected by the
                      author); never used for training. 1 = PV, 255 = building union / rooftop PV / unknown.
                      Strata: park 60 (solar parks; candidates from OpenStreetMap, labels not), sde 20 (SDE++
                      subsidy register, geocoded), near 80 (within 30 m of buildings), open 40 (random open land).

Every label raster is vectorised to pixel-edge polygons and re-rasterised; the export aborts unless every
window round-trips bit-exactly. No reviewer comments are exported.

    python tools/export_ground_labels.py --research <research data root> --out <labels dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import MultiPolygon, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nlpv.labels.schema import GROUND_LABEL_VERSION, GROUND_ROUND_DATES  # noqa: E402
from nlpv.raster import rasterize_exact, vectorize  # noqa: E402

GSD = 0.08


def _multi(polys):
    polys = [p for p in polys if not p.is_empty]
    return MultiPolygon(polys) if polys else None


def export(sid, lab, region, b, rnd, kind, subset, truth, stratum):
    h, w = lab.shape
    assert abs((b[2] - b[0]) / w - GSD) < 1e-9 and abs((b[3] - b[1]) / h - GSD) < 1e-9, sid
    geoms = {"pv": _multi(vectorize(lab == 1, b, GSD)), "not_pv": _multi(vectorize(lab == 0, b, GSD))}
    reg = _multi(vectorize(region, b, GSD)) if region is not None and region.any() else None
    rec = np.full((h, w), 255, np.uint8)
    if geoms["not_pv"] is not None:
        rasterize_exact([geoms["not_pv"]], b, GSD, out=rec, value=0)
    if geoms["pv"] is not None:
        rasterize_exact([geoms["pv"]], b, GSD, out=rec, value=1)
    if not (rec == lab).all():
        raise AssertionError(f"{sid}: round trip mismatch ({int((rec != lab).sum())} px)")
    if reg is not None and not (rasterize_exact([reg], b, GSD).astype(bool) == region).all():
        raise AssertionError(f"{sid}: region round trip mismatch")
    row = dict(sample_id=sid, pand_id="", kind=kind, source_round=rnd, subset=subset,
               verdict="present" if truth else "absent", truth=bool(truth), dense=True, label_type="mask" if truth else "absent",
               trusted_outline=True, stratum=stratum or "", recheck_2026_10_02="", trueortho_rejudged_2026_10_05=False,
               minx=b[0], miny=b[1], maxx=b[2], maxy=b[3], width_px=w, height_px=h, gsd_m=GSD,
               image_source="ortho_2026_tiles", image_layer="", image_source_px=w, label_position="mosaic_2026",
               label_date=GROUND_ROUND_DATES[rnd], footprint_wkb=None,
               n_pv_px=int((lab == 1).sum()), n_not_pv_px=int((lab == 0).sum()), n_ring_px=0,
               n_region_px=int(region.sum()) if region is not None else 0, national_random_sample="")
    polys = [dict(sample_id=sid, cls=k, geometry=g) for k, g in geoms.items() if g is not None]
    return row, polys, (dict(sample_id=sid, geometry=reg) if reg is not None else None)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    import geopandas as gpd
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", required=True, help="research data root (contains pvseg/ and ground/)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = Path(a.research)
    v14, v15 = R / "pvseg/data/v14", R / "pvseg/data/v15"
    G = R / "ground"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = []
    g1_strata = pd.read_csv(G / "review_g1/items.csv").set_index("window").stratum.to_dict()
    g3_strata = pd.read_csv(G / "review_g3/items.csv").set_index("window").stratum.to_dict()
    for data, prefix, rnd, sid_prefix in ((v14, "gnd-", "ground_g1", "g1-"), (v14, "g3-", "ground_g3_agent", "g3-"),
                                          (v15, "g3-", "ground_g3_reviewed", "g3r-")):
        for m in json.load(open(data / "human.json")):
            if not m["sample_id"].startswith(prefix):
                continue
            z = np.load((data / "human" / f"{m['sample_id']}.npz").resolve())
            b = tuple(float(v) for v in json.load(open(m["geometry_path"]))["bounds"])
            win = m["sample_id"][len(prefix):]
            stratum = (g1_strata if rnd == "ground_g1" else g3_strata).get(win, "")
            res.append(export(sid_prefix + win, z["label"], z["region"].astype(bool), b, rnd, "ground", "train",
                              bool(m["truth"]), stratum))
    W = pd.read_parquet(G / "review_g2t/windows.parquet").set_index("window")
    W["stratum"] = W.index.map(pd.read_csv(G / "review_g2t/items.csv").set_index("window").stratum)   # near / park / open / sde
    for win, w in W.iterrows():
        z = np.load(G / "clean_g2t/truth" / f"{win}.npz")
        pv, ign = z["pv"].astype(bool), z["ignore"].astype(bool)
        lab = np.zeros(pv.shape, np.uint8)
        lab[ign] = 255
        lab[pv] = 1
        b = (float(w.origin_x), float(w.origin_y), float(w.origin_x + w.window_m), float(w.origin_y + w.window_m))
        res.append(export(f"g2t-{win}", lab, None, b, "ground_test", "ground_test", "test", str(z["verdict"]) == "present", w.stratum))
    rows = [r[0] for r in res]
    polys = [x for r in res for x in r[1]]
    regs = [r[2] for r in res if r[2] is not None]
    print(f"vectorised {len(rows)} ground windows, round trip exact for all ({time.time() - t0:.0f} s)", flush=True)
    S = pd.DataFrame(rows)
    S = gpd.GeoDataFrame(S, geometry=[box(r.minx, r.miny, r.maxx, r.maxy) for r in S.itertuples()], crs=28992)
    S.to_parquet(out / "ground_samples.parquet", index=False)
    gpd.GeoDataFrame(pd.DataFrame(polys), geometry="geometry", crs=28992).to_parquet(out / "ground_label_polygons.parquet", index=False)
    gpd.GeoDataFrame(pd.DataFrame(regs), geometry="geometry", crs=28992).to_parquet(out / "ground_target_regions.parquet", index=False)
    files = {f.name: dict(bytes=f.stat().st_size, sha256=sha256(f)) for f in sorted(out.glob("ground_*.parquet"))}
    manifest = dict(label_version=GROUND_LABEL_VERSION, crs="EPSG:28992", created=time.strftime("%Y-%m-%d"), n_windows=len(S),
                    windows_by_round=S.source_round.value_counts().to_dict(),
                    present_by_round=S[S.truth].source_round.value_counts().to_dict(), files=files,
                    notes=["Label polygons follow 8 cm pixel edges and rasterise back bit-exactly (GDAL pixel-centre rule).",
                           "Pixels covered by no polygon are unknown (255).",
                           "ground_test is held out: `nlpv labels build` skips it; `nlpv ground evaluate` reads it."])
    json.dump(manifest, open(out / "ground_manifest.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=1))
    for k, v in files.items():
        print(f"{k:32s} {v['bytes'] / 1e6:8.1f} MB  {v['sha256'][:16]}")


if __name__ == "__main__":
    main()
