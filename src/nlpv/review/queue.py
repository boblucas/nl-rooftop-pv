"""Build an expert review queue: one 8 cm window per building, the lean-corrected roof outline, and
older-year context layers. Served by `nlpv review serve`, answers ingested by `nlpv review ingest`.

Queue directory:
  labels.geojson     one feature per building: geometry = outline shown (RD), properties label_id, pand_id,
                     window, note, stratum
  windows.parquet    window, window_m, px_m, full_px, origin_x, origin_y (lower-left), review_order, stratum
  img/<window>.jpg   the imagery year under review (8 cm orthomosaic tiles)
  img_<layer>/<window>.jpg   context layers from the PDOK WMS (e.g. previous years)
  review.json        answers (written by the app); review_log.jsonl append-only log
Reviewers judge the building on its lean-corrected (projected) roof: panels on the projected roof
are present, roofs / panels under construction are absent, solar-thermal collectors are not PV.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image
from shapely.geometry import mapping

from .. import config
from ..imagery import read_window, wms_fetch
from ..raster import GSD

NOTE = ("Does THIS outlined building (cyan) own rooftop PV in the main image? The outline is the BAG roof "
        "shifted for estimated building lean (it may still be off: judge the roof it belongs to). Other years are "
        "context only. Panels under construction = absent; solar-thermal collectors are not PV. "
        "Answer present / absent / unsure; draw the panels you mean when present.")


def footprints(pand_ids) -> dict:
    import pyarrow.dataset as ds
    import shapely
    ids = sorted(set(pand_ids))
    t = ds.dataset(config.get().path("bag.pand")).to_table(columns=["pand_id", "geometry_wkb"],
                                                           filter=ds.field("pand_id").isin(ids)).to_pandas()
    return dict(zip(t.pand_id, shapely.from_wkb(t.geometry_wkb.values)))


def window_for(fp, margin=12.0, min_half=32.0):
    b = fp.bounds
    half = max(min_half, max(b[2] - b[0], b[3] - b[1]) / 2 + margin)
    half = round(half / GSD) * GSD
    cx, cy = round((b[0] + b[2]) / 2 / GSD) * GSD, round((b[1] + b[3]) / 2 / GSD) * GSD
    return (cx - half, cy - half, cx + half, cy + half)


def build(items: pd.DataFrame, out, prefix="REV", projected=True, context=True):
    """items: pand_id [, stratum, note]. Writes the queue directory and returns the number of windows."""
    from ..ownership import projected_roof
    out = Path(out)
    layers = dict(config.get().get("imagery.review_context_layers", {}) or {}) if context else {}
    for d in ["img"] + [f"img_{k}" for k in layers]:
        (out / d).mkdir(parents=True, exist_ok=True)
    items = items.copy()
    items["pand_id"] = items.pand_id.astype(str).str.zfill(16)
    fps = footprints(items.pand_id)
    feats, wins = [], []
    for k, r in enumerate(items.itertuples(), 1):
        fp = fps.get(r.pand_id)
        if fp is None:
            print("not in BAG:", r.pand_id)
            continue
        outline = fp
        if projected:
            try:
                po = projected_roof(r.pand_id, fp)
                if po is not None and not po.is_empty:
                    outline = po
            except Exception as exc:  # noqa: BLE001 - fall back to the footprint
                print("projection failed", r.pand_id, exc)
        win = window_for(fp)
        name = f"{prefix}-{r.pand_id}"
        img, _ = read_window(win)
        Image.fromarray(img).save(out / "img" / f"{name}.jpg", quality=92)
        for key, layer in layers.items():
            try:
                Image.fromarray(wms_fetch(win, layer)).save(out / f"img_{key}" / f"{name}.jpg", quality=90)
            except Exception as exc:  # noqa: BLE001 - context layer optional
                print("WMS failed", name, layer, exc)
        stratum = getattr(r, "stratum", "") if isinstance(getattr(r, "stratum", ""), str) else ""
        note = getattr(r, "note", None) if isinstance(getattr(r, "note", None), str) else NOTE
        feats.append(dict(type="Feature", geometry=mapping(outline),
                          properties=dict(label_id=f"{prefix}:{r.pand_id}", pand_id=r.pand_id, window=name, note=note, stratum=stratum,
                                          outline="projected" if outline is not fp else "footprint")))
        wins.append(dict(window=name, window_m=win[2] - win[0], px_m=GSD, full_px=int(round((win[2] - win[0]) / GSD)),
                         origin_x=win[0], origin_y=win[1], review_order=k, stratum=stratum))
    json.dump(dict(type="FeatureCollection", features=feats), open(out / "labels.geojson", "w"))
    pd.DataFrame(wins).to_parquet(out / "windows.parquet", index=False)
    json.dump(dict(layers=["rgb"] + list(layers), year=config.get().year), open(out / "queue.json", "w"))
    print(f"queue: {len(feats)} buildings -> {out}", flush=True)
    return len(feats)
