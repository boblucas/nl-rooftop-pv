"""Minimal expert review app (FastAPI) for a queue built by `nlpv review queue`.

    NLPV_REVIEW_QUEUE=/path/to/queue uvicorn nlpv.review.app:app --host 127.0.0.1 --port 8050
or  nlpv review serve --queue /path/to/queue

Answers go to <queue>/review.json (atomic rewrite) and <queue>/review_log.jsonl (append-only):
{label_id: {pand_id, window, verdict: present|absent|unsure, comment, drawn_mask_rings (window pixels), ts}}.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

STATIC = Path(__file__).resolve().parent / "static"
QUEUE = Path(os.environ.get("NLPV_REVIEW_QUEUE", "."))
REVIEW = QUEUE / "review.json"
LOG = QUEUE / "review_log.jsonl"
_lock = threading.Lock()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_queue():
    wins = pd.read_parquet(QUEUE / "windows.parquet").sort_values("review_order")
    feats = json.load(open(QUEUE / "labels.geojson"))["features"]
    qmeta = json.load(open(QUEUE / "queue.json")) if (QUEUE / "queue.json").exists() else {"layers": ["rgb"]}
    by_win = {}
    for f in feats:
        by_win.setdefault(f["properties"]["window"], []).append(f)
    out = []
    for w in wins.to_dict("records"):
        labels = []
        for f in by_win.get(w["window"], []):
            g = f["geometry"]
            polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
            rings = [[[(x - w["origin_x"]) / w["px_m"], (w["origin_y"] + w["window_m"] - y) / w["px_m"]] for x, y, *_ in ring]
                     for poly in polys for ring in poly]
            p = f["properties"]
            labels.append(dict(id=p["label_id"], pand_id=p["pand_id"], note=p.get("note", ""), stratum=p.get("stratum", ""), rings=rings))
        layers = [l for l in qmeta["layers"] if (QUEUE / ("img" if l == "rgb" else f"img_{l}") / f"{w['window']}.jpg").exists()]
        out.append(dict(window=w["window"], full_px=int(w["full_px"]), px_m=float(w["px_m"]), layers=layers, labels=labels))
    return out


def load_review():
    if REVIEW.exists():
        return json.load(open(REVIEW))
    return {"labels": {}}


DATA = load_queue() if (QUEUE / "windows.parquet").exists() else []
STATE = load_review()
app = FastAPI(title="nlpv review")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/static/{name}")
def static(name: str):
    p = STATIC / name
    if p.parent != STATIC or not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/data")
def data():
    return JSONResponse(dict(windows=DATA, review=STATE))


@app.get("/img/{layer}/{window}")
def image(layer: str, window: str):
    if "/" in window or ".." in window or "/" in layer:
        raise HTTPException(400)
    p = QUEUE / ("img" if layer == "rgb" else f"img_{layer}") / f"{window}.jpg"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg")


class Answer(BaseModel):
    label_id: str
    verdict: str | None = None
    comment: str | None = None
    drawn_mask_rings: list[list[list[float]]] | None = None


@app.post("/api/answer")
def answer(a: Answer):
    if a.verdict not in (None, "present", "absent", "unsure"):
        raise HTTPException(400, "verdict must be present / absent / unsure")
    lab = next((l for w in DATA for l in w["labels"] if l["id"] == a.label_id), None)
    win = next((w["window"] for w in DATA for l in w["labels"] if l["id"] == a.label_id), None)
    if lab is None:
        raise HTTPException(404, "unknown label")
    if a.drawn_mask_rings is not None and (len(a.drawn_mask_rings) > 50 or any(len(r) > 500 for r in a.drawn_mask_rings)):
        raise HTTPException(400, "too many polygons / vertices")
    with _lock:
        rec = STATE["labels"].get(a.label_id, {})
        rec.update(pand_id=lab["pand_id"], window=win, ts=_now())
        for k in ("verdict", "comment", "drawn_mask_rings"):
            v = getattr(a, k)
            if v is not None:
                rec[k] = v
        rec["drawn_mask_coordinate_system"] = "window-pixel"
        STATE["labels"][a.label_id] = rec
        STATE["updated"] = _now()
        tmp = REVIEW.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(STATE, indent=1, sort_keys=True))
        os.replace(tmp, REVIEW)
        with open(LOG, "a") as fh:
            fh.write(json.dumps(dict(label_id=a.label_id, **rec), sort_keys=True) + "\n")
    return JSONResponse(dict(ok=True, record=rec))
