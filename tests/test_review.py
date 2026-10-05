"""Review app round trip on a synthetic queue: serve, answer, read answers, score against a product."""
import importlib
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def make_queue(d):
    (d / "img").mkdir(parents=True)
    wins, feats = [], []
    for k, pid in enumerate(["0000000000000001", "0000000000000002"]):
        name = f"REV-{pid}"
        Image.fromarray(np.zeros((100, 100, 3), np.uint8)).save(d / "img" / f"{name}.jpg")
        ox, oy = 1000.0 + 100 * k, 2000.0
        wins.append(dict(window=name, window_m=8.0, px_m=0.08, full_px=100, origin_x=ox, origin_y=oy, review_order=k + 1, stratum="random_vbo"))
        ring = [[ox + 2, oy + 2], [ox + 6, oy + 2], [ox + 6, oy + 6], [ox + 2, oy + 6], [ox + 2, oy + 2]]
        feats.append(dict(type="Feature", geometry=dict(type="Polygon", coordinates=[ring]),
                          properties=dict(label_id=f"REV:{pid}", pand_id=pid, window=name, note="", stratum="random_vbo")))
    pd.DataFrame(wins).to_parquet(d / "windows.parquet", index=False)
    json.dump(dict(type="FeatureCollection", features=feats), open(d / "labels.geojson", "w"))
    json.dump(dict(layers=["rgb"], year=2026), open(d / "queue.json", "w"))


def test_review_roundtrip(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    q = tmp_path / "queue"
    make_queue(q)
    monkeypatch.setenv("NLPV_REVIEW_QUEUE", str(q))
    import nlpv.review.app as app_mod
    app_mod = importlib.reload(app_mod)
    c = TestClient(app_mod.app)
    data = c.get("/api/data").json()
    assert len(data["windows"]) == 2
    ring_px = data["windows"][0]["labels"][0]["rings"][0]
    assert ring_px[0] == pytest.approx([25.0, 75.0])                 # RD -> window pixels (origin lower-left)
    assert c.get(f"/img/rgb/{data['windows'][0]['window']}").status_code == 200
    assert c.post("/api/answer", json=dict(label_id="REV:0000000000000001", verdict="present",
                                           drawn_mask_rings=[[[30, 30], [60, 30], [60, 60]]])).status_code == 200
    assert c.post("/api/answer", json=dict(label_id="REV:0000000000000002", verdict="absent")).status_code == 200
    assert c.post("/api/answer", json=dict(label_id="REV:0000000000000002", verdict="maybe")).status_code == 400
    from nlpv.review.ingest import answers, score
    a = answers(q).set_index("pand_id")
    assert a.loc["0000000000000001", "verdict"] == "present"
    x, y = a.loc["0000000000000001", "rings_rd"][0][0]
    assert (x, y) == pytest.approx((1000 + 30 * 0.08, 2000 + 8 - 30 * 0.08))
    prod = tmp_path / "p.parquet"
    pd.DataFrame(dict(pand_id=["0000000000000001", "0000000000000002"], pv=[True, True])).to_parquet(prod)
    s = score(q, prod).set_index("stratum")
    assert s.loc["all", "tp"] == 1 and s.loc["all", "fp"] == 1
    assert len(open(q / "review_log.jsonl").readlines()) == 2
