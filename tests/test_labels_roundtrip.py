"""Label vectors <-> rasters: pixel-edge polygons rasterise back bit-exactly; build() writes the training format."""
import json

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import MultiPolygon, box

from nlpv.raster import rasterize_exact, vectorize


def random_label(rng, h=120, w=140):
    lab = np.full((h, w), 255, np.uint8)
    lab[rng.random((h, w)) < 0.3] = 0
    for _ in range(6):                                  # blobs, holes, diagonal touches
        y, x = rng.integers(0, h - 20), rng.integers(0, w - 20)
        lab[y:y + rng.integers(3, 20), x:x + rng.integers(3, 20)] = 1
    lab[5, 5] = 1; lab[6, 6] = 1                        # corner-touching pixels
    lab[50:60, 50:60] = 1; lab[54:56, 54:56] = 0        # hole
    return lab


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vectorise_rasterise_exact(seed):
    rng = np.random.default_rng(seed)
    lab = random_label(rng)
    b = (120000.0, 480000.0, 120000.0 + lab.shape[1] * 0.08, 480000.0 + lab.shape[0] * 0.08)
    rec = np.full(lab.shape, 255, np.uint8)
    for v in (0, 1):
        polys = vectorize(lab == v, b)
        rasterize_exact([MultiPolygon(polys)], b, out=rec, value=v)
    assert (rec == lab).all()


def test_build_from_release(tmp_path):
    import geopandas as gpd
    from nlpv.labels.build import build
    rng = np.random.default_rng(3)
    lab = random_label(rng, 100, 100)
    ring = np.zeros_like(lab, bool)
    ring[30:32, 30:40] = True
    lab[ring] = 0
    b = (100000.0, 400000.0, 100008.0, 400008.0)
    region = np.zeros_like(lab, bool); region[20:80, 20:80] = True
    rel = tmp_path / "labels"; rel.mkdir()
    S = gpd.GeoDataFrame([dict(sample_id="nat-0000000000000001", pand_id="0000000000000001", kind="national2026",
                               source_round="national_r1", subset="train", verdict="present", truth=True, dense=True,
                               label_type="mask", trusted_outline=True, stratum="random_vbo", minx=b[0], miny=b[1], maxx=b[2],
                               maxy=b[3], width_px=100, height_px=100, gsd_m=0.08, image_source="ortho_2026_tiles", image_layer="",
                               image_source_px=100, label_position="mosaic_2026", label_date="2026-10-03",
                               footprint_wkb=box(100002, 400002, 100006, 400006).wkb)], geometry=[box(*b)], crs=28992)
    S.to_parquet(rel / "samples.parquet")
    polys = [dict(sample_id="nat-0000000000000001", cls="pv", geometry=MultiPolygon(vectorize(lab == 1, b))),
             dict(sample_id="nat-0000000000000001", cls="not_pv", geometry=MultiPolygon(vectorize((lab == 0) & ~ring, b))),
             dict(sample_id="nat-0000000000000001", cls="not_pv_edge_ring", geometry=MultiPolygon(vectorize(ring, b)))]
    gpd.GeoDataFrame(polys, crs=28992).to_parquet(rel / "label_polygons.parquet")
    gpd.GeoDataFrame([dict(sample_id="nat-0000000000000001", geometry=MultiPolygon(vectorize(region, b)))], crs=28992).to_parquet(
        rel / "target_regions.parquet")
    out = build(rel, tmp_path / "train", images=False, workers=1)
    z = np.load(out / "human" / "nat-0000000000000001.npz")
    assert (z["label"] == lab).all() and (z["region"] == region).all()
    meta = json.load(open(out / "human.json"))
    assert meta[0]["bounds"] == list(b) and meta[0]["dense"] and meta[0]["footprint"]["type"] == "Polygon"
    out2 = build(rel, tmp_path / "train_v9", images=False, workers=1, edge_rings=False)   # without the v10 ring
    z2 = np.load(out2 / "human" / "nat-0000000000000001.npz")
    assert (z2["label"][ring] == 255).all() and (z2["label"][~ring] == lab[~ring]).all()


def test_folds_are_spatial_blocks():
    from nlpv.evaluate.folds import fold_of_bounds
    a = fold_of_bounds((100010, 400010, 100074, 400074))
    b = fold_of_bounds((101500, 401500, 101564, 401564))   # same 2 km block
    assert a == b and 0 <= a < 5


def test_cvat_rle_and_utrecht_names():
    from lxml import etree
    from nlpv.labels.external import decode_cvat_mask, utrecht_name
    el = etree.fromstring('<mask label="pv_panel" left="2" top="1" width="3" height="2" rle="1, 3, 2"/>')
    m = decode_cvat_mask(el, (4, 6))
    expect = np.zeros((4, 6), np.uint8)
    expect[1, 3:5] = 1; expect[2, 2] = 1          # runs: 1 bg, 3 fg, 2 bg inside the 3 x 2 box
    assert (m == expect).all()
    assert utrecht_name("utrecht-training-100000.5-396604") == ("training", "100000.5,396604.jpg")
    assert utrecht_name("utrecht-testing-1-2") == ("testing", "1,2.jpg")
