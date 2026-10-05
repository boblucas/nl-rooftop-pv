"""Checks against real local data (skipped unless configured; see docs/REPRODUCE.md#smoke-test).

    NLPV_TEST_CONFIG=/path/local.yaml          overlay with imagery / 3DBAG / cameras / labels / model paths
    NLPV_TEST_REFERENCE=/path/train/v10        an existing training directory to compare rebuilt samples with
    NLPV_TEST_AREA_RUN=/path/national_area     an existing national area pass to compare the smoke tiles with
    NLPV_TEST_TILES=75000_454000               tiles for the GPU smoke test
    pytest -m realdata            (CPU)        pytest -m "realdata and gpu"   (GPU, < 3 GB, ~30 s)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nlpv import config

CFG = os.environ.get("NLPV_TEST_CONFIG")
pytestmark = [pytest.mark.realdata, pytest.mark.skipif(not CFG, reason="NLPV_TEST_CONFIG not set")]


@pytest.fixture(scope="module")
def real_cfg():
    c = config.activate([str(config.REPO_ROOT / "configs" / "2026.yaml"), CFG])
    yield c
    config.get.cache_clear()


@pytest.mark.skipif(not os.environ.get("NLPV_TEST_REFERENCE"), reason="NLPV_TEST_REFERENCE not set")
def test_label_rebuild_matches_reference(real_cfg):
    from nlpv.labels.check import check_human
    df = check_human(real_cfg.path("labels.dir"), os.environ["NLPV_TEST_REFERENCE"], n=9, images=True,
                     kinds=["local2026", "national2026"])
    assert df.label_equal.all() and df.region_equal.all() and df.image_equal.all()


@pytest.mark.gpu
def test_smoke_tile_matches_production(real_cfg, tmp_path):
    from nlpv import national
    tiles = [tuple(int(v) for v in t.split("_")) for t in os.environ.get("NLPV_TEST_TILES", "75000_454000").split(",")]
    national.smoke(real_cfg.path("models.area"), tiles, tmp_path, batch=1)
    ref = os.environ.get("NLPV_TEST_AREA_RUN")
    for x, y in tiles:
        a = pd.read_parquet(tmp_path / f"{x}_{y}.parquet").set_index("pand_id")
        assert len(a) > 0 and (a.cs_area >= 0).all()
        if ref:
            b = pd.read_parquet(Path(ref) / f"{x}_{y}.parquet").set_index("pand_id").loc[a.index]
            assert np.allclose(a.lean_c0, b.lean_c0) and np.allclose(a.cs_roof, b.cs_roof)   # ownership identical
            # eager vs torch.compile numerics: per-building PV area within 0.5 m2, totals within 0.5 %
            assert (a.cs_area - b.cs_area).abs().max() < 0.5
            assert abs(a.cs_area.sum() - b.cs_area.sum()) <= 0.005 * max(1.0, b.cs_area.sum())
