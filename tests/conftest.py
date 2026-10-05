"""Shared fixtures: a throw-away configuration with synthetic cameras (two flight strips)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from nlpv import config


def strip_cameras():
    """Two east-west flight strips (y = 0 and y = 800 m), exposures every 200 m, 1000 m above ground."""
    rows = []
    for k, y in enumerate((0.0, 800.0)):
        for x in np.arange(-2000.0, 2001.0, 200.0):
            rows.append(dict(BESTANDSNAAM=f"s{k}_{int(x)}", X=x, Y=y, Z=1000.0, YAW=90.0, ROLL=0.0, PITCH=0.0, block="1_1"))
    return pd.DataFrame(rows)


@pytest.fixture
def cfg(tmp_path):
    """Activate a config whose data_root is tmp_path, with synthetic cameras."""
    from nlpv import parallax
    cams = tmp_path / "cameras.parquet"
    strip_cameras().to_parquet(cams, index=False)
    data = {"year": 2026, "data_root": str(tmp_path), "cameras": {"parquet": str(cams)},
            "ahn": {"ahn6_year": 2025}, "imagery": {"dir": str(tmp_path / "ortho"), "tile_name": "t_{x}_{y}.tif"}}
    p = tmp_path / "test.yaml"
    p.write_text(yaml.safe_dump(data))
    c = config.activate([str(p)])
    parallax.cameras.cache_clear()
    yield c
    parallax.cameras.cache_clear()
    config.get.cache_clear()


def square(x0, y0, size):
    from shapely.geometry import box
    return box(x0, y0, x0 + size, y0 + size)
