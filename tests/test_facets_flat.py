"""Orientation layer on synthetic inputs: facet split by roof plane, flat-roof DSM classification."""
import math

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box


def test_facets_split_by_plane(cfg):
    from nlpv.national import MARGIN
    from nlpv.orientation.facets import facets_from_prob
    # gable roof: south plane (azimuth 180) and north plane (azimuth 0), 40 deg; 2 m above ground at eaves
    x0, y0 = 100.0, 300.0
    south = box(x0, y0, x0 + 10, y0 + 5)
    north = box(x0, y0 + 5, x0 + 10, y0 + 10)
    sc = {"P": dict(ground_z_m=0.0, footprint=box(x0, y0, x0 + 10, y0 + 10), year=2000, greenhouse=False, glass_roof=False,
                    planes=[dict(geometry=south, height_p50_m=6.0, slope_deg=40.0, azimuth_deg=180.0),
                            dict(geometry=north, height_p50_m=6.5, slope_deg=40.0, azimuth_deg=0.0)])}
    bounds = (x0 - 20 - MARGIN, y0 - 20 - MARGIN, x0 + 30 + MARGIN, y0 + 30 + MARGIN)
    n = int(round((bounds[2] - bounds[0]) / 0.08))
    m = int(round(MARGIN / 0.08))
    prob = np.zeros((n - 2 * m, n - 2 * m), np.uint8)
    # PV on the south plane (as seen leaning away from the camera at (0, 0): shifted by ~+0.6 m, +1.8 m)
    def px(x, y):
        return int(round((y0 + 30 - y) / 0.08)), int(round((x - (x0 - 20)) / 0.08))
    r0, c0 = px(x0 + 2, y0 + 4.5)
    r1, c1 = px(x0 + 8, y0 + 2)
    prob[r0:r1, c0:c1] = 220
    lean = pd.DataFrame(dict(lean_c0=[1.0], lean_c1=[0.5], cs_area=[12.0]), index=pd.Index(["P"], name="pand_id"))
    df = facets_from_prob(sc, lean, bounds, prob)
    assert set(df.plane) <= {0, 1}
    s = df.set_index("plane")
    assert s.loc[0, "share"] > 0.9                         # nearly all PV on the south plane
    assert s.loc[0, "azimuth_deg"] == 180.0
    assert df.area_m2.sum() == pytest.approx(12.0)        # shares scale the building's owned area
    assert s.loc[0, "area_phys_m2"] == pytest.approx(s.loc[0, "area_m2"] / math.cos(math.radians(40)))
    assert not s.loc[0, "flat"]


def _box_sample(f, X, Y, res=0.5, k=6):
    """Mean of f over each 0.5 m cell (box sampling like a DSM rasteriser)."""
    o = (np.arange(k) + 0.5) / k * res - res / 2
    acc = np.zeros_like(X)
    for dx in o:
        for dy in o:
            acc += f(X + dx, Y + dy)
    return acc / (k * k)


def _synthetic_array(profile, tilt_deg, period, axis="x"):
    """40 x 40 m flat roof at 10 m with a 20 x 20 m array of racks; returns z, C (PV cells), R (plain roof), X, Y."""
    res = 0.5
    n = 80
    X, Y = np.meshgrid(np.arange(n) * res + res / 2, -(np.arange(n) * res + res / 2))
    t = math.tan(math.radians(tilt_deg))

    def surf(x, y):
        u = x if axis == "x" else y
        ph = np.mod(u, period) / period
        if profile == "tent":       # symmetric: up half a period, down half a period
            h = np.where(ph < 0.5, ph, 1 - ph) * period * t
        else:                       # sawtooth: gentle rise along +u, steep drop -> faces -u
            h = ph * period * t
        inside = (x > 10) & (x < 30) & (y < -10) & (y > -30)
        return 10.0 + np.where(inside, 0.15 + h, 0.0)
    z = _box_sample(surf, X, Y).astype(np.float32)
    C = (X > 11) & (X < 29) & (Y < -11) & (Y > -29)
    R = ~((X > 9) & (X < 31) & (Y < -9) & (Y > -31))
    return z, C, R, X, Y


def test_flat_east_west_tents():
    from nlpv.orientation.flat import TILT_CAL, classify, dsm_features
    z, C, R, X, Y = _synthetic_array("tent", 12.0, 2.4, axis="x")      # rows run north-south: faces east and west
    f, _ = dsm_features(z, C, R, X, Y)
    out = classify(f)
    assert out["mount_type"] == "east_west"
    assert min(abs(out["facing_az"] - 90), abs(out["facing_az"] - 270)) < 5
    assert out["tilt_deg_raw"] == pytest.approx(12.0, abs=1.0)        # harmonic estimator, box-sampling corrected
    a, b = TILT_CAL["east_west"]
    assert out["tilt_deg"] == pytest.approx(a + b * out["tilt_deg_raw"])


def test_flat_single_facing_south_rows():
    from nlpv.orientation.flat import classify, dsm_features
    # sawtooth along y (north): gentle rise to the north, steep back edge -> panels face south; 1.6 m pitch
    z, C, R, X, Y = _synthetic_array("saw", 14.0, 1.6, axis="y")
    f, _ = dsm_features(z, C, R, X, Y)
    out = classify(f)
    assert out["mount_type"] == "single_facing"
    assert abs(((out["facing_az"] - 180) + 180) % 360 - 180) < 10


def test_flat_absent_in_ahn():
    from nlpv.orientation.flat import classify, dsm_features
    z, C, R, X, Y = _synthetic_array("tent", 0.0, 2.4)
    z = np.where(np.isfinite(z), 10.0, z).astype(np.float32)          # bare roof: panels newer than the DSM
    f, _ = dsm_features(z, C, R, X, Y)
    assert classify(f)["mount_type"] == "absent_in_ahn"
