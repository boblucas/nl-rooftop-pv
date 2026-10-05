"""Synthetic geometry: relief displacement, candidate cameras, owner maps, lean selection, owned area."""
import numpy as np
import pytest
from shapely.geometry import box

from conftest import square


def test_displacement_formula():
    from nlpv.parallax import displacement
    dx, dy = displacement(100.0, 0.0, 10.0, 0.0, 0.0, 0.0, 1000.0)
    assert dx == pytest.approx(100 * 10 / 990)
    assert dy == 0.0
    # roof at ground level does not move; camera below the roof is clamped (no blow-up)
    assert displacement(50, 50, 0.0, 0.0, 0, 0, 1000) == (0.0, 0.0)
    assert np.isfinite(displacement(50, 50, 10.0, 0.0, 0, 0, 5.0)[0])


def test_candidate_cameras_strips(cfg):
    from nlpv.parallax import candidate_cameras, cameras
    d, _ = cameras()
    idx, dist = candidate_cameras([10.0], [300.0])
    c0, c1, c2 = (d.iloc[idx[0, j]] for j in range(3))
    assert (c0.X, c0.Y) == (0.0, 0.0)            # nearest exposure, strip y = 0
    assert c1.Y == 800.0                          # nearest on the other side of the strip axis
    assert c2.Y == 0.0 and c2.X != c0.X           # next exposure on the same strip
    far_idx, far_dist = candidate_cameras([0.0], [5000.0])
    assert np.isinf(far_dist[0]).all()            # nothing within 1.5 km


def scene_two_buildings():
    return {
        "A": dict(ground_z_m=0.0, footprint=square(100, 300, 10), year=2000, greenhouse=False, glass_roof=False,
                  planes=[dict(geometry=square(100, 300, 10), height_p50_m=10.0, slope_deg=0.0, azimuth_deg=0.0)]),
        "B": dict(ground_z_m=0.0, footprint=square(130, 300, 8), year=2000, greenhouse=False, glass_roof=False,
                  planes=[]),  # no LoD2.2: footprint at ground + 3 m
    }


def test_owner_map_displaces_towards_camera(cfg):
    from nlpv.ownership import owner_map
    from nlpv.parallax import cameras
    d, _ = cameras()
    cam = d[(d.X == 0) & (d.Y == 0)].iloc[0]
    sc = scene_two_buildings()
    ids = list(sc)
    bounds = (90.0, 290.0, 150.0, 320.0)
    shape_hw = (int(30 / 0.08), int(60 / 0.08))
    om0 = owner_map(sc, ids, bounds, shape_hw, [None, None])
    om = owner_map(sc, ids, bounds, shape_hw, [cam, cam])
    ys, xs = np.nonzero(om0 == 1)
    ys1, xs1 = np.nonzero(om == 1)
    shift_x = (xs1.mean() - xs.mean()) * 0.08
    shift_y = -(ys1.mean() - ys.mean()) * 0.08
    f = 10.0 / 990.0
    assert shift_x == pytest.approx(f * 105.0, abs=0.08)   # away from the nadir point (0, 0)
    assert shift_y == pytest.approx(f * 305.0, abs=0.08)
    # footprint proxy keeps its area (OpenCV fills boundary pixels on both edges: 101 x 101 px for 8 x 8 m)
    assert (om == 2).sum() == pytest.approx(64 / 0.0064, rel=0.03)


def test_lean_scores_prefer_aligned_camera(cfg):
    from nlpv.ownership import lean_scores, owner_map
    from nlpv.parallax import cameras
    d, _ = cameras()
    cam_a = d[(d.X == 0) & (d.Y == 0)].iloc[0]
    cam_b = d[(d.X == 0) & (d.Y == 800)].iloc[0]
    sc = {"A": scene_two_buildings()["A"]}
    sc["A"]["planes"][0]["height_p50_m"] = 25.0           # tall: ~2.6 m apart between the two cameras
    bounds = (90.0, 290.0, 130.0, 330.0)
    hw = (500, 500)
    maps = [owner_map(sc, ["A"], bounds, hw, [c]) for c in (cam_a, cam_b)]
    img = np.zeros(hw + (3,), np.uint8)
    img[maps[0] == 1] = 220                                # the photo shows the roof where camera A puts it
    centre = np.array([[250.0, 250.0]])
    s = lean_scores(img, maps, centre, radius_px=200)
    assert s[0, 0] > 2 * s[0, 1]


def test_owner_stats_owned_area(cfg):
    from nlpv.ownership import owner_stats
    om = np.zeros((200, 200), np.int32)
    om[20:120, 20:120] = 1                                 # building 1: 8 x 8 m
    om[20:120, 140:190] = 2
    prob = np.zeros((200, 200), np.uint8)
    prob[40:65, 40:65] = 230                               # 2 x 2 m of confident PV on building 1
    prob[40:65, 125:135] = 230                             # PV on unowned ground right next to building 2
    feats = owner_stats(prob, [om], om, 3, tags=["cs"])
    assert feats["cs_area"][1] == pytest.approx(25 * 25 * 0.0064)
    assert feats["cs_area"][2] == 0.0
    assert feats["cs_hi"][1] == pytest.approx(feats["cs_area"][1])
    assert feats["cs_attached"][1] > 0 or feats["cs_attached"][2] > 0   # unowned component attached within 1.5 m
    assert feats["cs_roof"][1] == pytest.approx(100 * 100 * 0.0064)
    assert feats["cs_max"][1] == pytest.approx(230 / 255)
