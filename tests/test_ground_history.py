"""CPU tests of the ground metrics, the history rules and the ground recipe selection."""
import numpy as np
import pandas as pd

from nlpv.ground.evaluate import installations, summarize, window_metrics
from nlpv.ground.national import group_installations
from nlpv.history.aggregate import first_seen
from nlpv.history.shape import pool, present_shape
from nlpv.seg.train import subset_ids

Y = ["2021", "2022", "2023", "2024", "2025"]


def fs(v):
    return first_seen(dict(zip([f"p{y}" for y in Y], v)), Y, 2026)


def test_first_seen_rules():
    nan = float("nan")
    assert fs((1, 1, 1, 1, 1)) == 2021
    assert fs((0, 0, 0, 0, 0)) == 2026
    assert fs((0, 0, 1, 1, 1)) == 2023
    assert fs((1, 1, 0, 1, 1)) == 2021          # one missing year between present years is bridged
    assert fs((1, 0, 0, 1, 1)) == 2024          # two missing years are not
    assert fs((1, 1, 1, 1, 0)) == 2021          # 2025 missing between 2024 and 2026
    assert fs((nan, 1, 1, 1, 1)) == 2022        # no imagery: unknown, not absent
    assert fs((0, 1, nan, 1, 1)) == 2022


def test_pool_is_max_pool():
    rng = np.random.default_rng(0)
    m = rng.random((101, 99)) > 0.995
    p = pool(m)
    ref = np.zeros((102, 100), bool)
    ref[:101, :99] = m
    assert (p == ref.reshape(51, 2, 50, 2).any(axis=(1, 3))).all()


def test_present_shape_far_shift_rule():
    d = pd.DataFrame(dict(cover=[0.9, 0.9, 0.9, 0.3], dice=[0.5, 0.5, 0.8, 0.9], dy_m=[1.0, 8.0, 8.0, 0.0], dx_m=[0.0, 0.0, 0.0, 0.0]))
    assert present_shape(d).tolist() == [True, False, True, False]


def test_grouping_closes_3m_gaps():
    pv = np.zeros((200, 400), bool)
    pv[50:100, 20:60] = True
    pv[50:100, 90:130] = True        # 30 px = 2.4 m gap: same installation
    pv[50:100, 200:240] = True       # 70 px = 5.6 m gap: separate
    n, lab = group_installations(pv)
    assert len(set(np.unique(lab[pv]))) == 2


def test_window_metrics_detects_and_counts_false_installations():
    lab = np.zeros((300, 300), np.uint8)
    lab[100:150, 100:200] = 1                    # 32 m2 installation
    p = np.zeros((300, 300), np.float32)
    p[100:150, 100:190] = 0.9                    # 90 % found
    p[250:280, 20:60] = 0.9                      # false installation on verified not-PV
    r = window_metrics(p, lab, whole=True)
    assert len(r["inst"]) == 1 and r["inst"][0]["cover"] > 0.85 and r["fp"] == 1
    res, _ = summarize([dict(r, win="w")])
    assert res["all"]["recall"] == 1.0 and res["all"]["precision"] == 0.5
    inst, n = installations(lab)
    assert n == 1


def test_ground_rounds_selection():
    meta = [dict(sample_id="bag-1", kind="local2026", source_round="local2026", subset="train"),
            dict(sample_id="g1-1", kind="ground", source_round="ground_g1", subset="train"),
            dict(sample_id="g3-1", kind="ground", source_round="ground_g3_agent", subset="train"),
            dict(sample_id="g3r-1", kind="ground", source_round="ground_g3_reviewed", subset="train"),
            dict(sample_id="g2t-1", kind="ground", source_round="ground_test", subset="test")]
    assert subset_ids(meta, None) == {"bag-1"}
    assert subset_ids(meta, None, ["ground_g1", "ground_g3_agent"]) == {"bag-1", "g1-1", "g3-1"}
    assert "g2t-1" not in subset_ids(meta, None, ["ground_test"])
