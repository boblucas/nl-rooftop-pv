"""Merge, presence classifier, yield table lookup and artifact assembly on tiny synthetic inputs."""
import json

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from nlpv.yield_table import AZ, TILT, YieldTable


def synthetic_yield_table(path):
    """3 locations; yield = 1000 + 2 * tilt * cos(az - 180) (+50 for rack); IDW-able, analytic in az/tilt."""
    rows = []
    for name, lat, lon in (("a", 52.0, 5.0), ("b", 52.5, 6.0), ("c", 51.5, 4.5)):
        for mount in ("flush", "rack"):
            for t in TILT:
                for a in AZ:
                    y = 1000 + 2 * t * np.cos(np.radians(a - 180)) + (50 if mount == "rack" else 0)
                    rows.append(dict(loc=name, lat=lat, lon=lon, mount=mount, azimuth=a, tilt=t, poa_kwh_m2=y * 1.2,
                                     yield_kwh_kwp=y, p99_kw_kwp=0.7, max_kw_kwp=0.8, summer_peak_hour=13))
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_yield_lookup_bilinear(tmp_path):
    p = tmp_path / "yt.parquet"
    synthetic_yield_table(p)
    yt = YieldTable(p)
    f = yt.factors([140000, 140000, 140000], [456000] * 3, [180, 90, 182.5], [30, 30, 31.25], ["flush", "rack", "flush"])
    assert f.yield_kwh_kwp[0] == pytest.approx(1000 + 60, abs=1e-6)
    assert f.yield_kwh_kwp[1] == pytest.approx(1050 + 2 * 30 * np.cos(np.radians(-90)), abs=1e-6)
    # bilinear between grid nodes (az 180/185, tilt 30/32.5)
    corners = [1000 + 2 * t * np.cos(np.radians(a - 180)) for t in (30, 32.5) for a in (180, 185)]
    assert f.yield_kwh_kwp[2] == pytest.approx(np.mean(corners), abs=1e-6)


def test_merge_area_rule_and_fallback():
    from nlpv.merge import merge_frames
    pres = pd.DataFrame(dict(pand_id=["a", "b", "c"], p_pv=[0.9, 0.8, 0.1], pv=[True, True, False], pv_area_m2=[20.0, 15.0, 0.0],
                             x=0.0, y=0.0, footprint_m2=100.0, build_year=2000))
    area = pd.DataFrame(dict(pand_id=["a", "b", "c", "new1", "new2"], a_cs=[18.0, 0.5, 3.0, 40.0, 0.2], a_att=[1.0, 0.0, 0.0, 0.0, 0.0],
                             a_phys=[22.0, 0.6, 3.3, 45.0, 0.2], x=0.0, y=0.0, footprint_m2=100.0, build_year=2025, bag_only=True))
    m = merge_frames(pres, area).set_index("pand_id")
    assert m.loc["a", "area_source"] == "area_model" and m.loc["a", "pv_area_m2"] == pytest.approx(19.0)
    assert m.loc["a", "pv_area_phys_m2"] == pytest.approx(22.0 + 1.0 * 22.0 / 18.0)
    assert m.loc["b", "area_source"] == "presence_model" and m.loc["b", "pv_area_m2"] == 15.0   # area model < 1 m2
    assert not m.loc["c", "pv"] and m.loc["c", "pv_area_m2"] == 0.0                          # presence decides
    assert m.loc["new1", "pv"] and m.loc["new1", "presence_source"] == "area_rule_new_bag"
    assert not m.loc["new2", "pv"]


def test_presence_classifier_lofo(tmp_path):
    from nlpv.presence.classifier import AREA, OTHER, fit, lofo
    rng = np.random.default_rng(0)
    n = 400
    truth = rng.random(n) < 0.4
    df = pd.DataFrame({c: 0.0 for c in AREA + OTHER + ["c2_area"]}, index=range(n))
    df["cs_area"] = np.where(truth, rng.uniform(5, 40, n), rng.exponential(0.3, n))
    for c in ("c0_area", "c1_area", "c2_area", "fp_area", "cs_hi", "cs_soft", "cs_lo", "cs_majority", "cs_maxcomp"):
        df[c] = df.cs_area * rng.uniform(0.8, 1.2, n)
    df["cs_roof"] = 100.0; df["footprint_m2"] = 100.0
    df["truth"] = truth; df["fold"] = np.arange(n) % 5; df["sample_id"] = [f"s{i}" for i in range(n)]
    p, thr = lofo(df)
    assert ((p >= thr) == truth).mean() > 0.95
    csvs = []
    for f in range(5):
        c = tmp_path / f"f{f}.csv"; df[df.fold == f].to_csv(c, index=False); csvs.append(c)
    clf, t = fit(csvs, tmp_path / "clf.joblib")
    assert 0 < t < 1 and (tmp_path / "clf.joblib").exists()


def test_artifact_build(tmp_path):
    import geopandas as gpd  # noqa: F401
    from nlpv.artifact import build
    yt = tmp_path / "yt.parquet"; synthetic_yield_table(yt)
    nat = pd.DataFrame(dict(pand_id=["0000000000000001", "0000000000000002", "0000000000000003", "0000000000000004"],
                            x=[140000.0] * 4, y=[456000.0] * 4, pv=[True, True, True, False], p_pv=[0.9, 0.9, 0.9, 0.1],
                            presence_source="classifier", pv_area_m2=[30.0, 200.0, 10.0, 0.0], area_source="area_model",
                            footprint_m2=100.0, build_year=2000, unit_id=["u1", "u1", "u3", "u4"], unit_n_pand=[2, 2, 1, 1]))
    nat.to_parquet(tmp_path / "national.parquet", index=False)
    fac = tmp_path / "facets"; fac.mkdir()
    pd.DataFrame(dict(pand_id=["0000000000000001", "0000000000000001", "0000000000000002"], plane=[0, 1, 0],
                      slope_deg=[40.0, 40.0, 2.0], azimuth_deg=[180.0, 0.0, 90.0], share=[0.75, 0.25, 1.0],
                      flat=[False, False, True])).to_parquet(fac / "1_1_facets.parquet", index=False)
    flat = tmp_path / "flat"; flat.mkdir()
    pd.DataFrame(dict(pand_id=["0000000000000002", "0000000000000002"], array=[0, 1], area_m2=[150.0, 50.0],
                      mount_type=["east_west", "flat_or_unresolved"], facing_az=[95.0, np.nan], facing_az2=[275.0, np.nan],
                      tilt_deg=[11.5, np.nan], confidence=[0.6, 0.0])).to_parquet(flat / "1_1.parquet", index=False)
    bag = tmp_path / "pand.parquet"
    pd.DataFrame(dict(pand_id=["0000000000000002"], geometry_wkb=[box(0, 0, 30, 10).wkb])).to_parquet(bag, index=False)
    cbs = tmp_path / "cbs"; cbs.mkdir()
    rows = [dict(SectorEnVermogensklasse=s, RegioS="NL01  ", Perioden="2025JJ00", OpgesteldVermogenVanZonnepanelen_2=v)
            for s, v in (("A050176", 30.0), ("A050177", 20.0), ("A050178", 10.0), ("A050179", 10.0), ("E007037", 25.0))]
    json.dump(rows, open(cbs / "data.json", "w"))
    out = tmp_path / "artifact"
    build(tmp_path / "national.parquet", fac, flat, out, bag, cbs, "2025JJ00", yt)
    F = pd.read_parquet(out / "facets.parquet")
    B = pd.read_parquet(out / "buildings.parquet")
    U = pd.read_parquet(out / "units.parquet")
    meta = json.load(open(out / "metadata.json"))
    assert F.kwp.sum() == pytest.approx(40.0)                       # calibrated to CBS NL01 rooftop kWp (30 + 10)
    assert set(F.source) == {"roof_plane", "flat_ahn", "flat_sibling", "unknown"}
    b1 = F[F.pand_id == "0000000000000001"]
    assert b1.area_proj_m2.sum() == pytest.approx(30.0)
    assert (b1.mount == "flush").all() and set(b1.azimuth_deg) == {180.0, 0.0}
    ew = F[(F.pand_id == "0000000000000002") & (F.source == "flat_ahn")]
    assert len(ew) == 2 and set(ew.mount) == {"rack_ew"}             # east-west = two half-area facets
    assert F[F.pand_id == "0000000000000002"].area_proj_m2.sum() == pytest.approx(200.0)
    assert (F.area_panel_m2 >= F.area_proj_m2 - 1e-9).all()
    assert B.set_index("pand_id").loc["0000000000000004", "kwp"] == 0.0
    assert U.set_index("unit_id").loc["u1", "n_pand"] == 2
    assert meta["kwp_total"] == pytest.approx(40.0) and meta["cbs_period"] == "2025JJ00"
