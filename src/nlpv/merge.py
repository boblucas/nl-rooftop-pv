"""Merge the two national passes into one per-BAG product.

presence  : p_pv / pv from the presence model + classifier (`nlpv presence apply`);
area      : owned PV area from the area model pass (more accurate masks, see docs/METHOD.md);
new BAG   : pand absent from the presence product (built after its BAG source / missing from
            3DBAG) get presence by the area rule: owned + attached area >= 1 m²;
roof units: buildings whose footprints touch (`nlpv roof-units`), as unit_* columns.

pv_area_m2       projected panel area (lean-corrected ownership + attached annex PV)
pv_area_phys_m2  in-plane (slope-corrected) panel area
area_source      'area_model', or 'presence_model' when the area model finds < 1 m² on a PV building
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

KWP_PER_M2 = 0.20   # placeholder density; the artifact calibrates kWp to CBS


def load_area_run(area_run, main_col="cs_area") -> pd.DataFrame:
    parts = []
    cols = ["pand_id", "x", "y", "valid_frac", "cs_area", "cs_attached", "cs_area_phys", "footprint_m2", "build_year", "bag_only"]
    for f in sorted(glob.glob(f"{area_run}/*_*.parquet")):
        try:
            d = pd.read_parquet(f, columns=cols + ([main_col] if main_col != "cs_area" else []))
        except Exception:  # noqa: BLE001 - empty tiles have no columns
            continue
        if len(d):
            if main_col != "cs_area":  # physical area keeps the per-building slope ratio of the p >= .5 mask
                d["cs_area_phys"] = d.cs_area_phys * (d[main_col] / d.cs_area.where(d.cs_area > 0)).fillna(0)
                d["cs_area"] = d[main_col]
                d = d.drop(columns=main_col)
            parts.append(d)
    area = pd.concat(parts, ignore_index=True).sort_values("valid_frac", ascending=False).drop_duplicates("pand_id")
    return area.rename(columns={"cs_area": "a_cs", "cs_attached": "a_att", "cs_area_phys": "a_phys"}).drop(columns="valid_frac")


def merge(presence_path, area_run, out_path, units_path=None, main_col="cs_area") -> dict:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pres = pd.read_parquet(presence_path)
    area = load_area_run(area_run, main_col)
    m = merge_frames(pres, area)
    if units_path and Path(units_path).exists():
        m = add_units(m, pd.read_parquet(units_path, columns=["pand_id", "unit_id", "unit_n_pand"]))
    m.to_parquet(out_path, index=False)
    s = dict(bags=int(len(m)), pv_bags=int(m.pv.sum()), pv_area_m2=float(m.pv_area_m2.sum()),
             pv_area_phys_m2=float(m.pv_area_phys_m2.sum()),
             area_from_area_model=int((m.area_source == "area_model").sum()),
             area_fallback=int((m.area_source == "presence_model").sum()),
             new_bag_buildings=int((m.presence_source == "area_rule_new_bag").sum()),
             new_bag_pv=int(((m.presence_source == "area_rule_new_bag") & m.pv).sum()))
    if "unit_id" in m:
        s.update(units=int(m.unit_id.nunique()), pv_units=int(m.loc[m.pv, "unit_id"].nunique()))
    json.dump(s, open(out_path.with_name("summary.json"), "w"), indent=1)
    print(json.dumps(s, indent=1))
    return s


def merge_frames(pres: pd.DataFrame, area: pd.DataFrame) -> pd.DataFrame:
    new = area[~area.pand_id.isin(pres.pand_id)].copy()
    new["pv"] = (new.a_cs.fillna(0) + new.a_att.fillna(0)) >= 1.0
    new["p_pv"] = np.nan
    new["pv_area_m2"] = 0.0
    new["presence_source"] = "area_rule_new_bag"
    pres = pres.assign(presence_source="classifier")
    m = pd.concat([pres.merge(area.drop(columns=["x", "y", "footprint_m2", "build_year", "bag_only"]), on="pand_id", how="left"), new],
                  ignore_index=True)
    a_proj = m.a_cs.fillna(0) + m.a_att.fillna(0)
    ratio = (m.a_phys / m.a_cs.where(m.a_cs > 0)).fillna(1.0).clip(1.0, 2.0)
    use_area = m.pv & (a_proj >= 1.0)
    old = m.pv_area_m2.fillna(0)
    m["area_source"] = np.where(~m.pv, "", np.where(use_area, "area_model", "presence_model"))
    m["pv_area_m2"] = np.where(m.pv, np.where(use_area, a_proj, old), 0.0)
    m["pv_area_phys_m2"] = np.where(m.pv, np.where(use_area, m.a_phys.fillna(0) + m.a_att.fillna(0) * ratio, old * ratio), 0.0)
    m["kwp_est"] = m.pv_area_phys_m2 * KWP_PER_M2
    return m.drop(columns=["a_cs", "a_att", "a_phys"])


def add_units(m: pd.DataFrame, u: pd.DataFrame) -> pd.DataFrame:
    """Roof-unit columns (an extra grouping; per-BAG values stay primary)."""
    m = m.merge(u, on="pand_id", how="left")
    m["unit_id"] = m.unit_id.fillna(m.pand_id)
    m["unit_n_pand"] = m.groupby("unit_id").pand_id.transform("size").astype("int32")
    g = m.groupby("unit_id")
    m["unit_pv_area_m2"] = g.pv_area_m2.transform("sum")
    m["unit_pv_area_phys_m2"] = g.pv_area_phys_m2.transform("sum")
    m["unit_pv"] = g.pv.transform("any")
    return m
