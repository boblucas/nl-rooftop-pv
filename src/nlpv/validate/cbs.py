"""Municipality-level check of detected rooftop PV against CBS 85005NED installed capacity.

CBS rooftop kWp = small installations (<= 15 kWp, A050176) + large installations on roofs (A050179).
CBS suppresses the roof/field split for many municipalities: when only the field part is given,
large-on-roof = large - field; municipalities where neither is published are dropped. The national
total comes from the NL01 row. A good area estimator gives a stable kWp/m² across municipalities.
Inputs (`nlpv download cbs`): <cbs_dir>/data.json (OData TypedDataSet rows) and
<cbs_dir>/municipalities.json (generalised municipal boundaries, RD New).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SMALL, LARGE, LARGE_FIELD, LARGE_ROOF, DWELLINGS = "A050176", "A050177", "A050178", "A050179", "E007037"


def cbs_rooftop(cbs_dir, period="2025JJ00") -> pd.DataFrame:
    d = pd.DataFrame(json.load(open(Path(cbs_dir) / "data.json")))
    d = d[d.Perioden == period].copy()
    d["sector"] = d.SectorEnVermogensklasse.str.strip()
    d["RegioS"] = d.RegioS.str.strip()
    p = d.pivot_table(index="RegioS", columns="sector", values="OpgesteldVermogenVanZonnepanelen_2", aggfunc="first")
    large_roof = p[LARGE_ROOF].fillna(p[LARGE] - p[LARGE_FIELD])
    out = pd.DataFrame(index=p.index)
    out["kwp_roof"] = p[SMALL] + large_roof
    out["kwp_small"] = p[SMALL]
    out["kwp_large_roof"] = large_roof
    out["kwp_dwellings"] = p[DWELLINGS]
    return out


def check(national, cbs_dir, period="2025JJ00", area_col="pv_area_m2") -> pd.DataFrame:
    import geopandas as gpd
    from scipy.stats import pearsonr, spearmanr
    n = pd.read_parquet(national, columns=["x", "y", "pv", area_col])
    n = n[n.pv.astype(bool)]
    g = gpd.read_file(Path(cbs_dir) / "municipalities.json")[["statcode", "statnaam", "geometry"]]
    pts = gpd.GeoDataFrame(n, geometry=gpd.points_from_xy(n.x, n.y), crs=28992)
    j = gpd.sjoin(pts, g.set_crs(28992, allow_override=True), predicate="within", how="left")
    a = j.groupby("statcode").agg(area=(area_col, "sum"), n_pv=("pv", "size"))
    cb = cbs_rooftop(cbs_dir, period)
    nl = cb.loc["NL01", "kwp_roof"]
    cb = cb[cb.index.str.startswith("GM")]
    m = a.join(cb, how="inner").join(g.set_index("statcode").statnaam)
    print(f"NL: {area_col} {a.area.sum() / 1e6:.1f} M, CBS rooftop (NL01, {period}) {nl / 1e6:.2f} GWp -> {nl / a.area.sum():.4f} kWp per unit")
    print(f"municipalities with roof split {int(m.kwp_roof.notna().sum())}/{len(m)}  unassigned pand {int(j.statcode.isna().sum())}")
    m = m[m.kwp_roof > 0]
    r = m.kwp_roof / m.area
    print(f"per-municipality ratio: median {r.median():.4f}  IQR {r.quantile(.25):.4f}-{r.quantile(.75):.4f}  sd(log) {np.log(r).std():.3f}")
    print(f"Pearson log-log {pearsonr(np.log(m.area), np.log(m.kwp_roof))[0]:.3f}  Spearman {spearmanr(m.area, m.kwp_roof)[0]:.3f}")
    fit = np.linalg.lstsq(np.c_[m.kwp_small, m.kwp_large_roof], m.area, rcond=None)[0]
    print(f"area ≈ {fit[0]:.2f} per kWp (small) + {fit[1]:.2f} per kWp (large roof)")
    m["ratio"] = r
    print(m.sort_values("ratio")[["statnaam", "area", "kwp_roof", "ratio"]].round(4).iloc[list(range(5)) + list(range(-5, 0))].to_string())
    return m
