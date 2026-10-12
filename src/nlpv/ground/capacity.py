"""Sites and installed capacity (kWp) of the ground installations.

Sites: the national pass cuts installations at 1 km tile borders; pieces in different tiles whose outlines
come within 3 m (the grouping distance) are one site. `site_id`, `site_area_m2`, `site_n_tiles`.

Capacity: kWp = projected PV area x one national factor, calibrated like the rooftop factor: CBS 85005NED
"large installations on field" (A050178, end of the year before the flight) / the projected area of all
sites >= FIELD_SITE_M2. The masks follow the panel rows (gaps between rows are not PV), so the factor is per
m2 of module footprint seen from above. 2026: 6.22 GWp / 40.94 km2 = 0.152 kWp/m2 (east-west parks
~0.14, south-facing ~0.17 by module density and tilt). Checks (docs/DATASET_CARD.md):
- per municipality (104 with a published field value): log-log Pearson 0.92, Spearman 0.85, ratio IQR
  0.126-0.192 kWp/m2;
- history: the 2026 factor on the field area detected in the spring flights 2021-2025 gives 2.22 / 3.24 /
  4.01 / 5.14 / 5.71 GWp against the CBS field capacity at the end of the year before, 2.10 / 3.00 / 3.93 /
  4.93 / 5.83 GWp (all within 8 %);
- threshold: sites >= 100 m2 in the denominator give 0.141, >= 1 ha 0.182 (the 100-1,000 m2 class is
  partly field systems > 15 kWp, partly sheds, carports and false detections).
The same factor is applied to every installation; small ones (< 100 m2) are mostly not field systems (CBS
counts installations <= 15 kWp without a roof/field split) and often false detections (DATASET_CARD.md).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FIELD = "A050178"          # CBS 85005NED: large installations (> 15 kWp) on field
FIELD_SITE_M2 = 1000.0
JOIN_M = 1.5               # half the 3 m grouping distance
EDGE_M = 1.6


def merge_sites(d: pd.DataFrame) -> pd.DataFrame:
    """Adds site_id, site_area_m2, site_n_tiles: pieces of one installation across tile borders joined."""
    import shapely
    geo = shapely.from_wkt(d.polygon.values)
    b = shapely.bounds(geo)
    xy = d.tile.str.split("_", expand=True).astype(int).to_numpy()
    near = ((b[:, 0] - xy[:, 0] < EDGE_M) | (xy[:, 0] + 1000 - b[:, 2] < EDGE_M) |
            (b[:, 1] - xy[:, 1] < EDGE_M) | (xy[:, 1] + 1000 - b[:, 3] < EDGE_M))
    idx = np.nonzero(near)[0]
    buf = shapely.buffer(geo[idx], JOIN_M)
    tree = shapely.STRtree(buf)
    qa, qb = tree.query(buf, predicate="intersects")
    parent = np.arange(len(d))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    tiles = d.tile.to_numpy()
    for a, c in zip(idx[qa], idx[qb]):
        if a < c and tiles[a] != tiles[c]:
            ra, rc = find(a), find(c)
            if ra != rc:
                parent[max(ra, rc)] = min(ra, rc)
    root = np.array([find(i) for i in range(len(d))])
    out = d.copy()
    # stable id: tile_inst of the site's largest piece
    big = out.assign(root=root).sort_values("area_m2", ascending=False).drop_duplicates("root").set_index("root")
    out["site_id"] = pd.Series(root).map(big.tile + "_" + big.inst.astype(str)).to_numpy()
    out["site_area_m2"] = out.groupby("site_id").area_m2.transform("sum").round(2)
    out["site_n_tiles"] = out.groupby("site_id").tile.transform("nunique").astype(int)
    return out


def cbs_field_kwp(cbs_dir, period, region="NL01"):
    d = pd.DataFrame(json.load(open(Path(cbs_dir) / "data.json")))
    d = d[(d.Perioden == period) & (d.SectorEnVermogensklasse.str.strip() == FIELD)]
    d = d.assign(RegioS=d.RegioS.str.strip()).set_index("RegioS").OpgesteldVermogenVanZonnepanelen_2
    return float(d[region]) if region else d.dropna().astype(float)


def municipal_check(d, cbs_dir, period, factor):
    """Detected field kWp vs CBS per municipality (only those where CBS publishes the field value)."""
    import geopandas as gpd
    from scipy.stats import pearsonr, spearmanr
    s = d[d.site_area_m2 >= FIELD_SITE_M2]
    s = s.assign(wx=s.x * s.area_m2, wy=s.y * s.area_m2).groupby("site_id").agg(area=("area_m2", "sum"), wx=("wx", "sum"), wy=("wy", "sum"))
    m = gpd.read_file(Path(cbs_dir) / "municipalities.json").to_crs(28992)[["statcode", "statnaam", "geometry"]]
    pts = gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s.wx / s.area, s.wy / s.area), crs=28992)
    a = gpd.sjoin(pts, m, predicate="within", how="left").groupby("statcode").area.sum()
    c = cbs_field_kwp(cbs_dir, period, region=None)
    c = c[c.index.str.startswith("GM") & (c > 0)]
    a = a.reindex(c.index).fillna(0)
    ok = a > 0
    r = c[ok] / a[ok]
    res = dict(n_municipalities=int(len(c)), pearson_loglog=float(pearsonr(np.log(a[ok]), np.log(c[ok]))[0]),
               spearman=float(spearmanr(a, c)[0]), ratio_median=float(r.median()), ratio_q25=float(r.quantile(.25)),
               ratio_q75=float(r.quantile(.75)), detected_gwp=float(a.sum() * factor / 1e6), cbs_gwp=float(c.sum() / 1e6))
    print(f"municipalities with a published field value: {res['n_municipalities']} | log-log Pearson {res['pearson_loglog']:.3f} "
          f"Spearman {res['spearman']:.3f} | kWp/m2 median {res['ratio_median']:.3f} IQR {res['ratio_q25']:.3f}-{res['ratio_q75']:.3f}")
    return res


def history_check(d, history, factor, cbs_dir, national_year):
    """The factor on the field area present in each earlier flight vs CBS at the end of the year before."""
    h = pd.read_parquet(history)
    ys = sorted(int(c[1:]) for c in h.columns if c.startswith("p") and c[1:].isdigit())
    m = d[d.site_area_m2 >= FIELD_SITE_M2].merge(h[["tile", "inst"] + [f"p{y}" for y in ys]], on=["tile", "inst"], how="left")
    rows = []
    for y in ys + [national_year]:
        a = m.area_m2.sum() if y == national_year else float((m.area_m2 * (m[f"p{y}"] == 1)).sum())
        try:
            cbs = cbs_field_kwp(cbs_dir, f"{y - 1}JJ00") / 1e6
        except KeyError:
            cbs = float("nan")
        rows.append(dict(flight=y, field_area_km2=round(a / 1e6, 2), est_gwp=round(a * factor / 1e6, 2), cbs_gwp_end_prev_year=round(cbs, 2)))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    return t


def run(installations, out, cbs_dir, period, history=None, national_year=None):
    """installations: the collected ground table -> out: + site_id, site_area_m2, site_n_tiles, kwp; and
    <out stem>_capacity.json with the factor and the checks."""
    d = merge_sites(pd.read_parquet(installations))
    field_area = float(d.loc[d.site_area_m2 >= FIELD_SITE_M2, "area_m2"].sum())
    target = cbs_field_kwp(cbs_dir, period)
    factor = target / field_area
    d["kwp"] = (d.area_m2 * factor).round(2)
    print(f"sites {d.site_id.nunique():,} ({int((d.site_n_tiles > 1).groupby(d.site_id).first().sum()):,} across tile borders); "
          f"field sites >= {FIELD_SITE_M2:.0f} m2: {field_area / 1e6:.2f} km2; CBS {FIELD} {period}: {target / 1e6:.2f} GWp "
          f"-> {factor:.4f} kWp/m2; all ground installations {d.kwp.sum() / 1e6:.2f} GWp", flush=True)
    meta = dict(kwp_per_m2_projected=factor, cbs_field_kwp=target, cbs_period=period, cbs_sector=FIELD,
                field_site_m2=FIELD_SITE_M2, field_area_m2=field_area, kwp_total=float(d.kwp.sum()),
                kwp_field_sites=float(d.kwp[d.site_area_m2 >= FIELD_SITE_M2].sum()),
                municipal_check=municipal_check(d, cbs_dir, period, factor))
    if history is not None and Path(history).exists():
        meta["history_check"] = history_check(d, history, factor, cbs_dir, national_year).to_dict("records")
    d.to_parquet(out, index=False)
    json.dump(meta, open(Path(out).with_name(Path(out).stem + "_capacity.json"), "w"), indent=1)
    return d, meta
