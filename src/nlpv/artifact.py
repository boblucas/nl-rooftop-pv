"""Final national rooftop-PV artifact: per-BAG PV facets with orientation, kWp, yield and peak.

Inputs
- merged national product (national_merge_area): presence, owned PV area, roof units;
- facets (orientation/facets.py): each building's owned PV split by 3DBAG roof plane;
- flat-roof arrays (orientation/flat.py): mount type / facing / tilt from AHN.

Facet orientation
- pitched planes (slope >= 10 deg): panels flush on the plane: azimuth = b3_azimut (downslope
  facing, clockwise from north), tilt = b3_hellingshoek (capped 60), mount 'flush';
- flat planes: the building's flat PV area is split over its AHN arrays (by array area). Resolved
  arrays keep mount/facing/tilt (east_west = two facets, half area each); unresolved / absent /
  missing arrays take, in order: the largest resolved sibling array of the same building, else rows
  parallel to the footprint (minimum rotated rectangle) with an area-dependent east-west share
  (pilot: <=50 m2 15%, 50-300 m2 35%, 300-1000 m2 54%, >1000 m2 78%) split as two weighted facet
  groups; tilt priors 11 deg (east-west) / 14 deg (single-facing);
- buildings with PV but no facet information: one facet with orientation 'unknown' (yield = the
  area-weighted national mean of known facets).
Panel area = projected area / cos(tilt). kWp = panel area x one national factor calibrated to the
CBS 85005NED rooftop capacity (NL01, end of the configured CBS period). Yield and p99 output per kWp
from yield_table.py (PVGIS TMY).

Outputs (in --out): facets.parquet, buildings.parquet, units.parquet, metadata.json.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .validate.cbs import cbs_rooftop
from .yield_table import YieldTable

FLAT_DEG = 10.0
TILT_EW, TILT_SINGLE = 11.0, 14.0
EW_SHARE = [(50, 0.15), (300, 0.35), (1000, 0.54), (np.inf, 0.78)]


def ew_share(area):
    for lim, s in EW_SHARE:
        if area <= lim:
            return s
    return EW_SHARE[-1][1]


def _concat(pattern, cols=None):
    parts = []
    for f in glob.glob(pattern):
        try:
            d = pd.read_parquet(f, columns=cols)
        except Exception:
            try:
                d = pd.read_parquet(f)
                d = d[[c for c in (cols or d.columns) if c in d.columns]]
            except Exception:
                continue
        if len(d):
            parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def footprint_axes(pids, bag_pand_parquet):
    """Long-axis azimuth (deg, 0..180) of each footprint's minimum rotated rectangle."""
    import pyarrow.dataset as ds
    import shapely
    ids = sorted(set(pids) | {p.lstrip("0") for p in pids})  # BAG ids may lack zero padding
    t = ds.dataset(bag_pand_parquet).to_table(columns=["pand_id", "geometry_wkb"], filter=ds.field("pand_id").isin(ids)).to_pandas()
    t["pand_id"] = t.pand_id.str.zfill(16)
    g = shapely.from_wkb(t.geometry_wkb.values)
    rect = shapely.minimum_rotated_rectangle(g)
    out = {}
    for pid, r in zip(t.pand_id, rect):
        c = np.asarray(r.exterior.coords)[:3]
        e1, e2 = c[1] - c[0], c[2] - c[1]
        e = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
        out[pid] = float(np.degrees(np.arctan2(e[0], e[1])) % 180)  # azimuth of the long edge
    return out


def _normals(axis):
    return [(axis + 90) % 360, (axis + 270) % 360, axis % 360, (axis + 180) % 360]


def _closest(angles, target):
    return min(angles, key=lambda a: abs((a - target + 180) % 360 - 180))


def flat_facets(b_flat, arrays, axes):
    """b_flat: DataFrame pand_id, flat_area (projected m2). arrays: flat_orientation rows. -> facet rows."""
    rows = []
    arrays = arrays[arrays.pand_id.isin(b_flat.pand_id)]
    by = {p: g for p, g in arrays.groupby("pand_id")}
    for r in b_flat.itertuples():
        g = by.get(r.pand_id)
        tot = float(g.area_m2.sum()) if g is not None and len(g) else 0.0
        res = g[g.mount_type.isin(["east_west", "single_facing"]) & g.facing_az.notna()] if g is not None else None
        sib = res.sort_values("area_m2").iloc[-1] if res is not None and len(res) else None
        items = list(g.itertuples()) if g is not None and len(g) and tot > 0 else [None]
        for a in items:
            w = (a.area_m2 / tot) if a is not None else 1.0
            area = r.flat_area * w
            src = "flat_ahn"
            if a is not None and a.mount_type in ("east_west", "single_facing") and not pd.isna(a.facing_az):
                mt, fa, fa2, ti, conf = a.mount_type, a.facing_az, getattr(a, "facing_az2", np.nan), a.tilt_deg, a.confidence
            elif sib is not None:
                src, mt, fa, fa2, ti, conf = "flat_sibling", sib.mount_type, sib.facing_az, getattr(sib, "facing_az2", np.nan), sib.tilt_deg, 0.5 * sib.confidence
            else:
                src = "flat_prior"
                axis = axes.get(r.pand_id, 90.0)
                arr_area = a.area_m2 if a is not None else r.flat_area
                s = ew_share(arr_area)
                n = _normals(axis)
                fs = _closest(n, 180.0)
                few = _closest(n, 90.0)
                rows.append(dict(pand_id=r.pand_id, source=src, mount="rack_single", azimuth_deg=fs, tilt_deg=TILT_SINGLE,
                                 area_proj_m2=area * (1 - s), confidence=0.0))
                for f in (few, (few + 180) % 360):
                    rows.append(dict(pand_id=r.pand_id, source=src, mount="rack_ew", azimuth_deg=f, tilt_deg=TILT_EW,
                                     area_proj_m2=area * s / 2, confidence=0.0))
                continue
            ti = ti if not pd.isna(ti) else (TILT_EW if mt == "east_west" else TILT_SINGLE)
            if mt == "east_west":
                f2 = fa2 if not pd.isna(fa2) else (fa + 180) % 360
                for f in (fa, f2):
                    rows.append(dict(pand_id=r.pand_id, source=src, mount="rack_ew", azimuth_deg=f, tilt_deg=ti,
                                     area_proj_m2=area / 2, confidence=conf))
            else:
                rows.append(dict(pand_id=r.pand_id, source=src, mount="rack_single", azimuth_deg=fa, tilt_deg=ti,
                                 area_proj_m2=area, confidence=conf))
    return pd.DataFrame(rows)


def build(national, facets_dir, flat_dir, out, bag_pand_parquet, cbs_dir, cbs_period, yield_table):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    nat = pd.read_parquet(national)
    pv = nat[nat.pv.astype(bool) & (nat.pv_area_m2 > 0)].copy()
    fac = _concat(f"{facets_dir}/*_facets.parquet", ["pand_id", "plane", "slope_deg", "azimuth_deg", "share", "flat"])
    fac = fac[fac.pand_id.isin(pv.pand_id)].drop_duplicates(["pand_id", "plane"])
    fac["share"] = fac.share / fac.groupby("pand_id").share.transform("sum")
    fac = fac.merge(pv[["pand_id", "pv_area_m2"]], on="pand_id")
    fac["area_proj_m2"] = fac.share * fac.pv_area_m2
    pitched = fac[~fac.flat.astype(bool)]
    f_p = pd.DataFrame(dict(pand_id=pitched.pand_id, source="roof_plane", mount="flush", azimuth_deg=pitched.azimuth_deg.astype(float),
                            tilt_deg=pitched.slope_deg.astype(float).clip(upper=60), area_proj_m2=pitched.area_proj_m2, confidence=1.0))
    b_flat = fac[fac.flat.astype(bool)].groupby("pand_id").area_proj_m2.sum().rename("flat_area").reset_index()
    arrays = _concat(f"{flat_dir}/*.parquet", ["pand_id", "array", "area_m2", "mount_type", "facing_az", "facing_az2", "tilt_deg", "confidence"])
    arrays = arrays[arrays.area_m2.notna() & arrays.mount_type.notna()] if len(arrays) else arrays
    need_axis = set(b_flat.pand_id) - set(arrays[arrays.mount_type.isin(["east_west", "single_facing"])].pand_id if len(arrays) else [])
    axes = footprint_axes(sorted(need_axis), bag_pand_parquet) if need_axis else {}
    f_f = flat_facets(b_flat, arrays, axes)
    facets = pd.concat([f_p, f_f], ignore_index=True)
    known = set(facets.pand_id)
    unk = pv[~pv.pand_id.isin(known)]
    facets = pd.concat([facets, pd.DataFrame(dict(pand_id=unk.pand_id, source="unknown", mount="unknown", azimuth_deg=np.nan,
                                                  tilt_deg=np.nan, area_proj_m2=unk.pv_area_m2, confidence=0.0))], ignore_index=True)
    facets = facets.merge(pv[["pand_id", "x", "y"]], on="pand_id")
    t = facets.tilt_deg.fillna(0).clip(0, 60)
    facets["area_panel_m2"] = facets.area_proj_m2 / np.cos(np.deg2rad(t))
    cb = cbs_rooftop(cbs_dir, cbs_period)
    nl_kwp = float(cb.loc["NL01", "kwp_roof"])
    k = nl_kwp / facets.area_panel_m2.sum()
    facets["kwp"] = facets.area_panel_m2 * k
    yt = YieldTable(yield_table)
    ok = facets.mount != "unknown"
    f = yt.factors(facets.x[ok].values, facets.y[ok].values, facets.azimuth_deg[ok].values, facets.tilt_deg[ok].values,
                   np.where(facets.mount[ok] == "flush", "flush", "rack"))
    for c in ("yield_kwh_kwp", "p99_kw_kwp"):
        facets.loc[ok, c] = f[c].values
        facets.loc[~ok, c] = np.average(f[c].values, weights=facets.kwp[ok].values)
    facets["kwh_yr"] = facets.kwp * facets.yield_kwh_kwp
    facets["p99_kw"] = facets.kwp * facets.p99_kw_kwp
    facets = facets.drop(columns=["x", "y"])
    facets["facet"] = facets.groupby("pand_id").cumcount()
    facets.to_parquet(out / "facets.parquet", index=False)
    g = facets.groupby("pand_id")
    agg = g.agg(n_facets=("facet", "size"), pv_panel_area_m2=("area_panel_m2", "sum"), kwp=("kwp", "sum"),
                kwh_yr=("kwh_yr", "sum"), p99_kw_noncoincident=("p99_kw", "sum"))
    main = facets.sort_values("kwp").groupby("pand_id").tail(1).set_index("pand_id")
    agg["main_azimuth_deg"] = main.azimuth_deg
    agg["main_tilt_deg"] = main.tilt_deg
    agg["main_mount"] = main.mount
    agg["orientation_source"] = g.source.agg(lambda s: s.mode().iat[0])
    agg["yield_kwh_kwp"] = agg.kwh_yr / agg.kwp
    keep = [c for c in ("pand_id", "x", "y", "pv", "p_pv", "presence_source", "pv_area_m2", "area_source", "footprint_m2",
                        "build_year", "unit_id", "unit_n_pand") if c in nat.columns]
    b = nat[keep].merge(agg.reset_index(), on="pand_id", how="left")
    for c in ("kwp", "kwh_yr", "p99_kw_noncoincident", "pv_panel_area_m2"):
        b[c] = b[c].fillna(0.0)
    b.to_parquet(out / "buildings.parquet", index=False)
    if "unit_id" in b:
        u = b.groupby("unit_id").agg(n_pand=("pand_id", "size"), pv_pand=("pv", "sum"), pv_area_m2=("pv_area_m2", "sum"),
                                     kwp=("kwp", "sum"), kwh_yr=("kwh_yr", "sum"), x=("x", "mean"), y=("y", "mean"))
        u.reset_index().to_parquet(out / "units.parquet", index=False)
    src = facets.groupby("source").kwp.sum() / facets.kwp.sum()
    meta = dict(national=str(national), facets_dir=str(facets_dir), flat_dir=str(flat_dir), kwp_per_m2_panel=k,
                cbs_period=cbs_period, cbs_nl_rooftop_kwp=nl_kwp, pv_buildings=int(len(pv)), n_facets=int(len(facets)),
                kwp_total=float(facets.kwp.sum()), kwh_total=float(facets.kwh_yr.sum()),
                mean_yield_kwh_kwp=float(facets.kwh_yr.sum() / facets.kwp.sum()),
                kwp_share_by_source={k_: round(float(v), 4) for k_, v in src.items()},
                kwp_share_by_mount={k_: round(float(v), 4) for k_, v in (facets.groupby("mount").kwp.sum() / facets.kwp.sum()).items()})
    json.dump(meta, open(out / "metadata.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))
