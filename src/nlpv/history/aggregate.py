"""National history of the 2026 installations, from the per-year shape matches.

Per installation (2026 reference PV, grouped by closing 3 m gaps, >= 1 m2): present in each year
(shape.present_shape) unless that year has no imagery at it (installation table white >= .5 -> unknown).
first_seen = the earliest year from which it is present in every later year with imagery, allowing one missing year
between present years (an older-year miss: shade, glare, blur; in the visual review real one-year gaps were ~1 %).
Writes <run>/history_<first>_<national year>.parquet and prints the tables.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .segment import run_dir
from .shape import present_shape


def _read(path, cols):
    try:
        return pd.read_parquet(path, columns=cols)
    except Exception:
        return None


def load_year(year):
    d = run_dir() / year
    shp = [e.path for e in os.scandir(d) if e.name.endswith("_shape.parquet")]
    with ThreadPoolExecutor(32) as ex:
        s = pd.concat([p for p in ex.map(lambda f: _read(f, None), shp) if p is not None and len(p)], ignore_index=True)
        mt = [e.path for e in os.scandir(d) if e.name.endswith("_inst.parquet")]
        m = pd.concat([p for p in ex.map(lambda f: _read(f, ["tile", "inst", "white", "x", "y"]), mt) if p is not None and len(p)],
                      ignore_index=True)
    s["p"] = present_shape(s).astype(float)
    s = s.merge(m, on=["tile", "inst"], how="left")
    s.loc[s.white.fillna(0) >= .5, "p"] = np.nan          # no imagery
    return s


def first_seen(row, years_hist, national_year):
    """Earliest year from which present in every later year with imagery (one gap allowed); the national
    year if none."""
    vals = [row[f"p{y}"] for y in years_hist] + [1.0]          # national year: present by definition
    years = [int(y) for y in years_hist] + [national_year]
    best = national_year
    for i in range(len(vals) - 1, -1, -1):
        if vals[i] != vals[i] or vals[i] == 1:            # nan (unknown) or present: extend
            if vals[i] == 1:
                best = years[i]
            continue
        # absent: allowed if the year before is present and this is a single gap
        if i > 0 and vals[i - 1] == 1 and (i + 1 >= len(vals) or vals[i + 1] == 1):
            continue
        break
    return best


def run(years, ground_installations=None):
    """years: the history years (any order). ground_installations: the collected ground pass table (kind roof /
    ground: an installation is 'ground' when >= half of its PV lies off the building union)."""
    from .. import config
    national_year = config.get().year
    YEARS = [str(y) for y in sorted(int(y) for y in years)]
    hist = None
    for y in YEARS:
        s = load_year(y)
        cols = s[["tile", "inst", "p"]].rename(columns={"p": f"p{y}"})
        if hist is None:
            hist = s[["tile", "inst", "x", "y", "m2_2026"]].merge(cols, on=["tile", "inst"])
        else:
            hist = hist.merge(cols, on=["tile", "inst"], how="outer")
        print(y, len(s), "installations", flush=True)
    if ground_installations is not None:
        g = pd.read_parquet(ground_installations, columns=["tile", "inst", "area_m2"]).rename(columns={"area_m2": "ground_area_m2"})
        hist = hist.merge(g, on=["tile", "inst"], how="left")
    else:
        hist["ground_area_m2"] = np.nan
    hist["kind"] = np.where(hist.ground_area_m2.fillna(0) >= 0.5 * hist.m2_2026, "ground", "roof")
    P = hist[[f"p{y}" for y in YEARS]].to_numpy(dtype=float)
    hist["first_seen"] = [first_seen(dict(zip([f"p{y}" for y in YEARS], r)), YEARS, national_year) for r in P]
    known = ~np.isnan(P)
    hist["flicker"] = [(lambda v: any(v[i] == 1 and v[i + 1] == 0 and 1 in v[i + 2:] for i in range(len(v) - 2)))
                       ([x for x in r if x == x]) for r in P]
    dst = run_dir() / f"history_{YEARS[0]}_{national_year}.parquet"
    hist.to_parquet(dst, index=False)

    n, a = len(hist), hist.m2_2026.sum()
    print(f"\n{national_year} installations: {n:,}, {a / 1e6:.1f} km2 (reference PV, roofs and ground) -> {dst}")
    print("\npresent in year (share of 2026 installations with imagery that year):")
    rows = []
    for y in YEARS:
        k = hist[f"p{y}"].notna()
        p = hist[f"p{y}"] == 1
        rows.append(dict(year=y, count=f"{p.sum() / k.sum():.1%}", area=f"{hist.m2_2026[p].sum() / hist.m2_2026[k].sum():.1%}",
                         no_imagery=f"{1 - k.mean():.1%}"))
    rows.append(dict(year=str(national_year), count="100%", area="100%", no_imagery="0%"))
    print(pd.DataFrame(rows).to_string(index=False))
    for kind in ("all", "roof", "ground"):
        h = hist if kind == "all" else hist[hist.kind == kind]
        t = h.groupby("first_seen").agg(n=("m2_2026", "size"), km2=("m2_2026", lambda v: v.sum() / 1e6))
        t["n %"] = (100 * t.n / t.n.sum()).round(1)
        t["area %"] = (100 * t.km2 / t.km2.sum()).round(1)
        t["km2"] = t.km2.round(2)
        t.index = [f"<={YEARS[0]}" if i == int(YEARS[0]) else str(i) for i in t.index]
        print(f"\nfirst seen ({kind}: {len(h):,} installations, {h.m2_2026.sum() / 1e6:.1f} km2):")
        print(t.to_string())
    print(f"\nflicker (present, absent, present again within {YEARS[0]}-{YEARS[-1]}): {hist.flicker.mean():.1%}")
    hist["size"] = pd.cut(hist.m2_2026, [1, 5, 10, 30, 100, 1000, 1e9], right=False,
                          labels=["1-5", "5-10", "10-30", "30-100", "100-1k", ">1k m2"])
    t = hist.groupby("size", observed=True).agg(n=("m2_2026", "size"), **{f"p{y}": (f"p{y}", "mean") for y in YEARS},
                                                new=("first_seen", lambda v: (v == national_year).mean()))
    print(f"\nby size (share present per year; new = first seen {national_year}):")
    print(t.round(3).to_string())
    return hist
