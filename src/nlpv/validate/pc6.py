"""Aggregate validation against Liander small-consumer PV feed-in per postcode (PC6).

Liander publishes yearly per postcode range (reference date 1 January): number of small connections
and total feed-in (TOT_E_INV, kWh/yr). Ranges are expanded to PC6 codes that occur in BAG and the
counts are split evenly. For every PC6 whose residential pand were all processed, detected PV
buildings / area / kWp / kWh on residential pand are compared with the feed-in (correlations and
the implied feed-in per detected m²). Liander covers roughly a third of the country.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
PAIRS = [a + b for a in LETTERS for b in LETTERS]
PIDX = {p: i for i, p in enumerate(PAIRS)}


def read_liander_file(path) -> pd.DataFrame:
    """TAB-delimited, every line wrapped in one pair of quotes (2025+ files)."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        txt = "".join(ln.rstrip("\r\n").strip('"') + "\n" for ln in fh)
    return pd.read_csv(io.StringIO(txt), sep="\t", dtype=str)


def norm_pc(s: pd.Series) -> pd.Series:
    s = s.fillna("").str.replace(" ", "", regex=False).str.strip().str.upper()
    ok = (s.str.len() == 6) & s.str[:4].str.isdigit() & s.str[4:].isin(PIDX)
    return s.where(ok)


def num(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    comma = s.str.contains(",", na=False)
    s = s.where(~comma, s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    return pd.to_numeric(s, errors="coerce")


def expand_range(van: str, tot) -> list[str]:
    """All lexicographic PC6 codes van..tot (guard: reversed, > 3 PC4 or > 400 codes -> [van])."""
    if not isinstance(tot, str) or tot == van:
        return [van]
    n1, l1 = int(van[:4]), PIDX[van[4:]]
    n2, l2 = int(tot[:4]), PIDX[tot[4:]]
    if (n2, l2) < (n1, l1) or n2 - n1 > 3:
        return [van]
    out, n, l = [], n1, l1
    while (n, l) <= (n2, l2):
        out.append(f"{n:04d}{PAIRS[l]}")
        if len(out) > 400:
            return [van]
        l += 1
        if l == 676:
            l, n = 0, n + 1
    return out


def expand(df: pd.DataFrame, valid: set[str], split_cols: list[str]) -> pd.DataFrame:
    df = df[df.van.notna()].reset_index(drop=True)
    spans = [expand_range(v, t) for v, t in zip(df.van, df.tot)]
    spans = [[c for c in sp if c in valid] or sp for sp in spans]   # BAG filter, raw fallback
    k = np.array([len(sp) for sp in spans])
    rep = df.loc[np.repeat(df.index, k)].reset_index(drop=True)
    rep["postcode6"] = np.concatenate(spans) if len(spans) else []
    kk = np.repeat(k, k).astype(float)
    for c in split_cols:
        rep[c] = rep[c] / kk
    return rep


def liander_pc6(consumption_csv, feedin_csv, valid_pc6: set[str]) -> pd.DataFrame:
    d = read_liander_file(consumption_csv)
    d = d[d.PRODUCTSOORT.str.strip() == "ELK"]
    c = pd.DataFrame(dict(van=norm_pc(d.POSTCODE), tot=norm_pc(d.POSTCODE_EIND), n=num(d.AANSLUITINGEN_AANTAL)))
    f = read_liander_file(feedin_csv)
    f = f[f.PRODUCTSOORT.str.strip() == "ELK"]
    f = pd.DataFrame(dict(van=norm_pc(f.POSTCODE), tot=norm_pc(f.POSTCODE_EIND), feedin_kwh=num(f.TOT_E_INV)))
    cn = expand(c[c.n.notna()], valid_pc6, ["n"]).groupby("postcode6").n.sum(min_count=1).rename("n_connections")
    fi = expand(f[f.feedin_kwh.notna()], valid_pc6, ["feedin_kwh"]).groupby("postcode6").feedin_kwh.sum(min_count=1).rename("annual_kwh_feedin")
    return pd.concat([cn, fi], axis=1).reset_index().rename(columns={"index": "postcode6"})


def pand_pc6(vbo_parquet) -> pd.DataFrame:
    """pand -> majority PC6 of its current VBOs, residential if any VBO has a woonfunctie."""
    v = pd.read_parquet(vbo_parquet, columns=["pand_id", "pc6", "is_residential"])
    v = v[v.pc6.notna() & (v.pc6.str.len() == 6)]
    v["res"] = v.is_residential.astype(int)
    return v.groupby("pand_id").agg(pc6=("pc6", lambda s: s.mode().iat[0]), res=("res", "max"), n_vbo=("res", "size")).reset_index()


def check(national, vbo_parquet, consumption_csv, feedin_csv, min_connections=5) -> pd.DataFrame:
    import pyarrow.parquet as pq
    pp = pand_pc6(vbo_parquet)
    extra = [c for c in ("kwp", "kwh_yr") if c in pq.read_schema(national).names]
    nat = pd.read_parquet(national, columns=["pand_id", "pv", "pv_area_m2"] + extra)
    m = pp.merge(nat, on="pand_id", how="left")
    cov = m.groupby("pc6").agg(seen=("pv", lambda s: s.notna().mean()))
    full = cov[cov.seen >= 0.999].index
    r = m[m.pc6.isin(full) & (m.res == 1)]
    agg = r.groupby("pc6").agg(pand=("pand_id", "size"), pv_bags=("pv", "sum"), pv_area=("pv_area_m2", "sum"),
                               **{c: (c, "sum") for c in extra})
    kv = liander_pc6(consumption_csv, feedin_csv, set(pp.pc6)).set_index("postcode6")
    j = agg.join(kv, how="inner")
    j = j[(j.n_connections >= min_connections) & j.annual_kwh_feedin.notna()].astype(float)
    print("PC6 joined:", len(j), "| residential pand", int(j.pand.sum()), "| connections", int(j.n_connections.sum()))
    for a in ["pv_bags", "pv_area"] + extra:
        print(f"  pearson {a} vs feed-in: {np.corrcoef(j[a], j.annual_kwh_feedin)[0, 1]:.3f}  "
              f"spearman: {j[a].rank().corr(j.annual_kwh_feedin.rank()):.3f}")
    print(f"  feed-in per detected m2: {j.annual_kwh_feedin.sum() / j.pv_area.sum():.1f} kWh/yr; "
          f"per detected PV building: {j.annual_kwh_feedin.sum() / max(1, j.pv_bags.sum()):.0f} kWh/yr")
    z = j[(j.pv_bags == 0) & (j.annual_kwh_feedin > 5000)]
    print("  PC6 with > 5 MWh feed-in but no detected PV:", len(z), "of", len(j))
    out = Path(str(national).replace(".parquet", "_pc6.csv"))
    j.to_csv(out)
    return j
