"""LV BAG national extract (Kadaster via PDOK): Pand (buildings), Verblijfsobject + Nummeraanduiding.

The extract `lvbag-extract-nl.zip` holds one zip per object type (9999PND<date>.zip, 9999VBO..., 9999NUM...),
each with ~2,000 XML parts containing every historical occurrence. Parts are parsed in parallel
into per-part Parquet shards (resumable), then DuckDB keeps the current occurrence per object
(no end of validity, latest begin of validity) and drops non-realised / demolished objects.

Outputs
  pand : pand_id, build_year, status, begin_geldigheid, geometry_wkb (RD), footprint_m2, bounds, centroid
  vbo  : vbo_id, pand_id, pc6, gebruiksdoelen, is_residential, status, x, y   (one row per VBO x pand)
  bag_only : pand absent from 3DBAG (footprint-only buildings for the national pass), with tile_x/tile_y
"""
from __future__ import annotations

import json
import os
import zipfile
from multiprocessing import get_context
from pathlib import Path

import duckdb
import pandas as pd
from lxml import etree as ET
from shapely import make_valid
from shapely.geometry import Polygon

PAND_DROP = ("niet gerealiseerd", "ten onrechte", "gesloopt", "bouwvergunning verleend", "bouw gestart")
VBO_DROP = ("ingetrokken", "niet gerealiseerd", "ten onrechte", "gevormd")


def _local(el) -> str:
    return ET.QName(el).localname


def _first_text(el, name: str) -> str:
    for c in el.iter():
        if _local(c) == name and c.text:
            return c.text.strip()
    return ""


def _all_text(el, name: str) -> list[str]:
    return [c.text.strip() for c in el.iter() if _local(c) == name and c.text]


def _ring(container, dim: int):
    pl = next((n for n in container.iter() if _local(n) == "posList"), None)
    if pl is None or not pl.text:
        return []
    v = [float(x) for x in pl.text.split()]
    count = int(pl.get("count", 0))
    if count and len(v) % count == 0:
        dim = len(v) // count
    return [(v[i], v[i + 1]) for i in range(0, len(v), dim)]


def pand_record(el) -> dict | None:
    poly = next((n for n in el.iter() if _local(n) == "Polygon"), None)
    if poly is None:
        return None
    dim = int(poly.get("srsDimension", 2))
    ext = next((n for n in poly.iter() if _local(n) == "exterior"), None)
    if ext is None:
        return None
    shell = _ring(ext, dim)
    holes = [h for h in (_ring(n, dim) for n in poly.iter() if _local(n) == "interior") if len(h) >= 4]
    if len(shell) < 4:
        return None
    g = make_valid(Polygon(shell, holes))
    if g.is_empty:
        return None
    minx, miny, maxx, maxy = g.bounds
    c = g.centroid
    year = _first_text(el, "oorspronkelijkBouwjaar")
    return dict(pand_id=_first_text(el, "identificatie").zfill(16), build_year=int(year) if year else None,
                status=_first_text(el, "status"), begin_geldigheid=_first_text(el, "beginGeldigheid"),
                eind_geldigheid=_first_text(el, "eindGeldigheid"), geometry_wkb=g.wkb, footprint_m2=float(g.area),
                minx=minx, miny=miny, maxx=maxx, maxy=maxy, centroid_x=c.x, centroid_y=c.y)


def vbo_record(el) -> dict | None:
    pos = _first_text(el, "pos").split()
    return dict(vbo_id=_first_text(el, "identificatie").zfill(16),
                num_id=_first_text(el, "NummeraanduidingRef").zfill(16),
                pand_ids=",".join(p.zfill(16) for p in _all_text(el, "PandRef")),
                gebruiksdoelen=",".join(_all_text(el, "gebruiksdoel")), status=_first_text(el, "status"),
                begin_geldigheid=_first_text(el, "beginGeldigheid"), eind_geldigheid=_first_text(el, "eindGeldigheid"),
                x=float(pos[0]) if len(pos) >= 2 else None, y=float(pos[1]) if len(pos) >= 2 else None)


def num_record(el) -> dict | None:
    return dict(num_id=_first_text(el, "identificatie").zfill(16), postcode=_first_text(el, "postcode"),
                status=_first_text(el, "status"), begin_geldigheid=_first_text(el, "beginGeldigheid"),
                eind_geldigheid=_first_text(el, "eindGeldigheid"))


KINDS = {"PND": ("Pand", pand_record), "VBO": ("Verblijfsobject", vbo_record), "NUM": ("Nummeraanduiding", num_record)}


def parse_stream(fh, kind: str) -> list[dict]:
    tag, rec = KINDS[kind]
    rows = []
    for _, el in ET.iterparse(fh, events=("end",)):
        if _local(el) != tag:
            continue
        r = rec(el)
        if r is not None:
            rows.append(r)
        el.clear()
        parent = el.getparent()
        while parent is not None and el.getprevious() is not None:
            del parent[0]
    return rows


def _parse_member(args):
    src, member, kind, shard_dir = args
    out = Path(shard_dir) / f"{Path(member).stem}.parquet"
    if out.exists():
        return member, -1
    if src.endswith(".zip"):
        with zipfile.ZipFile(src) as z, z.open(member) as fh:
            rows = parse_stream(fh, kind)
    else:
        with open(Path(src) / member, "rb") as fh:
            rows = parse_stream(fh, kind)
    tmp = out.with_suffix(".tmp.parquet")
    pd.DataFrame(rows).to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(out)
    return member, len(rows)


def members(src: str) -> list[str]:
    if src.endswith(".zip"):
        with zipfile.ZipFile(src) as z:
            return sorted(n for n in z.namelist() if n.lower().endswith(".xml"))
    return sorted(p.name for p in Path(src).glob("*.xml"))


def parse(src, kind: str, shard_dir, workers=4):
    """Parse every XML part of one object type (src: the inner 9999<KIND>*.zip or an unzipped directory)."""
    Path(shard_dir).mkdir(parents=True, exist_ok=True)
    jobs = [(str(src), m, kind, str(shard_dir)) for m in members(str(src))]
    n = 0
    with get_context("forkserver").Pool(min(workers, os.cpu_count() or workers), maxtasksperchild=50) as pool:
        for i, (m, cnt) in enumerate(pool.imap_unordered(_parse_member, jobs, chunksize=1), 1):
            n += max(cnt, 0)
            if i % 50 == 0 or i == len(jobs):
                print(f"{kind}: {i}/{len(jobs)} parts, {n:,} new records", flush=True)


def _current_sql(shards: str, drop: tuple[str, ...]) -> str:
    cond = " ".join(f"AND lower(status) NOT LIKE '%{d}%'" for d in drop)
    return f"""
        WITH ranked AS (
            SELECT *, row_number() OVER (
                PARTITION BY {{key}}
                ORDER BY CASE WHEN coalesce(eind_geldigheid, '') = '' THEN 1 ELSE 0 END DESC, begin_geldigheid DESC
            ) AS occurrence_rank
            FROM read_parquet('{shards}')
        )
        SELECT * EXCLUDE (occurrence_rank, eind_geldigheid) FROM ranked WHERE occurrence_rank = 1 {cond}"""


def consolidate_pand(shard_dir, out):
    sql = _current_sql(str(Path(shard_dir) / "*.parquet"), PAND_DROP).replace("{key}", "pand_id")
    duckdb.connect().execute(f"COPY ({sql}) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)")
    return out


def consolidate_vbo(vbo_shards, num_shards, out):
    """Current VBOs joined to the postcode of their main address; one row per (VBO, pand)."""
    con = duckdb.connect()
    v = _current_sql(str(Path(vbo_shards) / "*.parquet"), VBO_DROP).replace("{key}", "vbo_id")
    n = _current_sql(str(Path(num_shards) / "*.parquet"), ("ingetrokken",)).replace("{key}", "num_id")
    con.execute(f"""COPY (
        WITH v AS ({v}), n AS ({n})
        SELECT v.vbo_id, unnest(string_split(v.pand_ids, ',')) AS pand_id, upper(replace(n.postcode, ' ', '')) AS pc6,
               v.gebruiksdoelen, v.gebruiksdoelen LIKE '%woonfunctie%' AS is_residential, v.status, v.x, v.y
        FROM v LEFT JOIN n ON v.num_id = n.num_id
    ) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    return out


def bag_only(pand_parquet, bag3d_gpkg, out):
    """BAG pand missing from 3DBAG: footprint-only buildings for the national pass."""
    import sqlite3
    c = sqlite3.connect(f"file:{bag3d_gpkg}?mode=ro", uri=True)
    ids = pd.DataFrame({"pand_id": [r[0].replace("NL.IMBAG.Pand.", "").zfill(16) for r in c.execute("select identificatie from pand")]})
    con = duckdb.connect()
    con.register("s3d", ids)
    df = con.execute(f"""select b.pand_id, b.build_year, b.status, b.geometry_wkb, b.footprint_m2, b.centroid_x, b.centroid_y
        from read_parquet('{pand_parquet}') b anti join s3d on b.pand_id = s3d.pand_id""").df()
    df["tile_x"] = (df.centroid_x // 1000 * 1000).astype(int)
    df["tile_y"] = (df.centroid_y // 1000 * 1000).astype(int)
    df.to_parquet(out, index=False)
    print(f"BAG pand absent from 3DBAG: {len(df):,} -> {out}", flush=True)
    return out


def summary(pand_parquet) -> dict:
    con = duckdb.connect()
    n = con.execute(f"select count(*) from read_parquet('{pand_parquet}')").fetchone()[0]
    st = dict(con.execute(f"select status, count(*) from read_parquet('{pand_parquet}') group by 1 order by 2 desc").fetchall())
    s = dict(current_realised_pand=n, statuses=st)
    print(json.dumps(s, indent=1))
    return s
