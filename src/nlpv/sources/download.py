"""Downloads of all public inputs. Every function is resumable (complete files are skipped).

Sizes for 2026 (see docs/DATA.md): orthomosaic 1.98 TB (40,247 tiles), 3DBAG GeoPackage ~40 GB
unzipped, BAG extract 3.7 GB (zip), AHN5 DSM sheets ~150 GB + AHN6 tiles ~105 GB, cameras 40 MB,
CBS / Liander / municipalities < 50 MB, Utrecht dataset 0.6 GB, Emmen dataset 2.2 GB.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sqlite3
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .. import config

UA = {"User-Agent": "nlpv rooftop-PV pipeline"}
_tls = threading.local()


def _session():
    import requests
    s = getattr(_tls, "s", None)
    if s is None:
        s = _tls.s = requests.Session()
        s.headers.update(UA)
    return s


def fetch(url, dest, size=None, sha256=None, retries=5, chunk=1 << 20) -> str:
    """Download url to dest (atomic, resumable by size / checksum). Returns 'exists' | 'ok'."""
    dest = Path(dest)
    if dest.exists() and (size is None or dest.stat().st_size == size) and (sha256 is None or _sha256(dest) == sha256):
        return "exists"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    err = ""
    for attempt in range(retries):
        try:
            with _session().get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for blk in r.iter_content(chunk):
                        fh.write(blk)
            if size is not None and tmp.stat().st_size != size:
                raise OSError(f"size mismatch {tmp.stat().st_size} != {size}")
            if sha256 is not None and _sha256(tmp) != sha256:
                raise OSError("sha256 mismatch")
            os.replace(tmp, dest)
            return "ok"
        except Exception as exc:  # noqa: BLE001 - retried
            err = repr(exc)
            time.sleep(2 + 5 * attempt)
    raise RuntimeError(f"download failed {url}: {err}")


def _sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def portal_index(url, dest):
    """A Beeldmateriaal portal index (GeoJSON FeatureCollection with properties.file / size)."""
    fetch(url, dest)
    return json.load(open(dest))["features"]


# ----------------------------------------------------------------------------- imagery

def ortho_tiles(workers=6, limit=None, tiles=None):
    """Mirror the 8 cm RGB orthomosaic tiles listed in the imagery index (~110 MB/s with 6 threads)."""
    cfg = config.get()
    feats = portal_index(cfg["imagery.index_url"], cfg.path("imagery.index"))
    dest = cfg.path("imagery.dir")
    dest.mkdir(parents=True, exist_ok=True)
    items = []
    for f in feats:
        url = f["properties"]["file"]
        xs = [c[0] for c in f["geometry"]["coordinates"][0]]
        ys = [c[1] for c in f["geometry"]["coordinates"][0]]
        items.append(dict(url=url, size=int(f["properties"]["size"]), x=int(round(min(xs))), y=int(round(min(ys))),
                          name=url.rsplit("/", 1)[1]))
    if tiles is not None:
        want = {tuple(t) for t in tiles}
        items = [t for t in items if (t["x"], t["y"]) in want]
    random.Random(0).shuffle(items)
    if limit:
        items = items[:limit]
    log = open(dest / "download_log.jsonl", "a")
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch, t["url"], dest / t["name"], t["size"]): t for t in items}
        for k, fu in enumerate(as_completed(futs), 1):
            t = futs[fu]
            try:
                st = fu.result()
            except Exception as exc:  # noqa: BLE001
                st = "fail " + repr(exc)
            if st != "exists":
                log.write(json.dumps(dict(name=t["name"], status=st)) + "\n"); log.flush()
            if k % 500 == 0:
                print(f"ortho {k}/{len(items)}", flush=True)


# ----------------------------------------------------------------------------- cameras

def cameras():
    """Exposure centres ("beeldmiddenoverzicht", one GeoPackage per flight block) -> one Parquet."""
    cfg = config.get()
    d = cfg.path("cameras.dir")
    feats = portal_index(cfg["cameras.index_url"], d / "index.json")
    frames = []
    for f in feats:
        url = f["properties"]["file"]
        p = d / url.rsplit("/", 1)[1]
        fetch(url, p, size=f["properties"].get("size"))
        frames.append(read_bmo_gpkg(p))
    df = pd.concat(frames, ignore_index=True)
    out = cfg.path("cameras.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{len(df):,} exposures in {df.block.nunique()} blocks -> {out}", flush=True)
    return out


def read_bmo_gpkg(path) -> pd.DataFrame:
    """Attribute table of one beeldmiddenoverzicht GeoPackage (numeric columns stored as text)."""
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    table = c.execute("select table_name from gpkg_contents where data_type='features'").fetchone()[0]
    df = pd.read_sql(f'select * from "{table}"', c).drop(columns=["fid", "geom"], errors="ignore")
    for col in ("ROLL", "PITCH", "YAW", "X", "Y", "Z"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    stem = Path(path).stem  # 2026_beeldmiddenoverzicht_<a>_<b>_hrl
    parts = stem.split("_")
    df["block"] = f"{parts[-3]}_{parts[-2]}" if len(parts) >= 4 else stem
    return df


# ----------------------------------------------------------------------------- 3DBAG, BAG

def bag3d():
    cfg = config.get()
    gpkg = cfg.path("bag3d.gpkg")
    if gpkg.exists():
        return gpkg
    z = gpkg.with_suffix(".gpkg.zip")
    fetch(cfg["bag3d.url"], z)
    with zipfile.ZipFile(z) as zz:
        name = next(n for n in zz.namelist() if n.endswith(".gpkg"))
        with zz.open(name) as src, open(gpkg.with_suffix(".part"), "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 24)
    os.replace(gpkg.with_suffix(".part"), gpkg)
    return gpkg


def bag_extract():
    """National LV BAG extract; keeps the inner Pand / Verblijfsobject / Nummeraanduiding zips."""
    cfg = config.get()
    d = cfg.path("bag.dir")
    z = d / "lvbag-extract-nl.zip"
    fetch(cfg["bag.extract_url"], z)
    out = {}
    with zipfile.ZipFile(z) as zz:
        for kind in ("PND", "VBO", "NUM"):
            name = next(n for n in zz.namelist() if n.startswith(f"9999{kind}") and n.endswith(".zip"))
            p = d / name
            if not p.exists():
                with zz.open(name) as src, open(p.with_suffix(".part"), "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 24)
                os.replace(p.with_suffix(".part"), p)
            out[kind] = p
    return out


# ----------------------------------------------------------------------------- AHN

def ahn(tiles=None, workers=4):
    """AHN5 DSM sheets (from the AHN sheet index) and AHN6 DSM 1 km tiles covering `tiles` (default: all
    imagery tiles). AHN6 has partial national coverage; missing tiles are skipped (HTTP 403/404)."""
    from shapely import STRtree, box
    cfg = config.get()
    root = cfg.path("ahn.dir")
    tiles = tiles if tiles is not None else json.load(open(cfg.path("national.tiles")))
    idx_path = root / "bladwijzer.gpkg"
    fetch(cfg["ahn.sheet_index_url"], idx_path)
    c = sqlite3.connect(f"file:{idx_path}?mode=ro", uri=True)
    table = c.execute("select table_name from gpkg_contents").fetchone()[0]
    col = cfg["ahn.ahn5_dsm_column"]
    rows = c.execute(f'select geom, "{col}" from "{table}"').fetchall()
    from ..buildings import _gpkg_geom
    sheets = [(_gpkg_geom(g), url) for g, url in rows if url]
    tree = STRtree([s[0] for s in sheets])
    want = set()
    for x, y in tiles:
        for i in tree.query(box(x, y, x + 1000, y + 1000), predicate="intersects"):
            want.add(sheets[i][1])
    jobs = [(u, root / "ahn5_dsm" / u.rsplit("/", 1)[1]) for u in sorted(want)]
    jobs += [(cfg["ahn.ahn6_dsm_url"].format(x=x, y=y), root / "ahn6_dsm" / Path(cfg["ahn.ahn6_dsm_url"].format(x=x, y=y)).name)
             for x, y in tiles]

    def get(job):
        url, dest = job
        try:
            return fetch(url, dest, retries=2)
        except RuntimeError as exc:
            return "missing" if ("403" in str(exc) or "404" in str(exc)) else "fail " + str(exc)

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(get, jobs))
    print({k: res.count(k) for k in set(res)}, flush=True)
    from ..orientation.ahn import build_index
    build_index()


# ----------------------------------------------------------------------------- statistics, grid data

def cbs():
    """CBS 85005NED (all rows, paged OData) + municipal boundaries of the configured year."""
    cfg = config.get()
    d = cfg.path("cbs.dir")
    d.mkdir(parents=True, exist_ok=True)
    base = cfg["cbs.odata_url"].rstrip("/")
    if not (d / "data.json").exists():
        # the ODataApi endpoint caps responses at 10,000 rows without paging; ODataFeed pages via nextLink
        url = base.replace("/ODataApi/", "/ODataFeed/") + "/TypedDataSet?$format=json"
        rows = []
        while url:
            r = _session().get(url, timeout=120)
            r.raise_for_status()
            j = r.json()
            rows += j["value"]
            url = j.get("odata.nextLink")
        json.dump(rows, open(d / "data.json", "w"))
        for dim in ("Perioden", "RegioS", "SectorEnVermogensklasse"):
            r = _session().get(f"{base}/{dim}", params={"$format": "json"}, timeout=120)
            r.raise_for_status()
            json.dump(r.json()["value"], open(d / f"{dim}.json", "w"))
    fetch(cfg["cbs.municipalities_url"], d / "municipalities.json")
    return d


def liander():
    cfg = config.get()
    d = cfg.path("liander.dir")
    out = {}
    for key in ("consumption_url", "feedin_url"):
        url = cfg[f"liander.{key}"]
        out[key] = d / url.rsplit("/", 1)[1].split("?")[0]
        fetch(url, out[key])
    return out


# ----------------------------------------------------------------------------- third-party training data

UTRECHT_FILES = {  # file: (bytes, sha256) of the published version (DOI 10.24416/UU01-NRFYSC)
    "README.md": (3785, "70c8743bbcb8e1e7933981da4a24600369fc1bc04232fe112caa2362831c3c3d"),
    "training/tag_annotations.xml": (4807947, "942328d14ffd086ea15704cacd75398d2a8b219a3604609cac7c0d0718b0b67a"),
    "training/mask_annotations.xml": (4049560, "47678a2bd0033523cffdc9673c45132b69fe2da087230c1a40b657f30283ca15"),
    "training/rgb.zip": (312280204, "9e88d6552b96aa08dddf5e58f868d15e4127dacb47a8ef7967986e40dd3da632"),
    "testing/tag_annotations.xml": (531951, "5c0be93023f777796a97c7df0b8f3fd3850aae5cc42382d182768918934f3027"),
    "testing/mask_annotations.xml": (2789331, "6ac7bb2aa91b317d686114ea97d127b3981b25ec3a3aa12ff4bbde259261025f"),
    "testing/rgb.zip": (35199737, "6a37e3249170929609c1ad23a784f67d60d68787de109eb8f8446d00701791e1"),
}
EMMEN_ZIP = ("solar-dataset.zip", 2216688323, "fa7bb3c48a2dcd20999091142e122057")  # name, bytes, md5


def utrecht():
    cfg = config.get()
    d = cfg.path("external.utrecht_dir")
    base = cfg["external.utrecht_base_url"].rstrip("/")
    for f, (size, sha) in UTRECHT_FILES.items():
        fetch(f"{base}/{f.replace(' ', '%20')}", d / f, size=size, sha256=sha)
    for split in ("training", "testing"):
        dst = d / "extracted" / split
        if not (dst / "rgb").exists():
            with zipfile.ZipFile(d / split / "rgb.zip") as z:
                z.extractall(dst)
    return d


def emmen():
    cfg = config.get()
    d = cfg.path("external.emmen_dir")
    name, size, md5 = EMMEN_ZIP
    url = f"https://zenodo.org/api/records/{cfg['external.emmen_record']}/files/{name}/content"
    z = d / name
    fetch(url, z, size=size)
    h = hashlib.md5()
    with open(z, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    if h.hexdigest() != md5:
        raise RuntimeError(f"Emmen archive md5 mismatch: {h.hexdigest()}")
    if not (d / "extracted" / "input").exists():
        with zipfile.ZipFile(z) as zz:
            for m in zz.namelist():
                if "/input/" in f"/{m}" or "/mask/" in f"/{m}" or m.endswith("fold_info.pkl"):
                    zz.extract(m, d / "extracted")
    return d
