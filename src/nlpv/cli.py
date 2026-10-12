"""nlpv command line. Run `nlpv -h` or `nlpv <command> -h`; stages in order are listed in docs/REPRODUCE.md.

Every command reads the year configuration (-c, repeatable; default configs/2026.yaml) and takes
paths from it unless they are given explicitly.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import config


def _tiles_arg(s, cfg):
    """'x_y,x_y' or a JSON file of [x, y] pairs; default: the national tile list of the config."""
    if not s:
        return json.load(open(cfg.path("national.tiles")))
    if os.path.exists(s):
        return [tuple(t) for t in json.load(open(s))]
    return [tuple(int(v) for v in t.split("_")) for t in s.split(",")]


def _recipe(cfg, name):
    r = dict(cfg[f"training.{name}"])
    r["pseudo"] = [str(cfg.resolve(p)) for p in r.get("pseudo", [])]
    return r


# ----------------------------------------------------------------------------- commands

def cmd_download(a, cfg):
    from .sources import download as d
    what = a.what
    if what == "ortho":
        d.ortho_tiles(workers=a.workers, limit=a.limit, tiles=_tiles_arg(a.tiles, cfg) if a.tiles else None)
    elif what == "cameras":
        d.cameras()
    elif what == "3dbag":
        d.bag3d()
    elif what == "bag":
        d.bag_extract()
    elif what == "ahn":
        d.ahn(tiles=_tiles_arg(a.tiles, cfg) if a.tiles else None, workers=a.workers)
    elif what == "cbs":
        d.cbs()
    elif what == "liander":
        d.liander()
    elif what == "utrecht":
        d.utrecht()
    elif what == "emmen":
        d.emmen()
    elif what == "history-index":
        from .history.imagery import download_indexes
        download_indexes(cfg["history.years"])


def cmd_prepare(a, cfg):
    if a.what == "tiles":
        from .national import tiles_from_index
        from .sources.download import portal_index
        idx = cfg.path("imagery.index")
        if not idx.exists():
            portal_index(cfg["imagery.index_url"], idx)
        tiles = tiles_from_index(idx)
        out = cfg.path("national.tiles")
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(tiles, open(out, "w"))
        print(f"{len(tiles)} tiles -> {out}")
    elif a.what == "bag":
        from .sources import bag
        d = cfg.path("bag.dir")
        zips = {k: next(d.glob(f"9999{k}*.zip")) for k in ("PND", "VBO", "NUM")}
        for k in ("PND", "VBO", "NUM"):
            bag.parse(str(zips[k]), k, d / f"shards_{k.lower()}", workers=a.workers)
        bag.consolidate_pand(d / "shards_pnd", cfg.path("bag.pand"))
        bag.consolidate_vbo(d / "shards_vbo", d / "shards_num", cfg.path("bag.vbo"))
        bag.summary(cfg.path("bag.pand"))
        bag.bag_only(cfg.path("bag.pand"), cfg.path("bag3d.gpkg"), cfg.path("bag.bag_only"))
    elif a.what == "roof-units":
        from .roof_units import build
        build(cfg.path("bag.pand"), cfg.path("bag.roof_units"), dist=float(cfg["bag.roof_unit_dist_m"]))
    elif a.what == "ahn-index":
        from .orientation.ahn import build_index
        build_index()
    elif a.what == "land":
        from .ground.union import build_land
        out = cfg.path("ground.land")
        out.parent.mkdir(parents=True, exist_ok=True)
        build_land(cfg.path("cbs.dir") / "municipalities.json", out)


def cmd_labels(a, cfg):
    labels = Path(a.labels) if a.labels else cfg.path("labels.dir")
    train_dir = Path(a.out) if a.out else cfg.path("labels.train_dir")
    if a.what == "build":
        from .labels.build import build
        build(labels, train_dir, edge_rings=not a.no_edge_rings and bool(cfg.get("labels.edge_rings", True)),
              images=not a.no_images, workers=a.workers)
    elif a.what == "external":
        from .labels.external import build
        build(labels / "external_chips.csv", cfg.path("external.utrecht_dir"), cfg.path("external.emmen_dir"), train_dir)
    elif a.what == "check":
        from .labels.check import check_human
        df = check_human(labels, a.reference, n=a.n, images=not a.no_images)
        if a.report:
            df.to_csv(a.report, index=False)
    elif a.what == "check-external":
        from .labels.check import check_external
        df = check_external(labels / "external_chips.csv", cfg.path("external.utrecht_dir"), cfg.path("external.emmen_dir"),
                            a.reference, n=a.n)
        if a.report:
            df.to_csv(a.report, index=False)


def cmd_train(a, cfg):
    from .seg.train import train
    r = _recipe(cfg, a.recipe)
    out = Path(a.out) if a.out else cfg.path("runs") / (f"cv_{a.recipe}_f{a.fold}" if a.fold >= 0 else f"final_{a.recipe}")
    train(a.data or cfg.path("labels.train_dir"), out, r, fold=a.fold, workers=a.workers, pseudo_dirs=r["pseudo"],
          subset=a.subset if a.subset else r.get("subset"))


def cmd_pseudo(a, cfg):
    from .seg.pseudo import run
    p = cfg[f"training.{a.recipe}"]
    tiles = json.load(open(cfg.resolve(p["tiles"])))
    run(a.teacher, tiles, a.out or cfg.path("runs") / a.recipe, per_tile=p["per_tile"], hi=p["hi"], lo=p["lo"], seed=p["seed"],
        shard=a.shard, nshards=p["shards"])


def cmd_cv(a, cfg):
    """Spatial CV of one recipe: per fold train (unless final.pt exists) + out-of-fold features."""
    from .presence.cv_features import run as features
    from .seg.train import train
    r = _recipe(cfg, a.recipe)
    data = a.data or cfg.path("labels.train_dir")
    subset = a.subset if a.subset else r.get("subset")
    for f in [int(x) for x in a.folds.split(",")]:
        out = cfg.path("runs") / f"cv_{a.recipe}_f{f}"
        if not (out / "final.pt").exists():
            train(data, out, r, fold=f, workers=a.workers, pseudo_dirs=r["pseudo"], subset=subset)
        if not (out / "oof_tiles_notta.csv").exists():
            features(out / "final.pt", data, f, out / "oof_tiles_notta.csv", tta=False, subset=subset)


def cmd_evaluate(a, cfg):
    runs = cfg.path("runs")
    csvs = a.csv or [str(runs / f"cv_{a.recipe}_f{f}" / "oof_tiles_notta.csv") for f in a.folds.split(",")]
    if a.what == "area":
        from .evaluate.area import evaluate, print_report
        print_report(evaluate(csvs, Path(a.labels or cfg.path("labels.dir")) / "area_truth.csv", col=a.col))
    else:
        from .presence.classifier import load_oof, report
        report(load_oof(csvs))


def cmd_presence(a, cfg):
    from .presence import classifier
    if a.what == "fit":
        runs = cfg.path("runs")
        csvs = a.csv or [str(runs / f"cv_{a.recipe}_f{f}" / "oof_tiles_notta.csv") for f in range(5)]
        classifier.fit(csvs, a.out or cfg.path("models.presence_classifier"), kind=a.kind)
    else:
        out = Path(a.out) if a.out else cfg.path("national.presence_product").parent
        classifier.apply(a.run or cfg.path("national.presence_run"), a.classifier or cfg.path("models.presence_classifier"), out)


def cmd_national(a, cfg):
    from . import national
    national._env_note()
    model = a.ckpt or cfg.path(f"models.{a.model}")
    out = a.out or cfg.path(f"national.{a.model}_run")
    key = "bag.presence_bag_only" if a.model == "presence" and not a.same_bag_only else "bag.bag_only"
    if not cfg.path(key).exists():
        # the July 2025 extract used by the 2026 presence pass is no longer downloadable: use the current set
        print(f"{cfg.path(key)} not found; using bag.bag_only", flush=True)
        key = "bag.bag_only"
    national.run(model, _tiles_arg(a.tiles, cfg), out, readers=a.readers or cfg["national.readers"],
                 writers=a.writers or cfg["national.writers"], batch=a.batch or cfg["national.batch"],
                 compile_model=not a.no_compile, bag_only_key=key)


def cmd_smoke(a, cfg):
    from . import national
    model = a.ckpt or cfg.path(f"models.{a.model}")
    national.smoke(model, _tiles_arg(a.tiles, cfg), a.out, batch=a.batch)


def cmd_merge(a, cfg):
    from .merge import merge
    merge(a.presence or cfg.path("national.presence_product"), a.area_run or cfg.path("national.area_run"),
          a.out or cfg.path("national.merged"), units_path=cfg.path("bag.roof_units"), main_col=a.col or cfg["national.area_threshold_col"])


def cmd_facets(a, cfg):
    from .orientation.facets import run
    run(a.area_run or cfg.path("national.area_run"), a.out or cfg.path("national.facets"),
        tiles=_tiles_arg(a.tiles, cfg) if a.tiles else None, workers=a.workers, limit=a.limit)


def cmd_flat(a, cfg):
    from .orientation.flat import run
    run(_tiles_arg(a.tiles, cfg), a.area_run or cfg.path("national.area_run"), a.out or cfg.path("national.flat"),
        workers=a.workers, render_p=a.render_p)


def cmd_laz(a, cfg):
    from .orientation import laz_calibration as lc
    if a.what == "points":
        lc.run(a.laz, a.arrays, a.area_run or cfg.path("national.area_run"), a.out, year=a.year)
    else:
        import glob
        ev = lc.evaluate(sorted(glob.glob(f"{a.out}/*_faces.parquet")), a.arrays)
        ev.to_parquet(Path(a.out) / "evaluated.parquet", index=False)
        print(json.dumps(lc.fit_tilt_calibration(ev), indent=1))


def cmd_yield(a, cfg):
    from . import yield_table
    p = cfg.path("yield_table")
    if a.build or not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        yield_table.build(p)
    yield_table.sanity(p)


def cmd_artifact(a, cfg):
    from .artifact import build
    build(a.national or cfg.path("national.merged"), a.facets or cfg.path("national.facets"), a.flat or cfg.path("national.flat"),
          a.out or cfg.path("national.artifact"), cfg.path("bag.pand"), cfg.path("cbs.dir"), cfg["cbs.period"], cfg.path("yield_table"))


def cmd_validate(a, cfg):
    if a.what == "cbs":
        from .validate.cbs import check
        check(a.national or cfg.path("national.merged"), cfg.path("cbs.dir"), cfg["cbs.period"], area_col=a.col)
    else:
        from .sources.download import liander
        from .validate.pc6 import check
        files = liander()
        check(a.national or cfg.path("national.merged"), cfg.path("bag.vbo"), files["consumption_url"], files["feedin_url"])


def cmd_ground(a, cfg):
    from .ground import national
    if a.what == "national":
        national.run(a.ckpt or cfg.path("models.ground"), _tiles_arg(a.tiles, cfg), a.out or cfg.path("ground.run"),
                     readers=a.readers or cfg["ground.readers"], writers=a.writers or cfg["ground.writers"],
                     batch=a.batch or cfg["ground.batch"], compile_model=not a.no_compile)
    elif a.what == "collect":
        national.collect(a.out or cfg.path("ground.run"), cfg.path("ground.installations"))
    elif a.what == "evaluate":
        from .ground.evaluate import score
        score(a.ckpt or cfg.path("models.ground"), a.labels or cfg.path("labels.dir"), out=a.report)
    elif a.what == "capacity":
        from .ground.capacity import run
        hist = cfg.path("history.run") / f"history_{min(cfg['history.years'])}_{cfg.year}.parquet"
        run(cfg.path("ground.installations"), a.out or cfg.path("ground.product"), cfg.path("cbs.dir"), cfg["cbs.period"],
            history=a.history or hist, national_year=cfg.year)


def cmd_history(a, cfg):
    years = [int(y) for y in a.years.split(",")] if a.years else cfg["history.years"]
    if a.what == "plan":
        from .history.segment import plan
        plan(_tiles_arg(a.tiles, cfg), procs=a.procs or 16)
    elif a.what == "segment":
        from .history.segment import run
        run(a.ckpt or cfg.path("models.ground"), _tiles_arg(a.tiles, cfg), years, readers=cfg["history.readers"],
            threads=cfg["history.threads"], writers=cfg["history.writers"], batch=cfg["history.batch"], compile_model=not a.no_compile)
    elif a.what == "shape":
        from .history.shape import run
        run(years, tiles=_tiles_arg(a.tiles, cfg) if a.tiles else None, procs=a.procs or cfg["history.shape_procs"])
    elif a.what == "aggregate":
        from .history.aggregate import run
        gi = cfg.path("ground.installations")
        run(years, ground_installations=gi if gi.exists() else None)


def cmd_review(a, cfg):
    if a.what == "queue":
        import pandas as pd
        from .review.queue import build
        build(pd.read_csv(a.items, dtype={"pand_id": str}), a.queue, prefix=a.prefix, projected=not a.footprint)
    elif a.what == "serve":
        import uvicorn
        os.environ["NLPV_REVIEW_QUEUE"] = str(Path(a.queue).resolve())
        uvicorn.run("nlpv.review.app:app", host=a.host, port=a.port)
    elif a.what == "score":
        from .review.ingest import score
        score(a.queue, a.national or cfg.path("national.merged"))
    elif a.what == "ingest":
        from .review.ingest import ingest
        ingest(a.queue, a.labels or cfg.path("labels.dir"), a.out, a.prefix, a.round)


# ----------------------------------------------------------------------------- parser

def parser():
    ap = argparse.ArgumentParser(prog="nlpv", description="National Dutch PV dataset pipeline (rooftop, ground, history)")
    ap.add_argument("-c", "--config", action="append", help="YAML config (repeatable; default configs/2026.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("download", help="download public inputs")
    p.add_argument("what", choices=["ortho", "cameras", "3dbag", "bag", "ahn", "cbs", "liander", "utrecht", "emmen", "history-index"])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--tiles", default=None, help="x_y,x_y or JSON list (ortho / ahn subset)")
    p.set_defaults(fn=cmd_download)

    p = sub.add_parser("prepare", help="derived inputs: tile list, BAG parse + BAG-only set, roof units, AHN index, NL land")
    p.add_argument("what", choices=["tiles", "bag", "roof-units", "ahn-index", "land"])
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("labels", help="vector labels -> training rasters; round-trip checks")
    p.add_argument("what", choices=["build", "external", "check", "check-external"])
    p.add_argument("--labels", default=None, help="label release dir (default labels.dir)")
    p.add_argument("--out", default=None, help="training dir (default labels.train_dir)")
    p.add_argument("--reference", default=None, help="existing training dir to compare with (check)")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--report", default=None)
    p.add_argument("--no-images", action="store_true")
    p.add_argument("--no-edge-rings", action="store_true", help="data v9 labels (no 1-3 px ring)")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(fn=cmd_labels)

    p = sub.add_parser("train", help="train a segmenter recipe (GPU)")
    p.add_argument("--recipe", default="area", choices=["area", "presence", "teacher0", "teacher1", "ground", "ground_reviewed"])
    p.add_argument("--fold", type=int, default=-1)
    p.add_argument("--data", default=None)
    p.add_argument("--subset", default=None, choices=[None, "fit", "v5", "v6"])
    p.add_argument("--out", default=None)
    p.add_argument("--workers", type=int, default=10)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("pseudo", help="pseudo-label crops with a teacher (GPU)")
    p.add_argument("--recipe", default="pseudo_v1", choices=["pseudo_v1", "pseudo_v2"])
    p.add_argument("--teacher", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_pseudo)

    p = sub.add_parser("cv", help="spatial 5-fold CV: train per fold + out-of-fold per-BAG features (GPU)")
    p.add_argument("--recipe", default="area", choices=["area", "presence"])
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--data", default=None)
    p.add_argument("--subset", default=None, choices=[None, "fit", "v5", "v6"])
    p.add_argument("--workers", type=int, default=10)
    p.set_defaults(fn=cmd_cv)

    p = sub.add_parser("evaluate", help="area / presence metrics from out-of-fold features")
    p.add_argument("what", choices=["area", "presence"])
    p.add_argument("--recipe", default="area")
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--csv", nargs="*", default=None)
    p.add_argument("--col", default="cs_area", help="cs_area (p >= .5) | cs_hi (p >= .8) | cs_soft")
    p.add_argument("--labels", default=None)
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("presence", help="fit the presence classifier on OOF features / apply it to a national run")
    p.add_argument("what", choices=["fit", "apply"])
    p.add_argument("--recipe", default="presence")
    p.add_argument("--csv", nargs="*", default=None)
    p.add_argument("--kind", default="logreg", choices=["logreg", "gbm"])
    p.add_argument("--run", default=None)
    p.add_argument("--classifier", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_presence)

    p = sub.add_parser("national", help="national GPU pass (resumable)")
    p.add_argument("--model", default="area", choices=["area", "presence"])
    p.add_argument("--ckpt", default=None)
    p.add_argument("--tiles", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--readers", type=int, default=None)
    p.add_argument("--writers", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--same-bag-only", action="store_true", help="presence pass with the current BAG-only set")
    p.set_defaults(fn=cmd_national)

    p = sub.add_parser("smoke", help="sequential inference + postprocess on 1-2 tiles (no pools, no compile)")
    p.add_argument("--model", default="area", choices=["area", "presence"])
    p.add_argument("--ckpt", default=None)
    p.add_argument("--tiles", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=2)
    p.set_defaults(fn=cmd_smoke)

    p = sub.add_parser("merge", help="presence product + area pass + roof units -> per-BAG product")
    p.add_argument("--presence", default=None)
    p.add_argument("--area-run", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--col", default=None)
    p.set_defaults(fn=cmd_merge)

    p = sub.add_parser("facets", help="owned PV per 3DBAG roof plane (CPU)")
    p.add_argument("--area-run", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--tiles", default=None)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(fn=cmd_facets)

    p = sub.add_parser("flat-orientation", help="flat-roof mount type / facing / tilt from the AHN DSM (CPU)")
    p.add_argument("--area-run", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--tiles", default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--render-p", type=float, default=0.0)
    p.set_defaults(fn=cmd_flat)

    p = sub.add_parser("laz-calibration", help="optional: calibrate DSM tilt against AHN point clouds")
    p.add_argument("what", choices=["points", "fit"])
    p.add_argument("--laz", default=None)
    p.add_argument("--arrays", required=True, help="flat-orientation output rows (one parquet)")
    p.add_argument("--area-run", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--year", type=int, default=None)
    p.set_defaults(fn=cmd_laz)

    p = sub.add_parser("yield-table", help="PVGIS TMY -> kWh/kWp per orientation table")
    p.add_argument("--build", action="store_true")
    p.set_defaults(fn=cmd_yield)

    p = sub.add_parser("artifact", help="facets / buildings / units parquet + metadata (kWp calibrated to CBS)")
    p.add_argument("--national", default=None)
    p.add_argument("--facets", default=None)
    p.add_argument("--flat", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_artifact)

    p = sub.add_parser("validate", help="aggregate checks: Liander PC6 feed-in, CBS municipal capacity")
    p.add_argument("what", choices=["pc6", "cbs"])
    p.add_argument("--national", default=None)
    p.add_argument("--col", default="pv_area_m2")
    p.set_defaults(fn=cmd_validate)

    p = sub.add_parser("ground", help="ground / non-BAG PV: national pass, collect installations, test-set evaluation, sites + kWp")
    p.add_argument("what", choices=["national", "collect", "evaluate", "capacity"])
    p.add_argument("--history", default=None, help="history table for the capacity check (default history.run)")
    p.add_argument("--ckpt", default=None, help="default models.ground")
    p.add_argument("--tiles", default=None)
    p.add_argument("--out", default=None, help="run dir (national, collect; default ground.run) / output table (capacity)")
    p.add_argument("--labels", default=None, help="label release dir with the ground_test windows (evaluate)")
    p.add_argument("--report", default=None, help="prefix for per-installation / per-window CSVs (evaluate)")
    p.add_argument("--readers", type=int, default=None)
    p.add_argument("--writers", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--no-compile", action="store_true")
    p.set_defaults(fn=cmd_ground)

    p = sub.add_parser("history", help="2021-2025 history of the 2026 installations: plan, segment (GPU), shape, aggregate")
    p.add_argument("what", choices=["plan", "segment", "shape", "aggregate"])
    p.add_argument("--years", default=None, help="comma-separated (default history.years)")
    p.add_argument("--ckpt", default=None, help="default models.ground")
    p.add_argument("--tiles", default=None)
    p.add_argument("--procs", type=int, default=None)
    p.add_argument("--no-compile", action="store_true")
    p.set_defaults(fn=cmd_history)

    p = sub.add_parser("review", help="expert review queue / app / scoring / label ingestion")
    p.add_argument("what", choices=["queue", "serve", "score", "ingest"])
    p.add_argument("--queue", required=True)
    p.add_argument("--items", default=None, help="csv with pand_id [, stratum, note] (queue)")
    p.add_argument("--prefix", default="REV")
    p.add_argument("--footprint", action="store_true", help="show the raw footprint instead of the projected roof")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8050)
    p.add_argument("--national", default=None)
    p.add_argument("--labels", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--round", default="review")
    p.set_defaults(fn=cmd_review)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    cfg = config.activate(a.config or [str(config.REPO_ROOT / "configs" / "2026.yaml")])
    os.environ.setdefault("GDAL_CACHEMAX", "256")
    a.fn(a, cfg)


if __name__ == "__main__":
    sys.exit(main())
