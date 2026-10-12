# Reproducing the dataset

Two levels:
- **Inference reproduction** (recommended): released model weights + public data → the national product.
  Deterministic up to GPU numerics (see "smoke test" for how close).
- **Full reproduction**: also retrain the models from the released labels. Possible, with documented
  differences (section 6).

## 1. Hardware, storage, environment

Reference machine (2026 run): 1 x RTX 4090 (24 GB), 48-core CPU, 503 GB RAM, ZFS pool on HDDs.
Minimum sensible: one GPU with ≥ 16 GB (smoke inference 2.6 GB at batch 1; training at batch 16 x 384 px
fits on 24 GB next to nothing else, exact peak not measured),
16 cores, 64 GB RAM (lower `readers` / `writers`), 2.5 TB disk.

| item | size (2026) |
|---|---|
| orthomosaic tiles | 1.98 TB |
| 3DBAG GeoPackage (zip 20 GB, deletable after unzipping) | 112 GB |
| BAG extract (zip + inner zips + Parquet) | ~10 GB |
| AHN5 + AHN6 DSM (only tiles with buildings) | ~250 GB |
| training set (expert npz + Utrecht/Emmen arrays) | ~17 GB |
| pseudo-label crops (presence model only) | 15 GB |
| national runs (per-tile Parquet + probability PNGs), per pass | ~10 GB |
| facets, flat orientation, artifact | < 5 GB |

```bash
uv sync --all-extras                                     # uses uv.lock (Python 3.12, CUDA 13.0 torch wheels)
# or: uv venv --python 3.12 && uv pip install --torch-backend cu130 -e ".[all]"
# or: pip install --extra-index-url https://download.pytorch.org/whl/cu130 -e ".[all]"
pytest                                                   # CPU unit tests
```

Configuration: `configs/2026.yaml` (+ an overlay with your paths, `configs/local.example.yaml`):
`nlpv -c configs/2026.yaml -c configs/local.yaml <command>`. All outputs go under `data_root`
(`NLPV_DATA_ROOT`, default `./data`).

## 2. Downloads and preparation

| step | command | runtime (2026) |
|---|---|---|
| orthomosaic (resumable) | `nlpv download ortho --workers 6` | ~5 h at ~110 MB/s |
| tile list | `nlpv prepare tiles` | seconds |
| cameras | `nlpv download cameras` | 1 min |
| 3DBAG | `nlpv download 3dbag` | 20 GB download + unzip (not timed) |
| BAG extract | `nlpv download bag` | ~10 min |
| BAG parse, BAG-only set | `nlpv prepare bag --workers 20` | Pand ~6 min at 20 workers (2026); VBO/NUM not timed |
| roof units | `nlpv prepare roof-units` | ~5 min |
| AHN DSM (+ index) | `nlpv download ahn` | ≈250 GB; not timed |
| CBS, Liander | `nlpv download cbs`, `nlpv download liander` | 1 min |
| yield table (PVGIS) | `nlpv yield-table --build` | not timed (16 PVGIS requests, 16 x 2 x ~2,000 hourly simulations) |
| release assets | labels, weights: see release/README.md | |

## 3. National passes (GPU)

```bash
export GDAL_CACHEMAX=256 MALLOC_ARENA_MAX=2
nlpv national --model presence        # presence model; BAG-only set of the presence pass
nlpv presence apply                    # classifier -> presence product (one row per pand)
nlpv national --model area             # area model; current BAG-only set
nlpv merge                             # presence + area + roof units
```

Each pass: ~16-22 h for 40,247 tiles (33,054 with buildings) at ~2,000-2,300 non-empty tiles/h,
10 reader + 10 writer processes, `--compile`. Both passes are resumable: tiles with an output Parquet
are skipped, so a killed run is simply restarted.

### Operational lessons (read before a national run)
- **GDAL block cache**: rasterio/GDAL caches 5 % of RAM per process by default; with 20-32 workers
  that alone filled ~60 % of RAM and the kernel's oom daemon (systemd-oomd) killed the pass after
  1.5-2 h. Always set `GDAL_CACHEMAX=256` (the CLI sets it if unset).
- **Heap growth**: long-lived numpy/OpenCV workers fragment the heap (one pass grew 66 → 105 GB in 5 h).
  Workers are recycled (`maxtasksperchild=200`) and `MALLOC_ARENA_MAX=2` is recommended.
- **Memory pressure, not RSS**: systemd-oomd reacts to reclaim pressure. Reading 2 TB of tiles through
  a ZFS cache while also training or running other IO-heavy jobs caused kills even when the pass itself
  was flat at ~60 GB. Run national passes alone, and run them as a service that restarts itself:

  ```bash
  systemd-run --user --unit=nlpv-area --collect -p Restart=on-failure -p RestartSec=60 \
    -E GDAL_CACHEMAX=256 -E MALLOC_ARENA_MAX=2 -E NLPV_DATA_ROOT=$NLPV_DATA_ROOT \
    $(which nlpv) -c $PWD/configs/2026.yaml national --model area
  ```
  oomd kills the largest reclaimer in the user slice, which may be an unrelated job (in 2026 it hit a
  backup first): keep other heavy jobs away from the pass.
- **Shared memory**: tiles travel between processes through `/dev/shm` blocks (`psm_*`, ~0.6 GB per tile
  in flight). A killed run leaves orphans; remove those no process holds before restarting:
  `for f in /dev/shm/psm_*; do fuser -s "$f" || rm -f "$f"; done`.
- **Throughput** is CPU-bound (decoding the JPEG-compressed tiles, ownership maps); the GPU is busy
  10-70 %. More writer processes help until memory pressure rises.
- Run each `nlpv` process from an environment that does not change during the run: forkserver workers
  re-import the package from disk.

## 4. Orientation and artifact (CPU)

```bash
nlpv facets --workers 6                 # ~3 s per tile, ~6 h national
nlpv flat-orientation --workers 4       # ~0.25 s per flat-roof PV building, ~15 h on 4 workers (max 4: memory)
nlpv artifact                           # minutes
nlpv validate cbs; nlpv validate pc6    # aggregate checks
```
`facets` and `flat-orientation` can run in parallel; both are resumable per tile. Flat orientation
reads imagery windows and the AHN DSM per building (peak ~4-5 GB per worker).

## 4b. Ground PV and history (GPU + CPU)

```bash
nlpv download cbs; nlpv prepare land          # NL land = union of the CBS municipalities
nlpv ground national                          # every window on NL land, model `models.ground` (resumable)
nlpv ground collect                           # per-tile installations -> ground.installations
nlpv ground evaluate                          # held-out ground test windows of the label release
nlpv download history-index                   # 2021-2025 tile indexes (small JSON, no imagery)
nlpv history plan                             # what to read per tile, from the ground pass maps
nlpv history segment                          # GPU, 2025 -> 2021 (range reads, resumable per tile-year)
OMP_NUM_THREADS=1 nlpv history shape          # CPU shape matching, all years
nlpv history aggregate                        # history table + summary
nlpv ground capacity                          # sites across tile borders, kWp (CBS field), checks
```

| stage | 2026 run | notes |
|---|---|---|
| ground national | 37,013 tiles on land, ~45 h compiled at a 200 W GPU cap (0.019 s per window; 0.031 eager) | 6 readers, 8 writers, batch 12; batch size did not matter, `torch.compile` gave 1.6x |
| ground collect | 2 min | 255,583 installations |
| history plan | 30 min CPU | 32,539 tiles with PV, 437,764 blocks of 200 m, 1,285,046 windows per year |
| history segment | ~9.5 h per year (~3,900 tiles/h) with the GPU shared | network: ~0.2 s per 200 m block range read; 6 readers x 4 threads |
| history shape | ~2.5 h for 5 years, 40 processes | `OMP_NUM_THREADS=1`: without it OpenCV gave each worker 190 threads (load 257 on 48 cores) |
| history aggregate | 10 min | |
| ground capacity | 1 min | 252,567 sites; factor 0.1520 kWp/m² |

Operational lessons from the 2026 runs:
- **Do not use the PDOK WMS for the history.** It serves re-encoded JPEG (10-35 % less sharp than the
  tiles; 2,500 px maximum per request) and the model then calls about twice the PV area in a city tile.
  The original tiles of every year are on the portal and read in place.
- **2026 tiles are 5 cm, earlier years 8 cm.** Any reader must resample 2026 exactly like
  `imagery.read_window` (nearest via `out_shape`); `history.imagery.read_block` is verified bit-identical.
- **One run per output directory.** A watcher that restarted the history pass when the service stopped
  (an oomd kill) started a second run on the same tiles; both wrote the same files for hours. Decode-check
  outputs written while two runs overlapped (none were damaged in 2026) and gate follow-up jobs on the
  pass's own completion message, not on the service state.
- **Read errors**: three tiles failed in the ground pass because one source tile had become unreadable on
  a degraded disk array (ZFS returned "No data available"). Re-download such a tile and re-run: the pass
  skips finished tiles.

## 5. Smoke test

A short end-to-end check of inference + postprocess on real tiles (single process, no compile,
< 3 GB GPU memory, ~15 s per tile):

```bash
nlpv -c configs/2026.yaml -c configs/local.yaml smoke --model area --tiles 75000_454000,140000_434000 --out /tmp/nlpv_smoke --batch 1
# against an existing national run and training directory:
NLPV_TEST_CONFIG=configs/local.yaml NLPV_TEST_REFERENCE=/path/to/train/v10 \
NLPV_TEST_AREA_RUN=/path/to/national_area NLPV_TEST_TILES=75000_454000 pytest -m realdata
```
Needs: the two tiles' 3x3 neighbourhood of orthomosaic tiles, cameras, 3DBAG, the BAG-only set and the
area weights. On the 2026 machine the smoke output matched the production pass: identical building
sets, ownership and lean scores; PV area per building within 0.37 m² (sums within 0.04 %), 99.97-99.998 %
of probability pixels identical (eager vs `torch.compile` numerics). Ported `facets` and
`flat-orientation` reproduced the research outputs for a tile exactly; the presence classifier
reproduced `p_pv` exactly.

## 6. Training (full reproduction)

```bash
nlpv labels build                      # expert samples: label rasters + images (2026 tiles, 2023 WMS)
nlpv download utrecht; nlpv download emmen; nlpv labels external
nlpv labels check --reference <existing train dir>     # optional round-trip check
# area model (recipe "area", ~35 min per 10k-step run on an RTX 4090)
nlpv cv --recipe area                  # 5 folds: train + out-of-fold features (~30 min per fold)
nlpv evaluate area --recipe area       # per-building area error vs area_truth.csv
nlpv train --recipe area               # final model on all samples -> runs/final_area
# presence model: teacher chain + pseudo-labels (as in 2026)
nlpv train --recipe teacher0                                   # FIT split
nlpv pseudo --recipe pseudo_v1 --teacher runs/final_teacher0/final.pt --shard 0   # shards 0-2
nlpv train --recipe teacher1 --subset v5
nlpv pseudo --recipe pseudo_v2 --teacher runs/final_teacher1/final.pt --shard 0   # shards 0-2
nlpv train --recipe presence --subset v5
nlpv cv --recipe presence --subset v6  # out-of-fold features for the classifier
nlpv presence fit                      # logistic classifier + threshold
```

Ground model (published = research "v14"): `nlpv labels build` also builds the ground windows (not the
test windows); the recipe adds rounds `ground_g1` + `ground_g3_agent` to all rooftop samples:

```bash
nlpv train --recipe ground                     # -> runs/final_ground (2,870 samples, ~35 min)
nlpv ground evaluate --ckpt runs/final_ground/final.pt
nlpv train --recipe ground_reviewed            # the author-reviewed g3 masks instead ("v15")
```

Differences from the 2026 run that cannot be removed with public data:
- The 2026 presence model and its teachers were trained on expert crops resampled from their original
  exports (data v2-v5). Those exports are not public; rebuilt samples are read from the orthomosaic
  tiles (the corrected domain). Expect slightly different presence models.
- Earlier label versions differ from the release in a few places: the release holds the final labels
  ("v10": 10 presence flips from the true-ortho re-review, edge rings). `--subset v5/v6` selects the
  same buildings; `nlpv labels build --no-edge-rings` gives the labels without rings.
- Teacher 0 was trained on data "v2" (before eroded negative regions); the release only has the
  final rasters.
- GPU training is not bit-deterministic.

The area recipe is reproducible from the release as is (data v10, no pseudo-labels).

## 7. Checking the label release

`tools/export_labels.py` was run once on the research data; it vectorises every label raster and
aborts unless the polygons rasterise back bit-exactly (2,423 / 2,423 samples). After download:
`nlpv labels check --reference <dir> --n 60` rebuilds a stratified sample and compares labels,
regions and images (2026: bit-exact; 2023 WMS images: mean difference 0.23 grey levels).

## 8. What was verified against the 2026 research outputs

| check | result |
|---|---|
| label release → rasters (`nlpv labels check`, all 2,423 samples, no images) | labels and target regions bit-exact |
| images of rebuilt samples (60 sampled) | 2026 samples bit-exact; 2023 WMS mean |Δ| 0.23 grey levels |
| Utrecht / Emmen chips rebuilt from the original downloads (120 sampled) | images and labels bit-exact |
| `nlpv evaluate area` on the research out-of-fold features + released `area_truth.csv` | area model folds 0-1: 10.0 % (n = 233); previous model 5-fold at p ≥ 0.8: 14.2 % (n = 624) — identical to the research numbers |
| `nlpv evaluate presence` on the research out-of-fold features | F1 0.975 (local2026, n = 1,353), 0.896 (national review, n = 241) — identical |
| presence classifier applied to one tile of the presence pass | `p_pv` identical |
| CV feature extraction (`presence/cv_features.py`), 5 buildings | identical to the research out-of-fold rows |
| smoke test vs production area pass, 2 tiles | ownership identical; PV area within 0.37 m² per building (GPU numerics) |
| facets and flat-roof orientation, 1 tile | identical to the research outputs |
| LAZ tilt calibration fit on the research evaluation table | 3.745 + 0.810·DSM (n = 56), 6.323 + 0.888·DSM (n = 670), as in `TILT_CAL` |
| camera parser on the 40 research GeoPackages | 224,877 exposures, values identical to the research Parquet |
| `download cbs`, tile list from the imagery index | byte-identical data / identical tile set (40,247) |
| ground label release → rasters (all 893 windows) and images (12 sampled) | bit-exact; recipe sample sets identical to research data v14 (2,870) / v15 (2,869); rooftop recipes unchanged (2,423) |
| `nlpv ground evaluate` with the published ground model | installation F1 0.988 (R 0.984, P 0.992), area 3.2 %, window F1 0.984 — identical to the research score |
| `nlpv ground national`, 2 tiles, eager vs the compiled production pass | same installations, area within 0.1 m², PV pixel IoU 0.997-0.998 (GPU numerics) |
| NL land mask from the CBS 2025 municipalities | identical to the research mask (35,087.7 km², symmetric difference 0) |
| `history.imagery.read_block` vs `imagery.read_window` (2026, incl. tile edges) | bit-identical |
| `nlpv history plan / segment / shape` for 2025, 3 tiles | probability maps, installation tables and presence calls identical to the research outputs |
| Liander download + postcode expansion | files identical; connections / feed-in per PC6 match the reference build (99.6 % identical counts) |

Not run end to end in this repository: the national passes themselves (rooftop, ground, history), merge on the full product,
artifact on the national data (unit-tested on synthetic inputs), downloads of the orthomosaic,
3DBAG, BAG, AHN, Utrecht and Emmen archives, BAG VBO/NUM parsing of the full extract, training and
pseudo-labelling (GPU-heavy; the code paths are the research ones, the loss and data loader are unit-tested).
