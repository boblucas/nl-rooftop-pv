# nl-rooftop-pv: rooftop solar panels for every building in the Netherlands

`nlpv` builds a national rooftop photovoltaic (PV) dataset for the Netherlands from public data.
For every BAG building (pand) it gives whether there are solar panels on its roof, the panel area,
the orientation and tilt of each group of panels, an estimated installed capacity (kWp) and the
expected annual yield. The 2026 edition is based on the 2026 8 cm aerial photographs of
Beeldmateriaal Nederland (via PDOK), the BAG building register, 3DBAG roof planes and AHN height data.

Why: grid operators, municipalities and researchers need to know where solar generation is
connected, down to a street or a low-voltage cable. Public registers are aggregated (CBS per
municipality, network operators per postcode range) or incomplete. Aerial imagery shows every
installation, but turning it into per-building numbers needs a detector, a way to assign panels to
the right roof (buildings lean in orthophotos), and orientation data for yield.

The pipeline is year-parametrised: when the 2027 photographs are published, the same commands
produce a 2027 edition (see [docs/NEW_YEAR.md](docs/NEW_YEAR.md)).

## Outputs

| file | one row per | main columns |
|---|---|---|
| `buildings.parquet` | BAG pand (~11.1 M) | `pv`, `p_pv`, `pv_area_m2`, `pv_panel_area_m2`, `kwp`, `kwh_yr`, `main_azimuth_deg`, `main_tilt_deg`, `unit_id` |
| `facets.parquet` | group of panels with one orientation | `pand_id`, `mount`, `azimuth_deg`, `tilt_deg`, `area_proj_m2`, `area_panel_m2`, `kwp`, `yield_kwh_kwp`, `kwh_yr`, `p99_kw` |
| `units.parquet` | roof unit (pand whose footprints touch) | `n_pand`, `pv_pand`, `pv_area_m2`, `kwp`, `kwh_yr` |
| `metadata.json` | | kWp calibration factor, totals, shares by orientation source |

Coordinates are RD New (EPSG:28992). Full schemas, units and limitations: [docs/DATASET_CARD.md](docs/DATASET_CARD.md).

## How it works (short)

1. A UNet with a ConvNeXt-B encoder segments PV pixels on the 8 cm orthomosaic, near buildings only.
2. Ownership: the orthomosaic is rectified to the terrain, so roofs appear displaced away from the
   camera. Each 3DBAG roof plane is shifted by its relief displacement towards the camera that most
   likely took the picture (the nearest exposure, or the one from the neighbouring flight strip,
   whichever makes the shifted roof outlines match the image edges better). PV pixels on a shifted
   roof belong to that building.
3. Presence per building comes from a logistic classifier on the owned-PV features. Panel area comes
   from a second segmenter trained for clean array boundaries.
4. Pitched-roof panels take the 3DBAG plane's azimuth and slope. Flat-roof arrays get east-west or
   single-facing racks, a facing and a tilt from the AHN surface model (tilt calibrated on lidar points).
5. Capacity is panel area x one national kWp/m² factor, calibrated to the CBS rooftop capacity.
   Yield per orientation comes from PVGIS typical meteorological years.

Details and the lessons behind each choice: [docs/METHOD.md](docs/METHOD.md).

## Accuracy (2026)

All numbers come from blind expert review or spatial cross-validation (models never saw the 2 km block
of a test building). Sample sizes are small; the evaluation sets are described in the dataset card.

- **Presence on random address buildings**: two blind expert review rounds of the national product,
  198 buildings in total: 0 missed, 2 false detections (precision ≈ 0.98, recall 1.00 with a 95 %
  lower bound of about 0.96).
- **Presence, spatial CV** on 1,353 expert-labelled buildings: F1 0.975 (precision 0.970, recall 0.979).
  Hard cases are much worse: buildings with 0.5-3 m² of owned PV, uncertain model scores, and buildings
  where the two camera hypotheses disagree reach 63-92 % accuracy. In blind re-checks about 2.5 % of
  the expert labels themselves turned out wrong, so F1 values above ~0.97 are hard to measure.
- **Panel area per building** (area model, 2 of the 5 CV folds, 233 buildings): median absolute error
  10 %, 69 % within ±20 %, median signed error −0.2 %. It is 7.8 % on buildings whose panels lie
  clearly on their own roof and ~31 % on hard ownership cases (one physical roof split over several BAG
  pand), where the area is underestimated. The summed area of this test set is 9 % low, almost all of
  it from those hard cases (−1.9 % on the clean buildings). Random errors average out over groups:
  ±13 % (90 % interval) for groups of 100 PV buildings (measured with the previous area model).
- **Aggregates**: detected area against CBS municipal rooftop capacity, Pearson 0.98 (log-log, 216
  municipalities); against Liander small-consumer feed-in per postcode, Spearman 0.73-0.76.
- **Orientation**: 3DBAG roof azimuth agrees with AHN to 0.1° (median). Flat-roof mount type agrees
  with visual inspection for 64 of 67 arrays. Calibrated flat-roof tilt has a median error of ~1.3°.
- **Known gaps**: installations after the spring 2026 flight are missing; solar-thermal collectors may
  be counted as PV; several percent of individual arrays (mostly small, low-contrast ones) are missed;
  kWp uses one national W/m² factor (municipal deviations of roughly ±15 %).

## Quick start

```bash
git clone <repo-url> nl-rooftop-pv && cd nl-rooftop-pv
uv venv --python 3.12 && uv pip install --torch-backend cu130 -e ".[all]"   # pip: see docs/REPRODUCE.md
pytest                                                                        # CPU tests, < 1 min

# use the released dataset: read the Parquet files
python -c "import pandas as pd; b = pd.read_parquet('buildings.parquet'); print(b.kwp.sum() / 1e6, 'GWp')"

# reproduce one imagery year (~2.4 TB disk, one 24 GB GPU, ~3 days end to end)
nlpv download ortho; nlpv download cameras; nlpv download 3dbag; nlpv download bag
nlpv prepare tiles; nlpv prepare bag; nlpv prepare roof-units
nlpv national --model presence; nlpv presence apply
nlpv national --model area; nlpv merge
nlpv download ahn; nlpv facets; nlpv flat-orientation
nlpv download cbs; nlpv yield-table; nlpv artifact
```

The inference stages need the released model weights; training needs the vector labels (see
[release/README.md](release/README.md)). Step-by-step instructions, compute and runtimes are in
[docs/REPRODUCE.md](docs/REPRODUCE.md); data sources and licences in [docs/DATA.md](docs/DATA.md).

## Repository layout

```
configs/      year configs (2026.yaml, 2027.example.yaml, local.example.yaml), pseudo-label tile lists
src/nlpv/     sources/ (downloads, BAG parsing), labels/ (vector labels <-> training rasters),
              seg/ (model, training, inference, pseudo-labels), ownership.py, parallax.py, national.py,
              presence/, merge.py, roof_units.py, orientation/ (facets, flat roofs, AHN, LAZ calibration),
              yield_table.py, artifact.py, validate/, evaluate/, review/ (expert review app)
tests/        CPU unit tests; tests/test_realdata.py runs against local data when configured
tools/        export_labels.py (how the label release was made from the research data)
release/      what a release contains (labels, weights, dataset) with sizes and checksums
docs/         METHOD, DATA, DATASET_CARD, REPRODUCE, NEW_YEAR
```

## Licence and attribution

The licences for code and data are not decided yet (see [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md));
`LICENSE` and `LICENSE-DATA` are placeholders. Any use of the dataset must credit the upstream sources
listed in [docs/DATA.md](docs/DATA.md): Beeldmateriaal Nederland / PDOK, Kadaster (BAG), 3DBAG, AHN,
CBS and PVGIS, and for training data Utrecht University and the University of Groningen.
