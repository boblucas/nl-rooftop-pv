# Dataset card: Dutch rooftop PV 2026 (nlpv)

## Summary

Per BAG building (pand) in the Netherlands: rooftop PV presence, panel area, panel groups with
orientation and tilt, estimated installed capacity and expected yield, derived from the 2026 8 cm
aerial orthomosaic and public building / height data. Reference moment: the 2026 spring flight
(imagery), BAG extract of 8 September 2026, 3DBAG v20250903, AHN5 (2023-2024) / AHN6 (2025),
capacity calibrated to CBS end-2025. CRS: RD New (EPSG:28992). Producer: see RELEASE_CHECKLIST.md
(to be filled in). Version: 2026.1 (pending).

Intended uses: aggregate PV capacity and generation per street, postcode, neighbourhood, feeder or
municipality; planning and research. The per-building values are estimates with known error modes
(below) and should not be used to make decisions about individual households.

## Files

### `buildings.parquet` (one row per BAG pand; ~11.1 M rows)

| column | type | unit | meaning |
|---|---|---|---|
| pand_id | string | | BAG pand identificatie, 16 digits |
| x, y | float | m (RD) | footprint centroid |
| pv | bool | | rooftop PV present (presence classifier, or area rule for pand newer than the presence pass) |
| p_pv | float | 0-1 | classifier probability (NaN when presence came from the area rule) |
| presence_source | string | | `classifier` or `area_rule_new_bag` |
| pv_area_m2 | float | m² | owned PV area as seen from above (projected), incl. attached annex PV; 0 if not pv |
| area_source | string | | `area_model`; `presence_model` when the area model found < 1 m² on a PV building; empty if not pv |
| footprint_m2 | float | m² | BAG footprint area |
| build_year | int | | BAG oorspronkelijk bouwjaar |
| unit_id, unit_n_pand | string, int | | roof unit (connected pand) and its size |
| n_facets | float | | number of facets (NaN if no PV) |
| pv_panel_area_m2 | float | m² | in-plane panel area = sum of facet area_panel_m2 |
| kwp | float | kWp | estimated installed capacity (0 if no PV) |
| kwh_yr | float | kWh/yr | expected annual AC yield (typical meteorological year) |
| p99_kw_noncoincident | float | kW | sum over facets of the 99th-percentile hourly output (facets peak at different hours) |
| main_azimuth_deg, main_tilt_deg, main_mount | float, float, string | deg | orientation of the facet with the most kWp |
| orientation_source | string | | most common facet source (see below) |
| yield_kwh_kwp | float | kWh/kWp | kwh_yr / kwp |

### `facets.parquet` (one row per group of panels with one orientation)

| column | type | unit | meaning |
|---|---|---|---|
| pand_id, facet | string, int | | building and facet number |
| source | string | | `roof_plane` (pitched 3DBAG plane), `flat_ahn` (flat-roof array resolved in AHN), `flat_sibling` (copied from the building's largest resolved array), `flat_prior` (footprint axis + size prior), `unknown` |
| mount | string | | `flush` (on a pitched roof), `rack_single`, `rack_ew` (one of the two halves of an east-west tent), `unknown` |
| azimuth_deg | float | deg | panel facing (downslope direction), clockwise from north (180 = south) |
| tilt_deg | float | deg | panel tilt |
| area_proj_m2 | float | m² | projected (top-view) panel area of the facet |
| area_panel_m2 | float | m² | in-plane panel area = area_proj_m2 / cos(tilt) |
| confidence | float | 0-1 | orientation confidence (1 for roof planes, AHN classifier confidence for flat roofs, 0 for priors) |
| kwp | float | kWp | area_panel_m2 x national factor (metadata.json) |
| yield_kwh_kwp, p99_kw_kwp | float | kWh/kWp, kW/kWp | from the PVGIS-based yield table (location, mount, azimuth, tilt) |
| kwh_yr, p99_kw | float | kWh/yr, kW | per facet |

### `units.parquet` (one row per roof unit)

`unit_id`, `n_pand`, `pv_pand` (pand with PV), `pv_area_m2`, `kwp`, `kwh_yr`, `x`, `y` (mean of the pand
centroids). A unit is a set of pand whose footprints are within 0.2 m of each other (a terraced row, a
city block, a hall split over several pand).

### `metadata.json`

Input paths, `kwp_per_m2_panel` (national factor per m² of panel area), `cbs_period`,
`cbs_nl_rooftop_kwp`, totals (`pv_buildings`, `n_facets`, `kwp_total`, `kwh_total`,
`mean_yield_kwh_kwp`), shares of kWp by facet source and by mount.

## Labels (`labels/`, separate release)

The expert labels used for training and evaluation, as vectors in RD New (schema in
`src/nlpv/labels/schema.py`; 67 MB in total):

| file | rows | content |
|---|---|---|
| samples.parquet | 2,423 | one 64 m window (8 cm) per expert building: target pand, verdict, label type, image source, provenance flags, window polygon, BAG footprint |
| label_polygons.parquet | 4,166 | per sample and class (`pv`, `not_pv`, `not_pv_edge_ring`) one MultiPolygon on pixel edges |
| target_regions.parquet | 2,423 | target roof region per sample |
| area_truth.csv | 624 | per-building PV area truth for area evaluation |
| expert_answers.parquet | 729 | raw answers of the October 2026 review rounds (verdict, drawn panels; no comments) |
| external_chips.csv | 53,653 | Utrecht / Emmen chips used for training (rebuilt from the original downloads) |

Samples by source: 1,353 on 2026 imagery (721 absent, 424 with panel masks, 208 presence-only; 750 of
them from a national random sample of address buildings), 582 on 2023 imagery (413 masks, 169 absent),
488 from two blind national review rounds (random address buildings 198, uncertain 126, small PV 88,
camera disagreement 76). Positions: `label_position = mosaic_2026` means where things appear in the 2026
orthomosaic (roofs lean); the true-ortho re-review answers are in true map position. Pixels covered by
no polygon are unknown. Every sample rasterises back bit-exactly to the training rasters of the 2026
models; the 2026 training images are re-read bit-exactly from the orthomosaic tiles, the 2023 ones from
the PDOK WMS (mean difference 0.23 grey levels).

## Accuracy

| what | evaluation set | result |
|---|---|---|
| presence, unbiased | blind expert review of the national product, random address buildings, 2 rounds (n = 198, prevalence ~0.43) | 0 FN, 2 FP: precision 0.98, recall 1.00 (95 % lower bound ≈ 0.96) |
| presence, spatial CV | 1,353 expert buildings on 2026 imagery / 241 national review answers (out-of-fold, 1,594 in total) | F1 0.975 (P 0.970, R 0.979) / F1 0.896 (review rounds over-sample hard strata) |
| presence, hard strata | national review rounds 1 / 2: uncertain score (n = 66 / 60), small owned PV 0.5-3 m² (38 / 50), camera disagreement (39 / 37) | accuracy 70-74 %, 63-78 %, 90-92 % |
| label quality | blind re-check of 40 random agreements / 60 disagreements | 2.5 % / 43 % of stored labels wrong |
| area per building | area model, CV folds 0-1, expert masks + drawn outlines (n = 233) | median abs. error 10.0 %, 69 % within ±20 %, signed median −0.2 %, summed-area bias −9.0 %; clean ownership (n = 178) 7.8 %, bias −1.9 %; re-judged hard ownership cases (n = 40) 31 %, bias −42 % (one roof spans several pand) |
| area, aggregated | previous area model (p ≥ 0.8), 5-fold CV, n = 624, bootstrap groups of N PV buildings | 90 % interval ±36 % (N = 10), ±23 % (30), ±13 % (100), ±8 % (300), converging to its systematic bias (−2.6 % on all, +3 % without the hard set) |
| municipal totals | CBS 85005NED rooftop capacity, 216 municipalities with a roof/field split (v1 presence-model areas) | log-log Pearson 0.983, Spearman 0.977; kWp per m² IQR 0.161-0.182 |
| postcode totals | Liander small-consumer feed-in 2026, 156,476 PC6 (v1) | Spearman 0.73 (PV buildings), 0.76 (PV area) |
| pitched orientation | 481 3DBAG planes vs AHN DSM plane fits | azimuth median Δ 0.1°, p90 1.4°; slope p5-p95 −1.3…+1.6° |
| flat orientation | 67 visually decided arrays; 726 arrays with lidar face fits | mount type 64/67 agree; single-facing facing 4° median error; tilt 1.2-1.3° median error after calibration |

The area numbers for the current area model come from 2 of 5 folds (the full 5-fold OOF exists only for
the previous area model: 14.2 % median error). The national totals of this edition (PV buildings, area,
kWp) are written to `metadata.json` / `summary.json` when the run completes.

## Known limitations

- **Date**: imagery from the spring 2026 flight; panels installed later are missing. AHN is older still:
  5-6 % of flat-roof PV area is newer than its AHN flight (13.5 % on 2023 sheets) and gets a prior
  orientation.
- **Ownership**: panels are assigned per BAG pand. When one physical roof is split over several pand,
  or an extension / carport is not in BAG, PV can land on the neighbour or nowhere (then it may be
  attached within 1.5 m). Use roof units for aggregation in dense blocks.
- **Lean**: the orthomosaic is not a true ortho; ownership uses a modelled camera choice that was wrong
  for 4 % of 855 buildings with a known source frame (more often between flight strips).
- **Missed arrays**: small (median ~4 m²), low-contrast arrays are sometimes missed entirely
  (6.5 % of drawn arrays, 2.8 % of area for the previous area model; more for the current one).
- **False positives**: dark flat dormer roofs, skylight strips, roof windows, parapet shadows;
  solar-thermal collectors are often detected as PV.
- **Greenhouses / glass roofs** were only checked visually (large detections looked correctly
  delineated); they are not represented in the expert evaluation sets.
- **Capacity**: one national kWp/m² factor; municipal ratios vary by ±15 %; very recent high-efficiency
  modules and wide row spacing on flat roofs are not modelled per installation.
- **Yield**: typical meteorological year, no shading, no inverter clipping; p99 values are per facet
  and not coincident across facets.
- **BAG-only buildings** (not in 3DBAG) use their footprint at ground + 3 m; their slope correction and
  orientation are unknown.

## Personal data

The dataset links rooftop PV to BAG building ids and positions. BAG and the imagery are public, but
for single-family houses a per-building PV flag is information about a household. Whether the
per-building table is published as is, or only aggregated (roof units, postcodes), is a release
decision (RELEASE_CHECKLIST.md). The label release contains no names, addresses or reviewer comments.
