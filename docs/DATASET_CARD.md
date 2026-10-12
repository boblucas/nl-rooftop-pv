# Dataset card: Dutch PV 2026 (nlpv): rooftop, ground and history

## Summary

Per BAG building (pand) in the Netherlands: rooftop PV presence, panel area, panel groups with
orientation and tilt, estimated installed capacity and expected yield, derived from the 2026 8 cm
aerial orthomosaic and public building / height data. Reference moment: the 2026 spring flight
(imagery), BAG extract of 8 September 2026, 3DBAG v20250903, AHN5 (2023-2024) / AHN6 (2025),
capacity calibrated to CBS end-2025. CRS: RD New (EPSG:28992). Producer: see RELEASE_CHECKLIST.md
(to be filled in). Version: 2026.1 (pending).

Two companion tables extend it beyond roofs and back in time: `ground_installations_2026.parquet`
(ground-mounted and other PV outside BAG buildings, one row per installation) and
`pv_history_2021_2026.parquet` (every 2026 installation, roofs and ground, with its presence in the
2021-2025 spring flights). They come from a second segmenter (one model for roofs and ground) and do not
change the per-building rooftop numbers.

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

### `ground_installations_2026.parquet` (one row per ground / non-BAG installation; 255,583 rows)

PV (p >= 0.5 of the ground model) outside the building union, grouped by closing gaps < 3 m. The building
union is every BAG footprint plus its 3DBAG roof planes displaced for all three candidate cameras, dilated
0.5 m: PV inside it is rooftop PV (in `buildings.parquet`). One installation can cross the union (an array
on a carport touching a house): its on-union part is reported but not counted here.

| column | type | unit | meaning |
|---|---|---|---|
| tile, inst | string, int | | 1 km tile (`x_y` lower-left, RD) and component id in it; joins to `pv_history_2021_2026` |
| x, y | float | m (RD) | PV centroid (off-union part) |
| area_m2 | float | m² | projected PV area outside the building union |
| area_on_union_m2 | float | m² | projected PV area of the same installation on the union (rooftop PV, not counted here) |
| p_mean | float | 0-1 | mean probability of the off-union PV |
| dist_building_m | float | m | distance from the centroid to the building union within the same 1 km tile (0.64 m grid); NaN when the tile has no building (2,421 rows) |
| n_parts | int | | separate polygons of the installation |
| polygon | string | WKT (RD) | off-union PV outline, simplified 0.1 m |
| site_id | string | | the installation across tile borders: `tile_inst` of its largest piece (pieces within 3 m of each other in neighbouring tiles share it) |
| site_area_m2, site_n_tiles | float, int | m², | off-union area and number of tiles of the site |
| kwp | float | kWp | estimated installed capacity: area_m2 x 0.152 kWp/m² (`ground_installations_2026_capacity.json`) |

Rows are per 1 km tile; `site_id` joins pieces of an installation that crosses a tile border (2,742 sites
span several tiles; 252,567 sites in total). Size classes: 143 k rows of
1-10 m² (0.6 km² in total), 97 k of 10-100 m², 11 k of 100-1,000 m², 2.6 k of 0.1-1 ha, 1.2 k over 1 ha
(32 km²). Total 47.4 km² projected.

**Capacity.** kWp = projected PV area x one national factor, calibrated like the rooftop factor: CBS
85005NED "large installations on field" at the end of 2025 (6.22 GWp, 1,018 installations) divided by the
area of all sites >= 1,000 m² (40.9 km²): 0.152 kWp per m² of module footprint seen from above (the masks
follow the rows; gaps between rows are not counted). That is what module density and tilt predict
(east-west parks ~0.14, south-facing ~0.17). Total 7.20 GWp: sites >= 1 ha 5.20, 0.1-1 ha 1.03,
100-1,000 m² 0.49, 10-100 m² 0.40, < 10 m² 0.09 GWp. The same factor is applied to small installations,
which CBS counts (if at all) among small installations without a roof/field split.

### `pv_history_2021_2026.parquet` (one row per 2026 PV installation, roofs and ground; 2,745,607 rows)

The ground model's 2026 PV (roofs and ground), grouped by closing gaps < 3 m, >= 1 m², and its presence in
the spring flights of 2021-2025 (8 cm orthomosaics), matched by shape.

| column | type | unit | meaning |
|---|---|---|---|
| tile, inst | string, int | | as in `ground_installations_2026` (same grouping) |
| x, y | float | m (RD) | centre of the installation's bounding box |
| m2_2026 | float | m² | projected PV area in 2026 (whole installation, roofs included) |
| p2021 … p2025 | float | 1 / 0 / NaN | present in that year's flight (shape match); NaN = no imagery there |
| ground_area_m2 | float | m² | off-union area when the installation is in `ground_installations_2026`, else NaN |
| kind | string | | `ground` when >= half of its PV is off the building union, else `roof` |
| first_seen | int | year | earliest year from which it is present in every later year with imagery, one missing year allowed; 2021 means "2021 or earlier"; 2026 = only in 2026 |
| flicker | bool | | present, absent, present again within 2021-2025 (an older-year miss, rarely a real gap) |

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

Ground-PV windows (`ground_*.parquet`, 19 MB, label version 2026.10-ground-v14; same columns, `kind` = `ground`):

| source_round | windows (present) | size | how the masks were made |
|---|---|---|---|
| ground_g1 | 200 (166) | 48 m | candidates around parks, SDE++ fields, open land and hard negatives; SAM3 + per-window OpenCV recipes (row-frame fits, module-grid rows), corrected over three review rounds until the author approved every window. "Full negatives": everything off the building union is not-PV except a 1 px band around PV and model-detected PV outside the labelled rows' envelope (unlabelled parts of a park stay unknown) |
| ground_g3_agent | 247 (91) | 68 m | an AI agent ran the same toolkit on garden / hard-negative / special / random windows; the published ground model was trained on these proposals |
| ground_g3_reviewed | 246 (96) | 68 m | the same windows after the author's review (46 corrected, 1 dropped as unsure) |
| ground_test | 200 (62) | 68 m | held-out test set (parks 60, SDE++ 20, near buildings 80, open land 40): agent masks reviewed and corrected by the author; never used for training (`nlpv labels build` skips it) |

Window candidates came partly from OpenStreetMap solar plants and the geocoded SDE++ subsidy register;
neither is used as a label. All windows rasterise back bit-exactly to the research training rasters
(images re-read bit-exactly from the 2026 tiles).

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
the previous area model: 14.2 % median error).

National totals of the 2026 rooftop edition (`metadata.json`): 3,088,881 BAG pand with PV, 23.2 GWp
(calibrated to the CBS end-2025 rooftop capacity: 0.1805 kWp per m² of panel area), 21.6 TWh/yr expected
(mean 929 kWh/kWp); 52 % of kWp on pitched roof planes, 47 % on flat roofs (25 % resolved in AHN, 18 % prior,
3 % sibling), 1 % unknown.

### Ground PV and history

| what | evaluation set | result |
|---|---|---|
| ground installations | held-out test set: 200 windows of 68 m (parks 60, SDE++ register 20, near buildings 80, open land 40), agent masks reviewed and corrected by the author, never trained on; installation semantics | all: recall 0.984 [0.94-1.00], precision 0.992 [0.96-1.00], F1 0.988 (125 installations, 1 false); parks: 120 of 120, 0 false, median area error 3.1 %, bias +3.0 %; near buildings: only 5 installations (recall 0.60) |
| ground windows | the same 200 windows, PV >= 2 m² vs verdict | 60 TP, 0 FP, 2 FN (window F1 0.984) |
| small ground detections | visual review by an AI agent of 100 'first seen 2026' detections (80 random + 20 ground) | of 38 'ground' cases 29 false (water, shadows, stored goods, glass, vehicles), none a new field; below 5 m² 20 of 28 random cases false |
| history matching | visual review by an AI agent of 100 'present 2024, absent 2025, present 2026' cases | before shape matching ~59 % were the same array displaced by lean; shape matching recovers 53 of the 78 cases with PV in 2025 (the rest: no 2025 detection at all) and calls 0 of 78 truly absent cases present |
| ground capacity, municipalities | sites >= 1,000 m² x 0.152 kWp/m² vs CBS field capacity end 2025, 104 municipalities where CBS publishes it | log-log Pearson 0.919, Spearman 0.847; kWp/m² median 0.166, IQR 0.126-0.192 |
| ground capacity, over time | the 2026 factor on the field area present in each earlier spring flight vs CBS field capacity at the end of the year before | 2021: 2.22 vs 2.10, 2022: 3.24 vs 3.00, 2023: 4.02 vs 3.93, 2024: 5.14 vs 4.93, 2025: 5.71 vs 5.83 GWp (within 8 %; the factor was fitted on 2026 only) |
| history | national | present in 2021 / 2022 / 2023 / 2024 / 2025: 42.3 / 51.6 / 68.4 / 83.4 / 87.2 % by count, 45.1 / 57.2 / 72.6 / 87.1 / 91.8 % by area; first seen 2026: 9.1 % by count (an estimated ~40 % of these false), 6.6 % by area; flicker 6.6 % |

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
- **Ground PV, small installations**: the test set establishes the large installations (parks); it has
  only 5 small installations near buildings. In a visual review most detections under ~5 m² outside the
  building union were false (water, shadows, stored goods, greenhouse and conservatory glass, vehicles).
  Many 'ground' rows of 1-10 m² are PV on sheds, carports and annexes missing from BAG, or not PV at all.
  Floating PV and PV on boats are included when visible; mobile objects (a boat) can appear.
- **Ground PV, delineation**: rows are per 1 km tile (`site_id` joins the pieces); rows of a park more than
  3 m apart are separate installations. Areas are projected (top view), not panel area.
- **Ground capacity**: one national factor; per municipality the ratio to CBS varies (IQR 0.126-0.192
  kWp/m²: module generation, east-west vs south rows). The calibration uses sites >= 1,000 m²; counting
  sites from 100 m² would give 0.141, only those >= 1 ha 0.182. Imagery is from spring 2026 and CBS from
  the end of 2025 (as for the rooftop factor). Capacity of false detections is included: about 0.5 GWp sits
  in installations under 100 m², many of them not PV.
- **History**: presence is the model's call on each year's image. 2021-2025 are native 8 cm and softer
  than 2026 (5 cm read at 8 cm): dark panels in shade, sun glare (panels white or pink), small shed arrays
  and parts of large arrays are missed more often there, so older presence is slightly under-counted. One
  missing year between present years is bridged in `first_seen`; real one-year gaps (renovations) exist
  but are rare. Steady false positives (a skylight detected every year) look like old installations.
  Lean between flights is handled by shape matching up to 10 m (shifts over 6 m need a closer match);
  very tall buildings can shift more.

## Personal data

The dataset links rooftop PV to BAG building ids and positions. BAG and the imagery are public, but
for single-family houses a per-building PV flag is information about a household. Whether the
per-building table is published as is, or only aggregated (roof units, postcodes), is a release
decision (RELEASE_CHECKLIST.md). The history table adds the year a building's PV first appears, which is
information of the same kind. The label release contains no names, addresses or reviewer comments.
