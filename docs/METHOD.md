# Method

This document describes how the 2026 dataset was made and why. Numbers are from the research notes
of 2-12 October 2026. "CV" always means spatial 5-fold cross-validation over 2 km blocks
(`evaluate/folds.py`): a building is scored only by models that never saw anything in its block, and
third-party Utrecht chips within 60 m of held-out buildings are removed from training.

```
orthomosaic tiles ──► segmenter (presence model) ──► owned-PV features ──► logistic classifier ──► pv, p_pv
        │         └─► segmenter (area model) ──────► owned PV area (slope-corrected) ──────────────┐
cameras ─┤                                                                                         ▼
3DBAG ───┴─► roof planes displaced by relief, lean-selected camera ─────────────────────────► merge (+ BAG-only, roof units)
                                                                                                  │
3DBAG planes ──► facets per roof plane (pitched: azimuth/slope) ◄─────────────────────────────────┤
AHN DSM ───────► flat-roof arrays: east-west / single-facing, facing, tilt ◄──────────────────────┘
PVGIS ─────────► yield per orientation;  CBS ──► one kWp/m² factor  ──►  facets / buildings / units

orthomosaic tiles ──► ground segmenter, every window on NL land ──► PV off the building union ──► ground installations
2021-2025 tiles ────► ground segmenter where 2026 has PV ──► shape matching across lean ──► history per installation
```

## 1. Inputs and geometry

- **Imagery**: the 2026 Beeldmateriaal "HRL" RGB orthomosaic, 8 cm, 40,247 tiles of 1 km. It is a
  terrain (DTM) orthomosaic, not a true ortho: a roof at height h appears displaced away from the
  nadir point of the source exposure by `D = h / (Z_cam − z_roof) · (R − C)`. A 7 m roof 600 m from
  the camera moves about 2.5 m, so raw BAG footprints often cover the neighbour's roof.
- **Cameras**: the exposure centres of the same flight ("beeldmiddenoverzicht", 224,877 exposures in
  40 blocks). Which exposure contributed a mosaic pixel is not published.
- **Roofs**: 3DBAG LoD2.2 roof planes (v20250903) with median height, slope (`b3_hellingshoek`) and
  azimuth (`b3_azimut`). BAG pand that are missing from 3DBAG (new buildings; 574,031 in the
  8 Sep 2026 extract) enter as footprints at ground + 3 m.

## 2. Ownership: which roof owns a PV pixel (`parallax.py`, `ownership.py`)

Each roof plane is translated by the relief displacement of its centroid at its median height, for
one camera per building; planes are drawn in order of height so higher roofs occlude lower ones.
Candidate cameras per building: c0 = nearest exposure, c1 = nearest exposure on the other side of the
flight-strip axis, c2 = next exposure on c0's strip. Buildings midway between strips are often taken
from the adjacent strip, whose lean is roughly opposite.

**Lean selection**: for c0 and c1, the gradient magnitude of the image along all displaced roof
outlines is averaged in a ±40 m neighbourhood; the camera with the better-aligned outlines wins. On
855 buildings whose true source frame was known, this picks the right camera 96.0 % of the time
(nearest-only: 93.6 %; for buildings > 450 m from the camera 92.7 % vs 83.2 %). The expert's own drawn
panels confirm it: 91.2 % of drawn PV lies inside the lean-corrected roof against 79.6 % inside the raw
footprint. A finer per-building shift search (roof-edge alignment) did not improve on this: PV array
edges dominate the edge signal. What remains is mostly a matter of BAG semantics (one roof split over
several pand, sheds and carports missing from BAG), not geometry.

PV components lying mostly on unowned surface (annexes without a BAG record) are attached to the
nearest roof within 1.5 m (3 and 5 m were tested: no gain).

## 3. Segmentation (`seg/`)

UNet with a ConvNeXt-B encoder (ImageNet-22k, `segmentation_models_pytorch` + `timm`), one output
channel, 8 cm input. Training: 384 px crops, batch 16, 10,000 steps, AdamW (encoder lr 1e-4, decoder
2e-4, 500-step warm-up, cosine decay), bf16, gradient clip 1, EMA of the weights (0.999) saved as the
model. Loss = BCE (positive weight 3) + 0.5 x soft dice over known pixels + 0.2 x MIL loss for
presence-only positives (the top-16 logits inside the target roof must be PV). Augmentation: D4
rotations/flips, hue/saturation, brightness/contrast, per-channel gain, gamma.

Training data is a mixture (sampling weights human / Utrecht / Emmen [/ pseudo]):

- expert scenes (2,423 windows of 64 m around a target building, labels below);
- Utrecht University patches (16 m, 2023 imagery; dense PV masks, tag-only negatives, tag-only
  positives as MIL), 4 chips per canvas;
- Emmen / Groningen chips (30 m, 2023 true ortho, dense masks);
- for the presence model only: pseudo-labelled crops from tiles far from all expert samples.

Inference on 1 km tiles (+48 m margin) runs 1024 px windows with 64 px overlap, only where a building
lies within ~4 m (`national.py`); throughput ~2,000-2,300 non-empty tiles per hour on one RTX 4090,
limited by CPU (decoding and ownership), not by the GPU.

Tried and dropped (no gain on CV, or worse): ConvNeXt-L, EfficientNet-B5, UPerNet, SegFormer-B5,
DINOv3 ViT-L with a CNN stem, 1.5x input scaling (helps small arrays a bit, 2.25x compute, not
significant overall), ensembles of 3 models (correlated errors), a second-stage presence CNN,
gradient boosting instead of logistic regression, positive weight 1, Lovász loss, further
self-training rounds.

## 4. Labels (`labels/`, release `labels/*.parquet`)

**Expert labels.** Presence answers and drawn panel outlines by the project's expert annotator:
1,353 buildings on 2026 imagery (incl. 750 from a national random sample of address buildings),
582 on 2023 imagery around Utrecht, and 488 from two blind national review rounds (random address
buildings plus hard strata: uncertain, small PV, camera disagreement). Conventions:
- the building is judged on its **lean-corrected roof** (the expert mentally re-projects the raw
  outline; review queues therefore show the projected outline);
- panels or roofs **under construction** are absent;
- solar-thermal collectors are not PV, but detecting them is tolerated;
- drawn outlines are complete arrays, whoever owns them (reviewers often draw the neighbour's panels
  to explain an "absent").

A blind re-check of 101 buildings (all 61 model/label disagreements plus 40 random agreements) found
43 % of the disagreements to be label errors and 1 of 40 agreements (2.5 %). 132 hard ownership cases
were re-judged on source-photo true orthos (roofs at their real position, exact outlines); their
owned area replaced the old truth for 109 area-truth rows (new/old median 0.82, 62 changed by > 20 %)
and 10 presence labels flipped.

**Label rasters** (0 = not PV, 1 = PV, 255 = unknown):
- drawn PV = 1;
- ground further than 1.5 m from every footprint and every displaced roof plane = 0;
- absent buildings: the projected roof (eroded 0.5 m) = 0, except near anything drawn;
- presence-only positives: unknown, with a MIL region;
- **edge rings** (data "v10"): unknown pixels 1-3 px around drawn arrays inside the projected roof
  (+0.5 m) = 0.

Third-party labels are rebuilt from the original downloads (`labels/external.py`); only the list
of chips used is released.

### Lesson 1: the image-domain gap
The first expert crops had been resampled from their original exports, while national inference,
the national review samples and the pseudo-labels read the mosaic tiles directly (mean difference
2.5-8 grey levels). The mosaic-domain samples carried no negatives near PV, so models learned
"mosaic encoding means no edge penalty" and bled PV beyond the panels exactly on the national imagery:
per-building area error rose from 16.7 % to 28.7 % as such samples were added. Re-reading every
expert window from the mosaic tiles (labels unchanged, grids aligned) restored 16.6 %. All training
images are now read the same way as at inference (`labels/build.py`).

### Lesson 2: edge negatives
Even then, predictions had a one-sided ~0.9 px outward rim: pixels just outside drawn arrays were
"unknown" in most labels, and positive weighting + dice push outward. Marking a 1-3 px ring around
drawn arrays as not-PV (inside the projected roof only, so neighbouring arrays are never negative)
cut the median per-building area error from 16.6 % to 10.0 % (folds 0-1, paired difference significant)
and centred the signed error (median −0.2 %). A 2-3 px ring (leaving the mixed edge pixel unknown)
was worse (12.3 %).

### Lesson 3: pseudo-labels help presence, hurt area
Self-training on teacher-labelled crops (p ≥ 0.9 → PV, p ≤ 0.05 → not PV, 4 px unknown ring) raised
presence AP slightly but worsened area (the unknown ring leaves gaps between arrays unsupervised,
masks merge across them). Hence two models (section 5).

## 5. Two models: presence and area

- **Presence model** (`presence_final_v1.pt`): data "v5" (local2026 + human2023, with the original
  resampled expert crops) + 8,000 + 22,462 pseudo-labelled crops (two teacher rounds), weights
  0.35 / 0.20 / 0.10 / 0.35, positive weight 3. Teacher 0: FIT split, data "v2"; teacher 1: v5 + the
  first pseudo set.
- **Area model** (`area_final_v10.pt`): all 2,423 expert samples with mosaic-read images and edge rings,
  no pseudo-labels, weights 0.45 / 0.40 / 0.15, positive weight 3; area at p ≥ 0.5.

**Presence classifier** (`presence/classifier.py`): logistic regression (C = 0.5) on 26 per-building
features from the presence model: owned PV area at p ≥ .3 / .5 / .8 and soft area under the
lean-selected camera and each candidate camera and the raw footprint, largest component, component
majority and share, attached annex PV, edge fraction, max probability, roof area, footprint, height,
camera distance, number of planes, lean score difference (log-scaled areas). Fitted on out-of-fold
features of 1,594 expert buildings (v6 labels); threshold 0.534 maximises the pooled out-of-fold F1.
It is slightly better than the rule "≥ 1 m² owned PV" (F1 0.953 vs 0.948 in the first CV round).

*Option, not validated:* using one model (the area model) for both, with the classifier re-fitted on
its out-of-fold features, would halve national GPU time and remove the image-domain gap from the
presence path. It was not evaluated; the published presence numbers are for the two-model setup.

## 6. National pass, merge, roof units

Per tile: segmentation, owner maps for c0/c1/c2 and the lean-selected map, per-BAG features for every
building whose footprint centroid lies in the tile, and a probability PNG. Physical (in-plane) area
multiplies each PV pixel by 1/cos(slope) of the plane it lies on (slope clipped to 10-60°; flat roofs
count as 10° for tilted racks). `merge.py` takes presence from the presence pass and area from the
area pass (fallback to the presence model's area when the area model finds < 1 m² on a PV building);
pand missing from the presence pass (newer BAG) get presence by the rule owned + attached ≥ 1 m².
Roof units are connected groups of pand whose footprints are within 0.2 m (5.75 M units for 11.3 M
pand) — useful for aggregation; per-pand values stay primary.

## 7. Orientation

**Pitched roofs** (`orientation/facets.py`): each building's owned PV is split over the 3DBAG plane it
lies on; panels are assumed flush: azimuth = `b3_azimut` (verified on 481 planes against the AHN DSM:
downslope facing, clockwise from north, median difference 0.1°), tilt = `b3_hellingshoek`.

**Flat roofs** (`orientation/flat.py`, planes < 6°; 48 % of national PV area): PV pixels are moved back
to true position, binned onto the 0.5 m AHN grid (cells ≥ 75 % covered and ≥ 1 m inside the plane),
and compared with the plain roof around them. The de-trended DSM gives the facing axis (axial mean of
gradient directions); per 12 x 12 m patch a periodogram along that axis gives the row period, and the
phase-folded profile's asymmetry separates symmetric east-west tents from sawtooth single-facing rows
(and gives their facing). Periods < 2 m cannot hold an east-west pair and are single-facing. Smooth
surfaces at roof level are `absent_in_ahn` (panels newer than the AHN flight: 13.5 % of flat area on
2023 sheets, 0.9 % on AHN6 2025). Results on a 60-tile sample (2.4 % of flat PV area): east-west 41.5 %,
single-facing 30.8 %, unresolved 21.3 %, absent 6.3 %; visual check 64/67 agree, single-facing facing
error 4° median; arrays < ~20 m² (3.3 % of flat area) cannot be resolved.

**Tilt calibration against lidar points** (`orientation/laz_calibration.py`): per-face plane fits on raw
AHN points for 726 arrays in five LAZ files (AHN5 2023, AHN5 2024, three AHN6 2025 tiles) showed the
0.5 m DSM under-reads tilt by an offset, not a per-year factor:
`true = 3.75 + 0.81 · DSM` (east-west), `true = 6.32 + 0.888 · DSM` (single-facing), leave-one-file-out
median error 1.2-1.3°. `fit_tilt_calibration` reproduces these coefficients from the evaluation table.
A national LAZ pass would resolve more 10-20 m² arrays but mostly confirm the fallback; not done.

**Fallbacks** (`artifact.py`) for unresolved, absent or tiny flat arrays: the building's largest
resolved array; else rows parallel to the footprint's long axis with an area-dependent east-west share
(≤ 50 m²: 15 %, 50-300: 35 %, 300-1000: 54 %, > 1000: 78 %) and tilt priors 11° (east-west) / 14°
(single-facing). Buildings with PV but no facet information get one facet with orientation "unknown".

## 8. Capacity and yield

Panel area = projected area / cos(tilt). **kWp** = panel area x one national factor chosen so that the
national total equals CBS 85005NED rooftop capacity for NL01 at the end of the year before the flight
(small installations ≤ 15 kWp + large installations on roofs; 23.2 GWp for end 2025). Detected area
per municipality correlates with CBS rooftop capacity at Pearson 0.983 (log-log) with an IQR of
0.161-0.182 kWp/m² of projected area, so one national factor is reasonable; local deviations of ~±15 %
remain (module efficiency, row spacing, data vintage).

**Yield** (`yield_table.py`): PVGIS typical meteorological years at 16 Dutch locations; for each mount
(flush on a roof: SAPM close-mount glass-glass; open rack on a flat roof: SAPM open-rack) x azimuth
0-355° (5°) x tilt 0-70° (2.5°): Hay-Davies plane-of-array irradiance, SAPM cell temperature,
−0.37 %/K, 14 % system losses. Stored: annual POA, kWh/kWp, p99 and maximum hourly kW/kWp, mean summer
peak hour. Lookup: inverse-distance weights over the 3 nearest locations, bilinear in azimuth and tilt.
De Bilt: south 35° flush 983 kWh/kWp; east/west 10° racks 892/904; north 45° 535. The spread between
locations (935-1,087 kWh/kWp for south 35°) partly reflects TMY year sampling.

## 9. Validation outside the labels

- Liander small-consumer feed-in per postcode (PC6, 2026): Spearman 0.73 (PV buildings) and 0.76
  (PV area) over 156,476 PC6; 128.6 kWh feed-in per detected m², ~3.2 MWh per detected PV building.
  On a 60-tile pilot of the full artifact, kWp and kWh correlate better than area (Pearson 0.765 →
  0.795 / 0.790).
- SDE subsidy register (16,154 realised rooftop projects, ≤ 2025): PV detected on the addressed pand
  for 82.7 %; most misses are panels on another building of the same site or buildings missing from
  both 3DBAG and the older BAG extract (hence the BAG-only footprints).

## 10. Ground PV (`ground/`)

**Scope.** Ground PV = PV outside the building union: every BAG footprint (3DBAG, plus BAG-only
footprints at ground + 4 m) together with its roof planes displaced for all three candidate cameras,
dilated 0.5 m. Taking all three cameras, not the chosen one, makes the union generous: leaning roof PV
never leaks into the ground product; the price is that ground PV right next to a building can be hidden.
For the end use (generation behind a cable) that split is what matters: rooftop PV is counted per
building, everything else here.

**Model.** One segmenter for roofs and ground: the area recipe trained on the rooftop samples plus 447
ground windows (`ground_g1` 200, `ground_g3_agent` 247). The rooftop models were trained near buildings
only and fired on row shadows, water and field edges when run everywhere.

**Labels.** Field masks are hard to draw: parks have hundreds of rows with gaps that are not PV. The g1
windows were made with SAM 3 proposals cleaned by per-window OpenCV recipes (row frames fitted to the
dominant edge angle, module-grid rows from frame lines, notch filling, border-aware ends), reviewed by the
author over three rounds until all 200 were approved. Lessons:
- *Full negatives.* With not-PV only near the labelled PV, the model learned row shadows as PV. Making
  everything off the building union not-PV fixed that, but wrongly taught unlabelled rows of a partly
  labelled park as not-PV (two parks of the test set were then missed). The final rule keeps PV that the
  previous model detects outside the labelled rows' envelope (closing 2.5 m) unknown.
- *Agent-made labels.* An AI agent running the same toolkit produced the test-set masks; after the author's
  corrections they agreed with the final truth at 99.9 % pixel IoU; its 247 g3 windows were trained on before review. The
  reviewed version (46 corrections) gave no better test score.

**National pass.** Every 1024 px window touching NL land and valid imagery: ~37,000 tiles, ~45 h with
`torch.compile` on an RTX 4090 capped at 200 W (compile: 1.6x; larger batches: nothing). A 20 cm coarse
pre-pass was tested and rejected: it saves only 35-50 % (a third of all windows lies within 30 m of a
building anyway) and missed ~40 % of the 2-10 m² arrays far from buildings (2-4 points of installation F1).

**Capacity** (`ground/capacity.py`). Pieces of an installation in neighbouring tiles within 3 m are one site.
kWp = projected area x one factor, CBS field capacity (end of the year before the flight) / area of sites
>= 1,000 m² = 0.152 kWp/m² in 2026. The masks follow the panel rows, so the factor is per m² of module
footprint, which module density and tilt put at 0.14-0.17. Two checks that were not used in the fit: per
municipality the detected field capacity follows CBS (log-log Pearson 0.92), and the same factor on the
field area detected in each earlier spring flight reproduces the CBS field capacity of the year before
within 8 % for 2021-2025, which also checks the history.

**Accuracy.** On the held-out test set (DATASET_CARD.md): parks 120/120 installations, no false
installations, 3.1 % median area error; installation F1 0.988 overall. The test set has 5 small
installations near buildings, so small-array accuracy is unmeasured; a visual review of national
detections found most ground detections under ~5 m² false (water, shadows, stored goods, glass,
vehicles). The history (section 11) gives a cheap prior: 63 % of ground detections of 1-10 m² appear only
in 2026, against 8-18 % for larger ones. It is a prior, not a filter: steady false positives (a skylight
every year) look old, and new arrays look like false ones.

## 11. History 2021-2025 (`history/`)

**Imagery.** Beeldmateriaal publishes the 8 cm orthomosaic of every spring flight from 2021 as 1 km
GeoTIFF tiles (JPEG, 256 px internal tiles). They are read in place with HTTP range requests, only the
200 m blocks around 2026 PV (437,764 per year), ~0.2 s per block. The PDOK WMS was tried first and
rejected: it re-encodes (10-35 % less sharp) and the model called ~2x the PV area in a dense city tile.
2026 is native 5 cm (read at 8 cm with nearest resampling, like all training images); 2021-2025 are native
8 cm and visibly softer. On the 2026 tiles the history reader reproduces the national result exactly
(588 of 588 installations in a city tile).

**Matching.** Each flight leans buildings differently: roofs shift 1-10 m between years. The 2026
installation therefore cannot be compared pixel by pixel with an older year:
- zero-shift overlap (1.5 m tolerance) missed the lean cases: in a review of 100 'present 2024, absent
  2025, present 2026' cases, ~59 % were the 2025 model detecting the same array 2-7 m away;
- image registration (normalised cross-correlation of the 2026 roof around the installation, panels
  masked out) often locked onto other roofs: shadows differ between flights and terraced rows repeat;
- matching the detected PV shapes works: Dice of the installation's 2026 PV against the year's PV over
  shifts up to 10 m; the shift must point the way confident neighbours shift (nearby roofs lean the same
  way between two flights, magnitude ~ height); the year's PV pixels can explain only one 2026
  installation (claimed in order of match quality), so a new array cannot borrow the neighbour's old one;
  shifts over 6 m need Dice >= 0.7. Validated on two reviews (100 cases each): 53 of 78 lean cases
  recovered (the other 25: nothing detected in 2025), 0 of 78 truly absent cases called present.

**first_seen.** The earliest year from which an installation is present in every later year with
imagery, one missing year allowed (older-year misses: shade, glare turning panels white or pink, blur,
small shed arrays, fragments of large arrays). In the review real one-year gaps (a renovation) were
1 in 80.

## 12. Known limitations

See [DATASET_CARD.md](DATASET_CARD.md#known-limitations). The largest open issues are ownership
semantics (one roof split over several pand, unregistered annexes), small low-contrast arrays, the
image date, small ground detections (often false), and older-year misses in the history. A source-photo true-ortho line (roofs at their real position) was explored in the research
repository; it removes lean by construction but is not part of this pipeline.
