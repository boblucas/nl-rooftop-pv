# Data sources, licences and attribution

All inputs are public. `nlpv download <source>` fetches each one from its original publisher; nothing
third-party is redistributed in this repository. URLs and versions are in `configs/<year>.yaml`.
Licences were checked on the publishers' pages in October 2026; re-check them before a release
(see RELEASE_CHECKLIST.md).

| source | publisher | used for | 2026 version / size | licence | attribution |
|---|---|---|---|---|---|
| Orthomosaic RGB "HRL", 8 cm, 1 km GeoTIFF tiles | Beeldmateriaal Nederland, via the basisdata.nl portal / PDOK | segmentation input, review images | flight spring 2026; 40,247 tiles, 1.98 TB | CC BY 4.0 | "Beeldmateriaal Nederland (beeldmateriaal.nl)" |
| Beeldmiddenoverzicht (exposure centres) | Beeldmateriaal Nederland | camera positions for relief displacement | 40 GeoPackages, 224,877 exposures, 40 MB | CC BY 4.0 (same dataroom) | as above |
| Luchtfoto WMS 2023/2024/2025 HR | Beeldmateriaal Nederland via PDOK | images of the 2023 expert samples; context layers in review queues | WMS `service.pdok.nl/hwh/luchtfotorgb/wms/v1_0` | CC BY 4.0 | as above |
| Orthomosaic RGB "HRL", 8 cm, 2021-2025 (1 km GeoTIFF tiles, indexes `BM_HRL<year>O_TIF.json`, 2025: `BM_HRL2025O_RGB_TIF.json`) | Beeldmateriaal Nederland, basisdata.nl portal | history: the ground model on earlier spring flights where 2026 has PV | ~40,800 tiles and 1.5-3.7 TB per year; only the needed 200 m blocks are read with HTTP range requests (~2 GB of index, no tiles stored) | CC BY 4.0 | as above |
| 3DBAG LoD2.2 (GeoPackage) | 3D geoinformation group TU Delft and 3DGI | roof planes (height, slope, azimuth), ground height, footprints | v20250903; 20 GB zip, 112 GB unzipped | CC BY 4.0 | "3DBAG by the 3D geoinformation research group (TU Delft) and 3DGI" |
| BAG national extract (LV BAG XML) | Kadaster, via PDOK | current pand (incl. buildings not yet in 3DBAG), VBO + postcodes for validation, roof units | extract of 8 Sep 2026; 3.7 GB zip | public domain (CC0) per PDOK | "Kadaster, Basisregistratie Adressen en Gebouwen (BAG)" |
| AHN5 / AHN6 DSM 0.5 m | Rijkswaterstaat / Het Waterschapshuis (AHN) | flat-roof rack geometry, tilt | AHN5 kaartbladen 2023-2024 (~150 GB for the sheets with flat PV), AHN6 1 km tiles 2025 (partial coverage, ~105 GB) | open data without restrictions (CC0 per PDOK) | "Actueel Hoogtebestand Nederland (AHN)" |
| AHN point clouds (LAZ) | AHN | optional: calibration of DSM tilt (5 files, 7.1 GB) | AHN5 2023/2024, AHN6 2025 | as above | as above |
| CBS StatLine 85005NED "Zonnestroom; vermogen bedrijven en woningen, regio" | Statistics Netherlands (CBS) | national kWp calibration; municipal validation | period 2025 (end of year) | CC BY 4.0 | "CBS StatLine" |
| CBS municipal boundaries (gebiedsindelingen, generalised) | CBS via PDOK | municipal validation; their union is the NL land mask of the ground pass (35,087.7 km²) | 2025 | CC BY 4.0 | "CBS / PDOK" |
| PVGIS typical meteorological year (hourly) | European Commission, Joint Research Centre | yield per orientation (16 locations) | PVGIS API via pvlib | free use with acknowledgement (EC reuse policy) | "PVGIS © European Union, 2001-2026" |
| Liander small-consumer consumption and feed-in per postcode range | Liander (network operator) | validation only (not redistributed) | reference date 1 Jan 2026 | Liander open-data terms (disclaimer on liander.nl) | "Liander open data" |

Used only to choose where to look when building the ground-PV label and test windows (no labels, no
model input, nothing redistributed): OpenStreetMap solar plants (`power=plant` + `plant:source=solar`;
ODbL, © OpenStreetMap contributors) and the RVO SDE++ register of subsidised field and floating systems
(July 2026, addresses geocoded to postcode centroids).

## Training data from third parties (downloaded from the original source, not redistributed)

| dataset | creator | licence | how it is used |
|---|---|---|---|
| "Dutch aerial imagery and building masks with photovoltaic and solar thermal panel annotations", DOI [10.24416/UU01-NRFYSC](https://doi.org/10.24416/UU01-NRFYSC) | Rienk Fidder, Utrecht University (2024) | CC BY 4.0 (credit the author, state changes) | 48,429 16 m patches of 2023 PDOK imagery: PV-panel masks (solar-thermal treated as not PV), tag-only negatives (all not PV), tag-only positives (multiple-instance only); resampled to 8 cm |
| "Annotated High-Resolution Aerial Imagery of the Dutch Landscape for Solar Panel Detection and Segmentation", DOI [10.5281/zenodo.14860030](https://zenodo.org/records/14860030) | University of Groningen (Campus Fryslân / Emmen) | CC BY 4.0 | 5,224 30 m chips of a 2023 7.5 cm true ortho with panel masks; resampled to 8 cm |

CC BY 4.0 would allow redistributing these, but the repository downloads them from the original
source instead: that keeps the attribution with the publisher and avoids shipping 0.6 + 2.2 GB of
archives. The release contains only `external_chips.csv` (which chips were used, in which order).
`nlpv labels external` rebuilds the training arrays; on a random sample of 120 chips the rebuilt
images and labels are bit-identical to the ones used for the 2026 models
(`labels/check.py:check_external`).

Notes:
- Utrecht file names are the **lower-left** RD corner of a patch (the dataset README says top-left;
  the supplied BAG masks disprove that). Tag XML dimensions (320) are stale; images are 224 px.
- Some published Utrecht test patches lie close to training patches; spatial exclusion is applied
  around held-out expert samples during CV (seg/data.py).

## Expert labels (this project)

Presence answers and panel outlines by the project's expert annotator (September-October 2026), on the
2026 orthomosaic, the 2023 PDOK HR mosaic (around the Utrecht patches) and, for 132 hard cases, on
source-photo true orthos. Exported to `labels/*.parquet` (see DATASET_CARD.md#labels). Whether and under
which licence these are published is a release decision (RELEASE_CHECKLIST.md).

## Ground-PV labels (this project)

The ground windows (`labels/ground_*.parquet`) were made with tooling rather than drawn by hand: SAM 3
(Meta, "solar panel" text prompt, local weights) proposed masks, and per-window OpenCV recipes (row-frame
fits, module-grid rows, notch filling) cleaned them. The author reviewed every g1 window over three rounds
and the 200 test windows; 247 g3 windows were made by an AI agent with the same toolkit and later
reviewed by the author (both versions are released). Only PDOK imagery (2026 RGB, 2026 CIR for the
test-set review) was used.

## Attribution text (suggested)

> Contains data from Beeldmateriaal Nederland (beeldmateriaal.nl, CC BY 4.0), 3DBAG by the 3D
> geoinformation research group (TU Delft) and 3DGI (CC BY 4.0), Kadaster BAG (via PDOK), AHN, CBS
> StatLine (CC BY 4.0) and PVGIS © European Union 2001-2026. Models were trained with data from
> R. Fidder / Utrecht University (DOI 10.24416/UU01-NRFYSC, CC BY 4.0) and the University of
> Groningen (DOI 10.5281/zenodo.14860030, CC BY 4.0).

Only the public sources above enter the models and outputs; OpenStreetMap and the SDE++ register only
steered where label windows were placed. The review app in this repository shows
only PDOK imagery.
