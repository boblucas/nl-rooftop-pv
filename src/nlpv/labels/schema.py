"""Schema of the vector label release (all geometry in RD New, EPSG:28992).

samples.parquet (GeoParquet, one row per expert training/evaluation sample; geometry = 8 cm window)
  sample_id            bag-<pand> (local2026), nat-/nat2-<pand> (national review rounds 1/2), UTPART23-<pand> (2023)
  pand_id              BAG pand identificatie (16 digits) of the target building
  kind                 local2026 | national2026 | human2023
  source_round         local2026 | human2023 | national_r1 | national_r2
  subset               train | val: the original FIT/DEV split (all models since spatial CV use every sample)
  verdict, truth       present / absent for the target building (expert judgement on the lean-corrected roof)
  dense                True: every PV pixel in the labelled area is drawn (masks usable for area / pixel loss)
  label_type           mask | presence_only (present, no outline: MIL over the target region) | absent
  minx..maxy, width_px, height_px, gsd_m   the 8 cm window
  image_source         ortho_2026_tiles (read from the 1 km tiles, bit-exact) | pdok_wms_2023 (2023_orthoHR WMS at
                       image_source_px over the window, bicubic to 8 cm; close but not bit-exact)
  label_position       mosaic_2026 | ortho_2023_hr: labels are where things appear in that orthomosaic (roofs lean)
  label_date           when the expert answer was given
  footprint_wkb        BAG footprint used as the target outline (for injecting buildings missing from 3DBAG)
  recheck_2026_10_02, trueortho_rejudged_2026_10_05, national_random_sample, stratum   provenance flags

label_polygons.parquet  sample_id, cls, geometry (MultiPolygon on 8 cm pixel edges)
  cls = pv                drawn PV pixels (whoever owns the roof)
        not_pv            known not-PV: inside absent / densely labelled target roofs, ground far from buildings
        not_pv_edge_ring  1-3 px ring around drawn arrays inside the lean-corrected roof (data "v10"; optional)
  Pixels covered by no polygon are unknown (ignored by the loss).
target_regions.parquet  sample_id, geometry: the target roof region (crop centre / MIL region)
area_truth.csv          per-building PV area truth (see evaluate/area.py)

Ground-PV windows (GROUND_LABEL_VERSION, tools/export_ground_labels.py), same columns, separate files:
ground_samples.parquet / ground_label_polygons.parquet / ground_target_regions.parquet / ground_manifest.json
  kind = ground, pand_id empty; source_round = ground_g1 | ground_g3_agent | ground_g3_reviewed | ground_test;
  cls = pv | not_pv (no edge ring); region = the window's PV (crop centre). ground_test has subset = test and is
  never built into a training directory (nlpv ground evaluate reads it). Recipes select ground rounds explicitly
  (`ground_rounds`); without it a recipe trains on the rooftop samples only, as the 2026 rooftop models did.
expert_answers.parquet  raw October 2026 review answers (verdict, drawn PV polygons, no comments)
external_chips.csv      Utrecht / Emmen chips used for training (rebuilt from the original downloads)
"""
from __future__ import annotations

LABEL_VERSION = "2026.10-v10"
CLASSES = ("pv", "not_pv", "not_pv_edge_ring")
POSITION_MOSAIC_2026 = "mosaic_2026"
POSITION_ORTHO_2023 = "ortho_2023_hr"
SOURCE_ROUND_DATES = {
    "local2026": "2026-09",        # expert presence + panel-mask campaigns on 2026 imagery (September 2026)
    "human2023": "2026-09",        # expert review of 2023 Utrecht-area patches (September 2026)
    "national_r1": "2026-10-03",   # blind national review, round 1
    "national_r2": "2026-10-04",   # blind national review, round 2
}
GROUND_LABEL_VERSION = "2026.10-ground-v14"
GROUND_ROUND_DATES = {
    "ground_g1": "2026-10-07",            # 200 windows, approved by the author after three review rounds
    "ground_g3_agent": "2026-10-07",      # 247 agent-labelled windows (the published ground model trained on these)
    "ground_g3_reviewed": "2026-10-08",   # the same windows after the author's review (46 corrected, 1 dropped)
    "ground_test": "2026-10-07",          # 200 held-out windows, author-reviewed agent masks
}
GROUND_FILES = ("ground_samples.parquet", "ground_label_polygons.parquet", "ground_target_regions.parquet", "ground_manifest.json")
FILES = ("samples.parquet", "label_polygons.parquet", "target_regions.parquet", "area_truth.csv",
         "expert_answers.parquet", "external_chips.csv", "manifest.json")
