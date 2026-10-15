# Release assets

Large files are not in git. They are attached to GitHub releases of this (private) repository, each with a
`SHA256SUMS` file: `data-2026.1` (the dataset, section 4), `labels-2026.10` (sections 1), `models-2026.10`
(sections 2-3). A public host (Zenodo with a DOI, Hugging Face) is still a release decision
(RELEASE_CHECKLIST.md). After
downloading, put them where the config expects them (`labels.dir`, `models.*`, `yield_table`) or point
an overlay config at them, and verify with `sha256sum -c`.

## 1. Labels (`labels/`, 67 MB) — label version 2026.10-v10

| file | bytes | sha256 |
|---|---:|---|
| samples.parquet | 527,924 | e71cb0ee4612642beae8cb25e9dbed0aa89718b5109dc7355b0c320423d47c56 |
| label_polygons.parquet | 57,129,974 | eafb5e2a990fd4785f46109e3c2ddfe0acb89e09e5d79fe918870725e4dcba61 |
| target_regions.parquet | 6,017,724 | 9049fa5c22bae5500805f7c548a8c9c3c570fd75489e15857f2ecbf0e268e7d8 |
| area_truth.csv | 44,228 | 0f8830d67eaf200d353996f7e0fde91ec4c99d73c6af8c05fa842ddcdfd80c80 |
| expert_answers.parquet | 86,003 | f3a3c351e244592ae4df800abce309d77a344c604202298f736fdc0f77eb70e6 |
| external_chips.csv | 3,483,665 | 5e351f1b4b9c550be358086c57b05da2f3031a63bed9714a15f07d6f0143a03a |
| manifest.json | 1,547 | ccecec84ce620443377068c49d860c3423c642497e0b29a16faba440db1c4b32 |

Made with `tools/export_labels.py` from the 2026 research data (all 2,423 samples round-trip
bit-exactly). Schema: `src/nlpv/labels/schema.py` and docs/DATASET_CARD.md. No free-text comments.

Ground-PV windows (19 MB) — label version 2026.10-ground-v14, made with `tools/export_ground_labels.py`
(all 893 windows round-trip bit-exactly):

| file | bytes | sha256 |
|---|---:|---|
| ground_samples.parquet | 87,564 | 79d24da37eae9c5509081b831c17f8783694cd568eee1f4d295aff7d4d9781fa |
| ground_label_polygons.parquet | 15,922,146 | 0d95048ef3f5f3eb66dcc108dd6dccd12ea59fbd5a507dacdc94b8d6823025ac |
| ground_target_regions.parquet | 2,913,379 | 5fadcfee3439616dc16f7e3dc23e2fa3226ed5f6560de8e20d375902c481ac00 |
| ground_manifest.json | 1,050 | d45b88869d10bd19a84f8166ae858dc033d3a9e6c1e8104e79d709578eed8239 |

## 2. Model weights (`models/`, 1.1 GB)

| file | bytes | sha256 | what |
|---|---:|---|---|
| presence_final_v1.pt | 370,754,091 | 72bccd0b35117c095e5c55d72097f9b4e1fd9b7fd0871818085e93e206e7b252 | presence segmenter (EMA state dict, `smp.Unet` ConvNeXt-B) |
| area_final_v10.pt | 370,754,091 | 64e09a4fbcd395d4ac55a7fe1ee814b9607db30335854c3cf373dc3e3fe43da3 | area segmenter |
| presence_classifier.joblib | 1,123 | 090eeab48fcadcc728368c0180f4af1927babce94d81fb4f4b1e9509d36297b0 | logistic classifier + threshold 0.5335 (scikit-learn 1.9) |
| ground_final_v14.pt | 370,754,091 | 82f01c95f2958973bc07e8f1d30d418abe19c5aead04205a6e8eabf294be833e | ground segmenter (roofs + ground; recipe `ground`), used by the ground and history passes |

The weights are fine-tuned from the ImageNet-22k ConvNeXt-B checkpoint distributed through `timm`
(`convnext_base.fb_in22k_ft_in1k`); check its licence for redistribution (RELEASE_CHECKLIST.md).

## 3. Convenience table (`yield_table.parquet`, 2.3 MB)

sha256 951a26e7d7135dde120e9ad5269625da414f5dc8b7b389312bb5098c7eb29eb5. PVGIS-derived yield per
location / mount / azimuth / tilt; rebuild with `nlpv yield-table --build`.

## 4. The dataset (`dataset/`, 1.9 GB)

Rooftop edition 2026 (`national_artifact_v1/`, produced by the research pipeline: national area pass v3 →
merge → facets ∥ flat orientation → artifact), plus the ground installations and the history:

| file | bytes | sha256 |
|---|---:|---|
| national_artifact_v1/buildings.parquet | 597,616,702 | a7adec62afa668f78388e136e8ed8da873567b7a582263076caca7fa02f89f76 |
| national_artifact_v1/facets.parquet | 442,028,157 | 7731fdd4a796cb4fd76db3f2d1fd7f174e9ef40cd9fe76e951ee74d7530573dd |
| national_artifact_v1/units.parquet | 140,523,836 | 7ad383838eace8d8e9c304a9731635ff703edc5fbe347ddcedc75abae3cbbdaf |
| national_artifact_v1/metadata.json | 688 | b38f949c55302133c4c3049581b56ddf0ba4de7a79a9985faf2dcafa806bb66f |
| national_artifact_v1/national_pv.parquet | 585,213,404 | c2d9bf8196b94840d0ab0614045699069bf98fac7f5b4acfc0476ceae4ab66ee |
| ground_installations_2026.parquet | 82,129,420 | 0f6d9b791bc5692505512d04b9fc5ba1d3a1fe8059910ac7bd08b61853b5cd2c |
| ground_installations_2026_capacity.json | 1,214 | d4555c7dbc5a454a4bec68a75e29ebd5cd81dc281810bca70308931f68a7218c |
| pv_history_2021_2026.parquet | 39,956,948 | b07c56cd742f8db6dfd4ef2bc83ffcf528087b3ae2f7cd4e2ae905b30dad0b42 |

The dataset files (all but `national_pv.parquet`, an intermediate per-pand product) are attached to the
GitHub release `data-2026.1` with a `SHA256SUMS` file. The `metadata.json` there has the research input
paths removed (sha256 9c553126005733cc3b5c4976dfdd11da09e8a96b10c25684681ca268d5b62a86, 493 bytes); the staged
copy above still holds them. The ground and history
tables were produced by the research implementation of `nlpv.ground` / `nlpv.history` (verified identical
on sample tiles, docs/REPRODUCE.md §8); `dist_building_m` is NaN where a tile has no building (fixed
after the run: it was a float overflow value there).

## Staging location (author's machine)

The files above are staged in the author's release directory together with the round-trip check
reports (`check_all_labels.csv`, `check_human_samples.csv`, `check_external_chips.csv`).
