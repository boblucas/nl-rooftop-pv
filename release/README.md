# Release assets

Large files are not in git. They are staged outside the repository and must be uploaded to a host
chosen at release time (GitHub release, Zenodo, Hugging Face; see RELEASE_CHECKLIST.md). After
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

## 2. Model weights (`models/`, 742 MB)

| file | bytes | sha256 | what |
|---|---:|---|---|
| presence_final_v1.pt | 370,754,091 | 72bccd0b35117c095e5c55d72097f9b4e1fd9b7fd0871818085e93e206e7b252 | presence segmenter (EMA state dict, `smp.Unet` ConvNeXt-B) |
| area_final_v10.pt | 370,754,091 | 64e09a4fbcd395d4ac55a7fe1ee814b9607db30335854c3cf373dc3e3fe43da3 | area segmenter |
| presence_classifier.joblib | 1,123 | 090eeab48fcadcc728368c0180f4af1927babce94d81fb4f4b1e9509d36297b0 | logistic classifier + threshold 0.5335 (scikit-learn 1.9) |

The weights are fine-tuned from the ImageNet-22k ConvNeXt-B checkpoint distributed through `timm`
(`convnext_base.fb_in22k_ft_in1k`); check its licence for redistribution (RELEASE_CHECKLIST.md).

## 3. Convenience table (`yield_table.parquet`, 2.3 MB)

sha256 951a26e7d7135dde120e9ad5269625da414f5dc8b7b389312bb5098c7eb29eb5. PVGIS-derived yield per
location / mount / azimuth / tilt; rebuild with `nlpv yield-table --build`.

## 4. The dataset (`national_artifact_v1/`)

`facets.parquet`, `buildings.parquet`, `units.parquet`, `metadata.json`, plus the merged per-pand
product `national_pv.parquet`. These were still being produced by the research pipeline when this
repository was assembled (national area pass v3 → merge → facets ∥ flat orientation → artifact); copy
them into the release when complete and fill in sizes and checksums here. Expected size: a few hundred
MB to ~1 GB (11.1 M buildings, ~3 M with PV).

## Staging location (author's machine)

The files above are staged in the author's release directory together with the round-trip check
reports (`check_all_labels.csv`, `check_human_samples.csv`, `check_external_chips.csv`).
