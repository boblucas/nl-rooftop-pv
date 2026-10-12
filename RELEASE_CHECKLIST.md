# Release checklist

Nothing has been published. Before creating the GitHub repository and uploading assets, decide and
check the following. Items marked **decision** need the author; items marked **check** need a look.

## Licences

- [ ] **decision: code licence.** Recommendation: Apache-2.0 (permissive, explicit patent grant) or
      MIT. Replace the placeholder `LICENSE` and the `license` field in `pyproject.toml`.
- [ ] **decision: dataset licence.** Recommendation: CC BY 4.0. It matches the CC BY 4.0 inputs
      (Beeldmateriaal imagery, 3DBAG, CBS, the Utrecht and Emmen training data) and is compatible with
      the public-domain ones (BAG, AHN); it keeps the attribution chain explicit. Replace `LICENSE-DATA`.
- [ ] **decision: label licence** (if the labels are published): same as the dataset (CC BY 4.0) is
      simplest.
- [ ] **decision: model-weight licence.** The weights are fine-tuned from the ConvNeXt-B ImageNet-22k
      checkpoint distributed via `timm`; **check** the licence/terms of that checkpoint (and of
      ImageNet-22k) before attaching a licence to the derived weights. Credit the Utrecht and Emmen
      datasets (CC BY 4.0 requires attribution for adapted material) in the model card.
- [ ] **check** each upstream licence again on the publisher's page (docs/DATA.md was checked in Oct 2026
      for Beeldmateriaal (CC BY 4.0) and 3DBAG (CC BY 4.0); BAG, AHN, CBS, PVGIS and Liander are listed
      from their PDOK / publisher descriptions and should be re-read).
- [ ] **check** Liander's open-data terms allow publishing the validation statistics (the data itself is
      not redistributed).

## What to publish

- [ ] **decision: publish the expert labels?** They are the author's work and the main asset for
      retraining and evaluation (67 MB). They contain BAG pand ids, windows and drawn panel polygons,
      no names or addresses.
- [ ] **check: free-text comments.** The research review files of the October rounds contain 61 reviewer
      comments (technical remarks about BAG outlines and lean, "under construction", solar-thermal notes,
      plus one opinion about a building's design and one guess about who owns a building). `tools/export_labels.py` exports **no** comment
      text; keep it that way unless every comment is reviewed.
- [ ] **check: imagery behind the labels.** The research review tool of the earlier labelling rounds
      could show additional, non-PDOK context imagery next to the PDOK layers. Confirm that no label
      depends on imagery whose terms forbid derived datasets; the label release states only the PDOK
      imagery as label basis.
- [ ] **decision: personal data / GDPR.** A per-building PV flag for single-family houses is information
      about a household when combined with BAG addresses. Options: (a) publish per pand as is (as many
      municipal solar maps do), (b) publish per pand without residential detail, only roof units /
      postcode aggregates for residential buildings, (c) per pand on request. Consider a short data
      protection assessment before (a).
- [ ] **decision: which product files** (buildings / facets / units / merged `national_pv.parquet`), and
      whether to include probability PNGs (~10 GB per pass; probably not).
- [ ] **decision: ground and history tables.** `ground_installations_2026.parquet` includes many false small
      detections (DATASET_CARD.md): publish as is with the caveat, or only installations above a size
      threshold (e.g. >= 10 m² or >= 100 m²)? `pv_history_2021_2026.parquet` adds the year a building's PV
      first appears (personal-data question as below).
- [ ] **decision: ground labels.** Partly made by an AI agent with SAM 3 + OpenCV (g3 proposals, the test-set
      masks before review); say so wherever they are published (DATA.md does). **check** the SAM 3 licence
      terms for derived masks.

## Hosting

- [ ] **decision: model weights** (742 MB): GitHub release assets (2 GB per file limit), Zenodo (DOI,
      50 GB per record) or Hugging Face Hub. Recommendation: Zenodo record for weights + labels +
      dataset (one DOI per edition), and a GitHub release pointing to it.
- [ ] **decision: dataset** (expected < 1 GB of Parquet): Zenodo (DOI, versioned per edition) is the
      natural home; mention the edition year in the title.
- [ ] Fill in sizes and checksums in `release/README.md` (dataset section is still empty) and the
      totals in `docs/DATASET_CARD.md` once `national_artifact_v1` is complete.

## Attribution, citation, naming

- [ ] **decision: author / producer name and contact** for the dataset card, `pyproject.toml` and a
      `CITATION.cff` (not created yet).
- [ ] Attribution text: proposed in docs/DATA.md ("Attribution text"); confirm wording with the
      publishers' requirements (Beeldmateriaal asks to refer to beeldmateriaal.nl in publications).
- [ ] Edition / version naming (proposal: `2026.1`, label versions `2026.10-v10` and `2026.10-ground-v14`).

## Before pushing

- [ ] Run `pytest` (CPU) and, on a machine with data, `pytest -m realdata`.
- [ ] Grep for secrets and local paths: `git grep -nE "(api[_-]?key|token|secret|password|/media/|/home/)"`.
- [ ] Make sure no large binaries are committed (`git count-objects -vH`; everything big is a release
      asset).
- [ ] Re-read README accuracy claims against the final run's numbers.
- [ ] Create the GitHub repository, push, attach / link the assets.
