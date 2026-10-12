# Running a new imagery year (2027)

Beeldmateriaal Nederland flies the country every spring; the 8 cm RGB orthomosaic usually appears on
the portal in late summer. A new edition needs the new imagery and cameras, a fresh BAG extract and the
newest 3DBAG; the models and recipes carry over. The main risk is that something changed in the
imagery (camera system, contractor, JPEG settings, mosaicking, season) that the models were not
trained for: the image-domain lesson of 2026 (docs/METHOD.md, lesson 1) showed that a few grey levels
of difference in encoding can shift panel areas by 10 percentage points. So: **validate before you
trust, and retrain only if validation says so.**

## 1. Configure

`cp configs/2027.example.yaml configs/2027.yaml` and fill in every `CHECK`:

| what | 2026 value | what to look up for 2027 |
|---|---|---|
| orthomosaic index | `BM_HRL2026O_RGB_TIF.json` | the 2027 RGB index on the Beeldmateriaal dataroom / basisdata portal; tile file-name pattern |
| camera centres | `BM_HRL2026_BMO.json` (40 GeoPackages) | the 2027 "beeldmiddenoverzicht" of the same flight; check the column names (X, Y, Z, YAW) |
| 3DBAG | v20250903 | newest release; newer roof planes reduce the number of footprint-only buildings |
| BAG extract | 8 Sep 2026 | download shortly after the imagery is published; record the date |
| AHN | AHN5 sheets + AHN6 2025 tiles | AHN6 coverage grows per delivery: re-run `nlpv download ahn` (it skips existing files) |
| CBS 85005NED period | 2025JJ00 | the end of the year before the flight (may still be provisional) |
| CBS municipalities | 2025 | the municipal division of that year |
| Liander | 2026 files | the 1 Jan 2027 consumption and feed-in files (names change per year) |

Everything else (models, thresholds, recipes, GSD 0.08 m) is inherited from `2026.yaml`. If the new
imagery is not 8 cm, stop: the models are resolution-specific.

## 2. Download and run the inference pipeline

```bash
C="-c configs/2026.yaml -c configs/2027.yaml"
nlpv $C download ortho; nlpv $C prepare tiles; nlpv $C download cameras
nlpv $C download 3dbag; nlpv $C download bag; nlpv $C prepare bag; nlpv $C prepare roof-units
nlpv $C smoke --model area --tiles <2 urban tiles> --out /tmp/smoke2027      # sanity check first
nlpv $C national --model presence; nlpv $C presence apply
nlpv $C national --model area; nlpv $C merge
```

Before the long passes, look at the smoke tiles' `_prob.png` next to the imagery: masks should hug the
panels as in 2026. Watch for bleeding around arrays (domain shift) and for a rigid offset between
roofs and their displaced outlines (camera metadata convention changed).

## 3. Validate with a small expert round (strongly recommended)

Build a blind review queue from the 2027 product and let an expert answer it with the review app:

```bash
# ~200 random address buildings (unbiased precision / recall) + ~100 hard cases
python - <<'EOF'
import pandas as pd
m = pd.read_parquet("data/runs/2027/merged/national_pv.parquet")
r = m[m.footprint_m2.between(30, 400)].sample(200, random_state=2027).assign(stratum="random")
u = m[m.p_pv.between(0.15, 0.85)].sample(60, random_state=1).assign(stratum="uncertain")
s = m[m.pv_area_m2.between(0.5, 3)].sample(40, random_state=2).assign(stratum="small_pv")
pd.concat([r, u, s])[["pand_id", "stratum"]].drop_duplicates("pand_id").sample(frac=1, random_state=0).to_csv("q2027.csv", index=False)
EOF
nlpv $C review queue --items q2027.csv --queue data/review/q2027 --prefix Q27
nlpv $C review serve --queue data/review/q2027          # http://127.0.0.1:8050, keys 1/2/3, d = draw panels
nlpv $C review score --queue data/review/q2027          # TP/FP/FN/TN per stratum with Wilson intervals
```
(Use BAG address data to restrict "random" to buildings with an address, as in 2026, if you have it.)
The queue shows the 2027 image with the lean-corrected roof outline and older years as context. The
expert answers present / absent / unsure for the outlined building and draws the panels when present;
conventions in docs/METHOD.md, section 4.

Decision rule (suggested): if the random stratum gives precision and recall ≥ 0.97 and the drawn
outlines show no systematic area bias (compare `drawn_pv_m2` with `pv_area_m2` for present answers;
median ratio within ±10 %), publish. Otherwise go to step 4.

## 4. If validation fails: add labels and retrain

```bash
nlpv $C review ingest --queue data/review/q2027 --labels data/labels --out data/labels_2027 \
     --prefix q27 --round national_2027
# point labels.dir at data/labels_2027, then
nlpv $C labels build
nlpv $C cv --recipe area && nlpv $C evaluate area     # compare with 2026 (10 % median area error)
nlpv $C train --recipe area
```
New samples are read from the 2027 tiles (correct image domain) with the 2026 labelling rules,
including edge rings. Retrain the presence model and its classifier only if presence validation
failed; the area recipe is the simpler and better-understood one. Keep the 2027 answers as a
separate round in the label release so that both years stay reproducible.

## 5. Orientation, artifact, validation

```bash
nlpv $C download ahn; nlpv $C facets; nlpv $C flat-orientation
nlpv $C download cbs; nlpv $C artifact
nlpv $C download liander; nlpv $C validate pc6; nlpv $C validate cbs
```
The yield table does not depend on the year. Compare the national totals with the 2026 edition and with
CBS: the share of PV buildings and the kWp/m² factor should move smoothly from year to year.

## 6. Ground PV and history

```bash
nlpv $C prepare land                                   # municipalities of the new year
nlpv $C ground national; nlpv $C ground collect; nlpv $C ground evaluate
nlpv $C download history-index; nlpv $C history plan; nlpv $C history segment
OMP_NUM_THREADS=1 nlpv $C history shape; nlpv $C history aggregate
```
The ground model carries over like the rooftop models; `ground evaluate` scores it on the 2026 test
windows read from the **new** tiles (the labels are positions of 2026 PV: new installations in those
windows count as false positives, removed ones as misses, so check its few changed windows by eye before
reading the score as a domain shift). The history gains the previous national year: its 5 cm tiles are
read at 8 cm exactly like the national pass. Columns keep the name `m2_2026` for the reference-year area;
rename it in the release if the reference year changes.
