# Dataset card: NotoRoadBlock research snapshot

## Unit and imagery

One sample is an OSM road segment of nominal length 50 m. Image chips are 256 × 256 pixels at zoom 18, approximately 0.47 m/pixel around the study area. Pre-event imagery is from GSI annual orthophotos (2010–2022); post-event imagery is selected from January 2024 disaster orthophotos. April 2024 imagery supported visual interpretation and is not an input to the reported two-temporal networks.

The saved sample frame has 3,369 segments. The final experiment subset excludes tunnels, post-event detour roads, a missing January image, undeterminable labels and conflicting non-candidate obstructions, leaving 2,750 segments (671 positive, 2,079 negative). `sample_type` is candidate, near or random. It describes sampling, not the final blockage class.

## Label protocol and codes

- Candidate status is based on a 5 m road buffer intersecting GSI interpreted slope-failure/deposit polygons.
- Blind visual review uses pre/post/later images without displaying candidate labels or slope polygons. Disputed candidate cases were re-inspected with stricter road-surface criteria.
- Label 1: blocked; label 0: clear.
- Label -1: undeterminable; -2: required review not completed; -3: a non-candidate obstruction excluded by the study's slope-failure-focused label protocol.
- Many non-candidate negatives retain label 0 without individual visual review. `in_review`, `review_label` and `label_reviewed` preserve that distinction. Do not describe all 2,750 labels as independently confirmed ground truth.

Labels describe visible road-surface obstruction in the selected imagery, including partial debris coverage. They are not field-verified vehicle-passability or official closure labels.

Where the official MLIT road records overlap the dataset, they corroborate the labels: of the 34 candidate segments within 30 m of an MLIT damage or debris-clearing site, 27 are labelled blocked (`results_noto/mlit_label_check.json`). The records cover trunk roads only and were not used to assign labels.

## Evaluation

Five spatial folds group complete 2 km blocks; region names support leave-one-region-out testing. Closely spaced segments can have overlapping imagery. Random patch splitting is inappropriate for spatial independence. Positive sampling is enriched, so the sample prevalence is not the road-network prevalence. Inspection-effort estimates use population weights and their uncertainty depends on the number of sampled high-scoring negatives.

## Files

- `samples.csv`: layer/date/pixel coordinates, sampling stratum, region, block and fold.
- `samples.geojson`: corresponding road-segment geometries and metadata.
- `labels_verified.csv`: merged label outcomes, including exclusions.
- `data/noto_masks.zip`: original `masks/road`, `masks/slide_aerial`, `masks/slide_lidar` raster masks.
- `results_noto/*verified*.csv/.json`: saved evaluation outputs. Existing results are a reference snapshot; rerunning training may not reproduce bitwise identical predictions.

The original OSM download reflects the road network at preparation time, rather than a historical pre-earthquake snapshot. This limits interpretation. Data-source attribution and terms are in `DATA_LICENSE.md`.

## Independent test set: 2018 Hokkaido Eastern Iburi earthquake

`road_v2/dataset_hokkaido2018_v0` follows the same segment unit, chip size and label rules. It is used only for testing: no network was trained or tuned on it, and the decision thresholds come from the Noto cross-validation.

- **Population**: 53,692 OSM road pieces of 50 m inside the GSI interpretation extent and outside its cloud-masked area, after removal of tunnels and detour roads. 1,153 are candidates, whose 5 m buffer touches one of the 3,307 GSI slope-failure and deposition polygons.
- **Sample**: 400 candidate, 400 near (within 300 m of a candidate) and 400 random segments (seed 18). The review set contains all sampled candidates plus 200 near and 200 random segments.
- **Imagery**:
  - Post-event chips come from GSI orthophotos of 6–13 September 2018, after a cloud check against the pre-event chip (`cloud_check.py`).
  - Pre-event chips come from GSI yearly orthophotos of 2017 or earlier. The 2018 yearly layer is excluded because it may contain post-event photographs.
  - A 2019–2021 yearly orthophoto was shown to the interpreter only.
  - 874 of the 1,200 sampled segments have both chips.
- **Labels**: the blind review was a single pass by one interpreter (569 segments).
  - The codes are those above. `labels_verified.csv` covers the 874 segments with both chips and contains no code -2.
  - 726 segments are evaluated: 155 blocked; 24 candidate, 239 near and 308 random clear segments.
  - Of the 179 judgeable candidates, 155 (86.6%) were confirmed blocked.

Files:

- `samples.csv`: selected layers, dates and pixel coordinates (`x0`, `y0`), sampling stratum and review-set flag.
- `samples.geojson`: corresponding road-segment geometries.
- `labels_verified.csv`: merged label outcomes (`merge_hokkaido_review.py`), including exclusions.
- `data/hokkaido_masks.zip`: original `masks/road` raster masks.
- `results_hokkaido/scores.csv`, `metrics.json`: scores of the networks trained on all NotoRoadBlock segments (`score_event.py`) and their evaluation (`eval_hokkaido.py`).

The pre-event images of this test set were acquired three to seven years before the earthquake. The test therefore does not isolate the benefit of the pre-event reference from differences in season and land cover.
