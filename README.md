# NotoRoadBlock

Research code and supporting data for segment-based Siamese detection of earthquake-induced road blockage from aerial orthophotos, developed for the 2024 Noto Peninsula earthquake and tested on the 2018 Hokkaido Eastern Iburi earthquake.

- **NotoRoadBlock** (2024 Noto Peninsula earthquake): the final analysis subset contains **2,750 segments: 671 blocked and 2,079 clear**, evaluated with spatially blocked five-fold cross-validation.
- **Hokkaido test set** (2018 Hokkaido Eastern Iburi earthquake): **726 evaluated segments, 155 blocked**. It is used only to test the networks trained on NotoRoadBlock, without retraining or tuning (experiment E7).

Roads are represented by 50 m segments and 256 × 256 pre/post image chips. The proposed network combines global encoder features with a local change representation pooled along the target road corridor.

## Included

- Data preparation, review-label merging, baseline, training, ablation, regional-transfer and evaluation scripts.
- NotoRoadBlock sample metadata, road-segment geometries, final labels, 2 km spatial blocks and five-fold assignments.
- Hokkaido test-set sample metadata, road-segment geometries and final labels, with the scripts that built, scored and evaluated it.
- Compact archives of the original road masks of both events and of the aerial-deposit and DEM-deposit masks of NotoRoadBlock.
- Verified-label evaluation outputs: NotoRoadBlock out-of-fold probabilities, three training seeds and individual prediction-head scores; Hokkaido scores and metrics.
- The cross-check of the NotoRoadBlock labels against the official MLIT road records (counts only).
- Scripts and TeX tables for checking the reported results and drawing figures.

Full orthophoto chips and the manuscript are not bundled. The chips can be reconstructed from the recorded GSI layer identifiers and pixel coordinates. The weights of the two networks applied to the Hokkaido test set are attached to the GitHub release ([Trained weights](#trained-weights)). This repository is a research snapshot, not a live road-closure service.

## Quick verification without a GPU

```bash
python -m pip install -r requirements-analysis.txt
python scripts/audit_results.py
```

For NotoRoadBlock, the audit checks sample/label alignment, spatial-fold consistency, pooled and fold-mean metrics, and the proposed network's two-head averaging. For the Hokkaido test set, it checks labels against scores and recomputes the reported AUROC and AUPRC. It writes `audit_summary.json`. Pooled metrics and fold-mean metrics answer different questions; the manuscript's main comparison uses fold means.

## Restore model inputs

```bash
python scripts/unpack_masks.py
# Small example downloads; use --paper-only to reconstruct all evaluated chips.
python road_v2/download_chips.py --ids noto_00794 noto_00950 --kinds pre post
python road_v2/download_chips.py --dataset hokkaido --ids hok_08580 --kinds pre post later
```

The downloader uses the original selected layers and zoom-18 crop coordinates, checks coverage and saves JPEGs at the original quality setting. It does not reselect dates or alter labels/folds. `--paper-only` restores the evaluated segments (label ≥ 0); `--labelled` restores every segment of the label file, for the Hokkaido test set all 874 scored segments. GSI availability and upstream imagery updates can affect reconstruction; original acquisition dates and sources are retained in the metadata.

## Training and experiments

Install a suitable PyTorch build for your hardware and `requirements-training.txt`. Pretrained model weights are obtained through `timm`; the original scripts default to `HF_HUB_OFFLINE=1`. Set it to `0` for the first run if the weights are not already cached. GPU runs in the original work used an RTX 4060 Laptop with 8 GB VRAM.

```bash
python road_v2/baseline_noto.py --labels verified
python road_v2/change_features.py
python road_v2/finetune_noto.py convnext_post convnext_siamese resnet50_post swin_post convnext_post_mask --labels verified
python road_v2/finetune_noto_v2.py convnext_siamese_v2 convnext_siamese_v2_noalign convnext_siamese_v2_nocorridor convnext_siamese_v2_nolocal convnext_siamese_v2_aux --labels verified
python road_v2/finetune_noto.py --loro convnext_post convnext_siamese --labels verified
python road_v2/finetune_noto_v2.py --loro convnext_siamese_v2 --labels verified
```

Run additional seeds separately using `FT_SEED_OFFSET=100` with `FT_NAME_SUFFIX=_s2`, and `FT_SEED_OFFSET=200` with `FT_NAME_SUFFIX=_s3`, for `convnext_post` and `convnext_siamese_v2`. Then run:

```bash
python road_v2/aggregate_seeds.py convnext_post convnext_siamese_v2
python road_v2/compare_oof.py convnext_post convnext_siamese_v2
python road_v2/bitemporal_benefit.py
```

`bitemporal_benefit.py` reads the seed-averaged out-of-fold scores and reports the practical effect of the pre-event image (passable candidate segments inspected before a given recall, false alarms at the 80% recall threshold, and the post-event head against the single-temporal network).

The selected seed offsets are recorded in `docs/reproduction.md`. Actual training environments are recorded in `docs/tested_environments.json`. CPU analysis and GIS preparation were performed in separate environments from GPU training.

## Independent test: 2018 Hokkaido Eastern Iburi earthquake

```bash
python road_v2/train_full_noto.py      # or download the trained weights below
python road_v2/download_chips.py --dataset hokkaido --labelled --kinds pre post
python road_v2/score_event.py --ds dataset_hokkaido2018_v0 --out results_hokkaido
python road_v2/eval_hokkaido.py
```

`train_full_noto.py` trains the proposed and the single-temporal network on all NotoRoadBlock segments with the cross-validation recipe. `score_event.py` applies them to the Hokkaido test set, and `eval_hokkaido.py` reports AUROC, AUPRC, the block-bootstrap comparison and the screening effort. The decision thresholds are the 80%-recall thresholds of the Noto cross-validation; nothing was tuned on the Hokkaido test set. `build_hokkaido_dataset.py`, `make_hokkaido_review.py` and `merge_hokkaido_review.py` record the sampling, chip selection, blind review and label merge. See [the reproduction guide](docs/reproduction.md).

## Trained weights

Release `v1.0` provides the weights of the two networks trained on all NotoRoadBlock segments (`train_full_noto.py`, seed 999). These are the networks applied to the Hokkaido test set. Place the files in `road_v2/checkpoints/`.

| File | Network | Bytes | SHA-256 |
|---|---|---|---|
| `v2_aux0_al1_co1_lo1_foldfull_seed999.pt` | Proposed Siamese network | 114,317,037 | `c55f40502b3b7d4bfd4c32c488e7933393c78d0ad876c7f1b51152884a5edcaa` |
| `post_convnext_tiny.in12k_ft_in1k_seed999.pt` | Single-temporal ConvNeXt-T | 111,362,573 | `668168b58dd1b44dd54709103bbc9961c8572d9cc4f671a07d7502f072ee77af` |

The cross-validation models are represented by their saved out-of-fold predictions; their fold weights are not distributed. The networks were initialised from the `timm` ImageNet weights of ConvNeXt-T (`convnext_tiny.in12k_ft_in1k`) and fine-tuned on GSI imagery (see [Sources and attribution](#sources-and-attribution)).

## Data and labels

Read [the dataset card](docs/dataset_card.md) before using a `labels_verified.csv`. The filename describes the merged label protocol; it does not mean that every clear segment was independently inspected. Exclusion codes and the treatment of non-candidate obstructions are documented there. Use the saved spatial folds, not a random image-patch split.

`build_noto_dataset.py` records the original full reconstruction pipeline, which requires the external OSM, GSI and MLIT files described in [the source list](docs/data_sources.md). For reproducing the published experiment subset, use the included metadata, masks and selected-layer downloader. MLIT-derived fields are omitted from the public sample metadata; they are not model inputs or evaluation variables. `mlit_label_check.py` reproduces the label cross-check against the official MLIT records from the original MLIT files; only its counts are distributed.

## Sources and attribution

Road geometries and OSM attributes: **© OpenStreetMap contributors**, under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). See [OpenStreetMap copyright](https://www.openstreetmap.org/copyright).

GSI imagery and interpreted slope-failure and deposit polygons of both events: **Source: Geospatial Information Authority of Japan**. Masks and label evidence are derived products prepared by the research authors, not official GSI road-status products. See [GSI terms of use](https://www.gsi.go.jp/ENGLISH/page_e30286.html) and [data-source details](docs/data_sources.md).

See [DATA_LICENSE.md](DATA_LICENSE.md) for the distinction between third-party data terms and software.

## Figure scripts

`paper_figures/` contains the scripts that drew the final versions of the manuscript figures from the saved results and the restored chips. Outputs are written to `paper_figures/out/`.

| Script | Figure |
|---|---|
| `fig1_framework.py` | Framework overview (Figure 1) |
| `fig2_network.py` | Network architecture (Figure 2) |
| `fig3_area.py` | Study area (Figure 3) |
| `fig4_dataprep.py` | Dataset preparation (Figure 4) |
| `fig5_examples.py` | Blocked and clear example segments (Figure 5) |
| `fig6_models.py` | Model comparison (Figure 6) |
| `fig7_loro.py` | Leave-one-region-out transfer (Figure 7) |
| `fig8_screening.py` | Inspection workload curves (Figure 8) |
| `fig9_10_errors.py` | Detections, false alarms and misses in NotoRoadBlock and in the Hokkaido test set (Figures 9 and 10) |
| `score_fig11.py`, `fig11_probability.py` | Blockage probability map near Anamizu (Figure 11); the scores are saved in `paper_figures/out/fig11_segment_probabilities.csv` |

`figstyle.py` holds the shared typeface, colours and drawing helpers, and `results_io.py` loads the saved results.

Inputs: Figures 6–8 need only the saved results. Figures 2, 5, 9 and 10, and parts of Figures 1 and 4, need the image chips and masks ([Restore model inputs](#restore-model-inputs)). Figures 1, 3 and 11 download GSI map tiles on the first run. Figures 3 and 4 also need the OSM roads and GSI polygons listed in [the source list](docs/data_sources.md), in `road_v2/external/` or in the folder given by the environment variable `NOTO_EXTERNAL`. All figures use Arial.

`requirements-analysis.txt` covers the plotting scripts; `score_fig11.py` also needs the training requirements and the released weights.

## Licence

The original source code is released under the [MIT License](LICENSE). Data derived from OpenStreetMap, the Geospatial Information Authority of Japan and other third parties keep their own terms ([DATA_LICENSE.md](DATA_LICENSE.md)).

## Citation

Citation metadata are given in [CITATION.cff](CITATION.cff); GitHub shows them under "Cite this repository".
