# Reproduction guide

## Experiment map

| ID | Question | Scripts / inputs |
|---|---|---|
| E1 | Overall model comparison | `baseline_noto.py`, `finetune_noto.py`, `finetune_noto_v2.py`; verified labels and five spatial folds |
| E2 | Bi-temporal and road evidence | Frozen road/global feature variants, `change_features.py`, post-only and post+mask configurations; metrics by negative stratum in `paper_results.py` |
| E3 | Component ablations | `convnext_siamese_v2_noalign`, `_nocorridor`, `_nolocal`, `_aux`; saved `_heads.csv` for fused/post head outputs |
| E4 | Training stability | Proposed and post-only models with seeds 100–104, 200–204 and 300–304; `aggregate_seeds.py` |
| E5 | Regional transfer | `--loro` in the fine-tuning scripts; saved frozen-model regional results |
| E6 | Inspection effort | Saved out-of-fold probabilities; population weighting and block-bootstrap functions in `paper_results.py` and `compare_oof.py` |
| E7 | Transfer to another earthquake | `train_full_noto.py`, `score_event.py`, `eval_hokkaido.py`; Hokkaido test set and the 80%-recall thresholds of the Noto cross-validation |

E1–E6 are checks within the 2024 Noto earthquake, with spatial and regional holdouts. E7 applies the networks trained on all NotoRoadBlock segments to the 2018 Hokkaido Eastern Iburi earthquake without retraining. Neither measures field deployment performance.

The cross-check of the NotoRoadBlock labels against the official MLIT road records (dataset section of the manuscript) is computed by `mlit_label_check.py`. It needs the original MLIT files, which are not distributed; its counts are saved in `results_noto/mlit_label_check.json`.

## Training settings

The base fold seed is 100 + fold index. The second and third runs use offsets 100 and 200, respectively. This is taken from the original `run_v2_loro_seeds.ps1` launcher. All three use the same saved folds. Additional seed runs are available only for the proposed and post-only networks.

PowerShell example for the second seed:

```powershell
$env:FT_SEED_OFFSET = '100'
$env:FT_NAME_SUFFIX = '_s2'
python road_v2/finetune_noto.py convnext_post --labels verified
python road_v2/finetune_noto_v2.py convnext_siamese_v2 --labels verified
Remove-Item Env:FT_SEED_OFFSET
Remove-Item Env:FT_NAME_SUFFIX
```

For the third run use offset 200 and suffix `_s3`. Never run GPU training jobs simultaneously on an 8 GB GPU. The original protocol uses 10 epochs, AdamW, separate encoder/head learning rates, a warm-up epoch, cosine decay, shared geometric augmentation and independent mild photometric jitter. See the source for exact values. The final epoch is evaluated; there is no test-fold early stopping.

`train_full_noto.py` trains the proposed and the single-temporal network on all 2,750 segments with the same recipe and seed 999 and saves their weights to `road_v2/checkpoints/`. These are the weights attached to release `v1.0`. Setting `FT_SAVE_DIR` makes the fine-tuning scripts also keep the weights of every cross-validation fold.

## Independent test set (E7)

```bash
python scripts/unpack_masks.py
python road_v2/download_chips.py --dataset hokkaido --labelled --kinds pre post
python road_v2/score_event.py --ds dataset_hokkaido2018_v0 --out results_hokkaido
python road_v2/eval_hokkaido.py
python road_v2/paper_hokkaido_examples.py
```

`score_event.py` scores the 874 sampled segments that have both chips. `eval_hokkaido.py` evaluates the 726 labelled segments. It recomputes the block-bootstrap comparison (2 km blocks, 2,000 resamples) and the population-weighted screening (53,692 segments, 1,153 candidates), and writes `results_hokkaido/metrics.json`. The saved scores were computed on the GPU with bfloat16 autocast, the script's default when a GPU is available. Inference on the CPU in float32 gives scores within 0.025 of the saved ones, with the same AUROC and AUPRC to three decimals. `paper_hokkaido_examples.py` draws the example figure with a fixed seed and records its samples in `results_hokkaido/fig_examples_provenance.json`.

`build_hokkaido_dataset.py` (sampling and chip selection, with the cloud check of `cloud_check.py`), `make_hokkaido_review.py` (blind review page) and `merge_hokkaido_review.py` (label merge) record how the test set was built. Rebuilding the sample frame needs the GSI and OSM source files listed in `docs/data_sources.md`; the raw review answers are not distributed.

## Analysis and figures

Saved verified-label outputs allow result auditing without imagery or pretrained weights:

```bash
python scripts/audit_results.py
python road_v2/compare_oof.py convnext_post convnext_siamese_v2 --ref convnext_post
```

The second command recomputes block-bootstrap comparisons and can take several minutes. To regenerate the result tables and figures, restore all final-subset image chips and masks, create `paper_buildings/figures`, then run `python road_v2/paper_results.py --labels verified`. Tables are written to `paper_buildings/tables` and figures to `paper_buildings/figures`.

The manuscript figures are drawn by the scripts in `paper_figures/`; the README lists them with their inputs. The scripts in `road_v2/` below drew earlier versions of the figures and are kept for reference.

| Figure | Content | Script of the manuscript figure | Earlier version (`road_v2/`) |
|---|---|---|---|
| 1 | Framework overview | `fig1_framework.py` | `paper_revision/nh_figures.py` |
| 2 | Network architecture | `fig2_network.py` | `paper_revision/draw_diagrams.py` |
| 3 | Study area | `fig3_area.py` | `paper_revision/nh_figures.py --map` |
| 4 | Dataset preparation | `fig4_dataprep.py` | `paper_revision/draw_diagrams.py` |
| 5 | Dataset examples | `fig5_examples.py` | `paper_revision/update_examples.py` |
| 6 | Model comparison | `fig6_models.py` | `paper_results.py --labels verified` |
| 7 | Leave-one-region-out test | `fig7_loro.py` | `paper_results.py --labels verified` |
| 8 | Inspection workload | `fig8_screening.py` | `paper_results.py --labels verified` |
| 9 | Cross-validation examples | `fig9_10_errors.py` | `paper_results.py --labels verified` |
| 10 | Hokkaido test-set examples | `fig9_10_errors.py` | `paper_hokkaido_examples.py` |
| 11 | Blockage probability near Anamizu | `score_fig11.py`, `fig11_probability.py` | `paper_revision/draw_landscape.py` |

The next paragraph describes the earlier versions, except for the sample selection, which is unchanged.

The diagrams use Arial; regenerating them requires Arial to be installed. The network diagram is cropped to its diagram content and centres both branch headings over their respective boxes, with matching spacing above the boxes. The dataset-preparation diagram uses 10.2–10.5 pt main labels with wrapped descriptions for readability. In the dataset-example figure, row (c) uses verified blocked sample `noto_00999`. `paper_revision/draw_landscape.py` uses genuine GSI images, the bundled local OSM road subset and the existing blockage annotations. It requires `curl` on PATH or `CURL_BIN` to point to the executable. Panels (a) and (b) retain the original overview images. Panel (c) uses semi-transparent 10 m wide road corridors: recorded blocked segments are red, and remaining mapped road portions are green under the figure's annotation convention. This is an illustrative annotation overlay, not a new evaluation-label set or a model prediction map. Panel (d) uses the same 11 January 2024 GSI layer at zoom 18 for a 220 m by 147 m blockage close-up, located by the dashed rectangle in (c), with dashed connectors from its right corners to the left corners of (d) to show the enlargement. Source metadata and crop coordinates are recorded in `docs/figure_sources.json`. The second false-alarm pair in the cross-validation example figure is visually selected sample `noto_01082`, with unchanged OOF probability 0.96839. Other pairs, and all pairs of the Hokkaido example figure, keep the seeded random draw.

The result tables use consistent column spacing and explicit two-line headers. Mean ± standard deviation stays on one line; confidence-interval cells place the point estimate above the complete interval. `paper_results.py` provides the same layout when regenerating the tables. Saved ablation and seed statistics can be formatted without rerunning their bootstrap or training.

The scripts reproduce the reported workflow; the record is not a claim of bitwise repeatability across CUDA versions or future changes to the upstream data services.
