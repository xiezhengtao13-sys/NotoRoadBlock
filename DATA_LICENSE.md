# Data sources and licences

The distributed road-segment geometries and OSM-derived database fields are derived from OpenStreetMap and distributed under **Open Data Commons Open Database License 1.0 (ODbL 1.0)**. Attribution: **© OpenStreetMap contributors**. Licence: https://opendatacommons.org/licenses/odbl/1-0/ ; source terms: https://www.openstreetmap.org/copyright .

GSI-derived masks and interpretation evidence retain the applicable GSI source terms. Source: Geospatial Information Authority of Japan, 2024 Noto Peninsula earthquake disaster information and DEM-based inventories, and 2018 Hokkaido Eastern Iburi earthquake disaster information (orthophotos and the slope-failure and deposition distribution map). These research masks and labels were prepared by processing and interpreting the source data and are not official GSI road-blockage assessments. GSI terms: https://www.gsi.go.jp/ENGLISH/page_e30286.html . Source identifiers are listed in `docs/data_sources.md`.

Official MLIT road records are not redistributed; `results_noto/mlit_label_check.json` contains counts derived from them only.

The complete original imagery is not redistributed in this Git repository. The trained network weights attached to the GitHub release were fine-tuned on GSI imagery from `timm` ImageNet initialisations. Downloaded imagery retains its source terms. Third-party licences are not replaced by a software licence. The original source code of this repository is released under the MIT License (see `LICENSE`); that licence does not extend to third-party data.
