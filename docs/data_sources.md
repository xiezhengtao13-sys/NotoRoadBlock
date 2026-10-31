# Source data

## 2024 Noto Peninsula earthquake (NotoRoadBlock)

- GSI 2024 Noto earthquake disaster information: https://www.gsi.go.jp/BOUSAI/20240101_noto_earthquake.html
- GSI aerial slope-failure interpretation data: https://www.gsi.go.jp/BOUSAI/20240101_noto_earthquake.html (the five interpretation areas used in the manuscript).
- GSI pre-event annual orthophotos: `nendophoto<year>` layers, selected layer/year recorded per segment.
- GSI January and April disaster orthophotos: selected layer identifiers recorded per segment, e.g. `20240102noto_anamizu_0111do` and `20240102noto_0405_0426do`.
- GSI tile endpoint: `https://cyberjapandata.gsi.go.jp/xyz/<layer>/<zoom>/<x>/<y>.png`.
- GSI DEM deposit inventory: `20240101noto_landslidepolygon.gpkg`, EPSG:6675; deposition codes 2, 4, 6, 8 and 10. Original full builder expects it under `road_v2/external/gsi_noto_dem/`.
- OpenStreetMap roads: https://www.openstreetmap.org/ ; the saved sample geometry and folds should be used to reproduce this snapshot, because a new live OSM download can change the sample frame.
- MLIT road recovery map (source evidence used in the full preparation pipeline and in the label cross-check): https://www.mlit.go.jp/road/noto/index.html . Raw MLIT files and derived MLIT attributes are not distributed here.

The full builder expects the GSI interpretation GeoJSON files under `road_v2/external/gsi_noto/noto_*`, OSM roads under `road_v2/external/osm/`, and the original MLIT bundle under `road_v2/external/mlit_noto2024_roads/`. Download these from their providers if rebuilding candidate selection from scratch. For the final experiment snapshot, the included metadata and masks avoid regenerating the sample frame or review decisions. `mlit_label_check.py` also needs the MLIT bundle (`data_full_bundle.zip`) and the road pieces derived by `external/derive_road_labels.py`.

## 2018 Hokkaido Eastern Iburi earthquake (independent test set)

- GSI disaster information: https://www.gsi.go.jp/BOUSAI/H30-hokkaidoiburi-east-earthquake-index.html
- GSI slope-failure and deposition distribution map (GSI Technical Report D1-No.991), with its interpretation extent and cloud-masked area. The full builder expects the GeoJSON files under `road_v2/external/gsi_hokkaido2018/`.
- GSI post-event orthophotos of 6–13 September 2018: `20180906hokkaido_*` layers, e.g. `20180906hokkaido_atsuma_0906do`. Pre-event orthophotos: `nendophoto2007`–`nendophoto2017`. Later reference shown to the interpreter: `nendophoto2019`–`nendophoto2021`. The selected layers are recorded per segment.
- OpenStreetMap roads of the bounding box 42.54–42.96° N, 141.68–142.13° E (`external/fetch_osm_roads.py`), saved as `road_v2/external/osm/hokkaido2018_roads.geojson`. The 50 m pieces and their candidate flags are derived by `external/derive_road_labels.py` (`hokkaido2018`), giving `road_v2/external/derived/hokkaido2018_gsi_aerial_pieces.geojson`.

The sample IDs `hok_<n>` refer to the index `n` of the road piece in that derived file. To reproduce the published test set, use the included metadata, geometries and masks rather than a new OSM download.
