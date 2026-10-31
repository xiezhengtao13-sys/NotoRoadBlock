"""Cross-check of the NotoRoadBlock labels against the official MLIT road records of the 2024 Noto earthquake (dataset
section of the paper): the major trunk-road damage sites and the debris-clearing sites of the MLIT road recovery map,
how many of them lie within R_SITE of a population segment and beside a GSI-mapped slope failure, and the verified
labels of the dataset segments that pass within R_SITE of a site. Only counts are written; MLIT records are not
redistributed.

A site lies on the population when its nearest population segment is within R_SITE, and beside a slope failure when a
candidate segment (5 m buffer touching a GSI slope-failure polygon) intersects its R_SITE buffer. A population segment
belongs to a site when it intersects the R_SITE buffer, and it is a dataset segment when its midpoint lies within 1 m of
the midpoint of a final dataset segment (the matching of mlit_noto_reference.py and mlit_noto_extension.py).

Usage (tk env, which has geopandas): python -I road_v2/mlit_label_check.py
Needs external/mlit_noto2024_roads/data_full_bundle.zip (MLIT) and external/derived/noto2024_gsi_aerial_pieces.geojson
(external/derive_road_labels.py). Writes results_noto/mlit_label_check.json.
"""
from __future__ import annotations

import csv
import json
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
from shapely.geometry import shape

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
EXT, DS, RES = ROOT / "external", ROOT / "dataset_noto2024_v0", ROOT / "results_noto"
MLIT = EXT / "mlit_noto2024_roads"
CRS = "EPSG:6675"
R_SITE = 30  # m
LAYERS = {"damaged_area": "major trunk-road damage sites", "keikai": "debris-clearing sites"}


def to_gdf(features):
    feats = [f for f in features if f.get("geometry")]
    return gpd.GeoDataFrame([f["properties"] for f in feats], geometry=[shape(f["geometry"]) for f in feats],
                            crs="EPSG:4326").to_crs(CRS)


def main() -> int:
    bundle = zipfile.ZipFile(MLIT / "data_full_bundle.zip")
    pieces = gpd.read_file(EXT / "derived" / "noto2024_gsi_aerial_pieces.geojson").to_crs(CRS)
    labels = {r["sample_id"]: r for r in csv.DictReader(open(DS / "labels_verified.csv", encoding="utf-8-sig"))
              if int(r["label"]) >= 0}
    samples = gpd.read_file(DS / "samples.geojson").set_crs("EPSG:4326", allow_override=True).to_crs(CRS)
    samples = samples[samples["sample_id"].isin(labels)]
    smid = gpd.GeoDataFrame({"sample_id": samples["sample_id"].values},
                            geometry=samples.geometry.interpolate(0.5, normalized=True).values, crs=CRS)
    out, at_site = dict(r_site_m=R_SITE, sites={}), {}
    for layer, desc in LAYERS.items():
        pts = to_gdf(json.loads(bundle.read(f"road/r6noto/map/json/{layer}.geojson").decode("utf-8-sig"))["features"])
        near = gpd.sjoin_nearest(pts[["geometry"]], pieces[["geometry"]], how="left", distance_col="d_pop")
        on = near[~near.index.duplicated()]["d_pop"] <= R_SITE
        buf = pts[["geometry"]].set_geometry(pts.buffer(R_SITE))
        cand = gpd.sjoin(buf, pieces[pieces["blocked"]][["geometry"]], how="left", predicate="intersects")
        beside = cand["index_right"].notna().groupby(level=0).any()
        out["sites"][layer] = dict(description=desc, n=len(pts), within_r_of_population=int(on.sum()),
                                   beside_slope_failure=int(sum(bool(beside.get(i, False)) for i in on.index[on.values])))
        used = sorted(set(gpd.sjoin(pieces[["geometry"]], buf, predicate="intersects").index))
        mids = gpd.GeoDataFrame({"piece": used}, geometry=pieces.loc[used].geometry.interpolate(0.5, normalized=True).values, crs=CRS)
        for s in gpd.sjoin_nearest(mids, smid, how="left", max_distance=1.0)["sample_id"].dropna():
            at_site.setdefault(s, set()).add(layer)
    cands = [s for s in at_site if labels[s]["sample_type"] == "candidate"]
    clearing = [s for s in cands if "keikai" in at_site[s]]
    out["dataset_segments_within_r"] = dict(
        n=len(at_site), candidates=len(cands), candidates_blocked=sum(labels[s]["label"] == "1" for s in cands),
        candidates_at_clearing_sites=len(clearing), candidates_at_clearing_sites_blocked=sum(labels[s]["label"] == "1" for s in clearing),
        non_candidates=len(at_site) - len(cands))
    out["dataset_blocked_total"] = sum(r["label"] == "1" for r in labels.values())
    (RES / "mlit_label_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
