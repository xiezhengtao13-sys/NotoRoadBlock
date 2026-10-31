"""Second-event test set: the 2018 Hokkaido Eastern Iburi earthquake (6 Sep 2018), built like NotoRoadBlock.

Population: the 50 m OSM road pieces inside the GSI interpretation extent and outside its cloud mask
(external/derived/hokkaido2018_gsi_aerial_pieces.geojson), without tunnels and detour roads. A piece is a candidate when
its 5 m buffer touches a GSI slope-failure / deposition polygon (3,307 polygons, photos of 6-11 Sep 2018).
Sample: 400 candidates, 400 near (midpoint within 300 m of a candidate) and 400 random pieces (seed 18). Blind
verification set: all sampled candidates plus 200 near and 200 random pieces (labels as in NotoRoadBlock).

Chips as in build_noto_dataset.py (zoom 18, 256 px, road mask 6 m):
  post  earliest GSI post-event orthophoto (6-13 Sep 2018) at least 75% as sharp as the sharpest, not cloudy against
        the pre-event chip (cloud_check.py);
  pre   most recent GSI yearly orthophoto of 2017 or earlier (the 2018 fiscal-year layer may contain post-event
        photographs) at least 75% as sharp as the sharpest, not cloudy;
  later most recent GSI yearly orthophoto of 2019-2021, shown to the interpreter only (like the April 2024 Noto photo).

Usage (tk env): python -I road_v2/build_hokkaido_dataset.py
Writes dataset_hokkaido2018_v0/ (samples.csv, chips/{pre,post,later}, masks/road).
"""
from __future__ import annotations

import csv
import math
import sys
import threading
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
for mod, attr in (("rasterio.warp", "transform"), ("sklearn.model_selection", "StratifiedGroupKFold")):
    try:  # the geopandas env lacks rasterio/sklearn; only the tile and chip helpers of the builder are used
        __import__(mod)
    except ImportError:
        import types
        parent, child = mod.split(".")
        pm, cm = sys.modules.setdefault(parent, types.ModuleType(parent)), types.ModuleType(mod)
        setattr(cm, attr, None); setattr(pm, child, cm); sys.modules[mod] = cm
import build_noto_dataset as bn  # noqa: E402
import cloud_check as cc  # noqa: E402

ROOT = Path(__file__).resolve().parent
EXT = ROOT / "external"
OUT = ROOT / "dataset_hokkaido2018_v0"
CRS = "EPSG:6680"  # JGD2011 / Japan Plane Rectangular CS XII (central Hokkaido)
POST_LAYERS = [("20180906hokkaido_atsuma_0906do", "2018-09-06"), ("20180906hokkaido_atsumachiku_0906do", "2018-09-06"),
               ("20180906hokkaido_abira_0911do", "2018-09-11"), ("20180906hokkaido_atsuma_0911do", "2018-09-11"),
               ("20180906hokkaido_atsumaseibu_0911do", "2018-09-11"), ("20180906hokkaido_atsumtoubu_0911do", "2018-09-11"),
               ("20180906hokkaido_kiyota_0912do", "2018-09-12"), ("20180906hokkaido_kiyota_0913do", "2018-09-13")]
PRE_LAYERS = [(f"nendophoto{y}", str(y)) for y in range(2017, 2006, -1)]
LATER_LAYERS = [(f"nendophoto{y}", str(y)) for y in (2021, 2020, 2019)]
N_PER_STRATUM, N_REVIEW_NONCAND, NEAR_M, SEED = 400, 200, 300.0, 18
FIELDS = ["sample_id", "sample_type", "in_review", "lon", "lat", "highway", "osm_id", "road_name", "bridge",
          "post_layer", "post_date", "post_valid", "post_sharpness", "pre_layer", "pre_date", "pre_valid", "pre_sharpness",
          "later_layer", "later_date", "x0", "y0"]


def choose_post(cands):
    """Earliest post-event photo that is at least 75% as sharp as the sharpest one."""
    if not cands:
        return None
    best = max(c[3] for c in cands)
    return min((c for c in cands if c[3] >= 0.75 * best), key=lambda c: (c[1], -c[3]))


def choose_recent(cands):
    """Most recent photo that is at least 75% as sharp as the sharpest one."""
    if not cands:
        return None
    best = max(c[3] for c in cands)
    return max((c for c in cands if c[3] >= 0.75 * best), key=lambda c: (c[1], c[3]))


# tile cache shared by all threads (bytes, so that memory stays small)
_fetch, _cache, _lock = bn.fetch, OrderedDict(), threading.Lock()


def cached_fetch(layer, z, x, y, stats):
    key = (layer, z, x, y)
    with _lock:
        if key in _cache:
            _cache.move_to_end(key); stats["cached"] += 1
            return _cache[key]
    b = _fetch(layer, z, x, y, stats)
    with _lock:
        _cache[key] = b
        if len(_cache) > 40000:
            _cache.popitem(last=False)
    return b


bn.fetch = cached_fetch


def fill(samples, kind, layers, choose, pool, stats, other_kind=None):
    """build_noto_dataset.fill_imagery with an optional cloud check against the already chosen other chip."""
    has14 = {}
    order = sorted(range(len(samples)), key=lambda i: (samples[i]["x0"] // 4096, samples[i]["y0"] // 4096))
    for c in range(0, len(order), 200):
        chunk = order[c:c + 200]
        cands = defaultdict(list)
        for layer, date in layers:
            k14 = {i: (layer, (samples[i]["x0"] + bn.CHIP // 2) // 4096, (samples[i]["y0"] + bn.CHIP // 2) // 4096) for i in chunk}
            new = list(set(k14.values()) - has14.keys())
            for k, b in zip(new, pool.map(lambda k: bn.fetch(k[0], 14, k[1], k[2], stats), new)):
                has14[k] = b is not None
            cand = [i for i in chunk if has14[k14[i]]]
            need = sorted({t for i in cand for t in bn.chip_tiles(samples[i]["x0"], samples[i]["y0"])})
            tiles = dict(zip(need, pool.map(lambda t: bn.decode(bn.fetch(layer, bn.Z, t[0], t[1], stats)), need)))
            for i in cand:
                rgb, valid = bn.compose(tiles, samples[i]["x0"], samples[i]["y0"])
                if valid >= bn.MIN_VALID:
                    cands[i].append((layer, date, valid, bn.sharpness(rgb), rgb))
        for i in chunk:
            s = samples[i]
            pool_i = cands[i]
            if other_kind is not None and s.get(f"{other_kind}_layer"):
                other = np.asarray(Image.open(OUT / "chips" / other_kind / f"{s['sample_id']}.jpg").convert("RGB"))
                cor = cc.corridor(np.asarray(Image.open(OUT / "masks/road" / f"{s['sample_id']}.png")))
                kept = [c_ for c_ in pool_i if not cc.is_cloudy(c_[4], other, cor)]
                stats[f"{kind}_cloudy"] += len(pool_i) - len(kept)
                pool_i = kept
            got = choose(pool_i)
            if got is None:
                s.update({f"{kind}_layer": "", f"{kind}_date": ""})
                continue
            layer, date, valid, sh, rgb = got
            Image.fromarray(rgb).save(OUT / "chips" / kind / f"{s['sample_id']}.jpg", quality=90)
            s.update({f"{kind}_layer": layer, f"{kind}_date": date, f"{kind}_valid": round(valid, 3), f"{kind}_sharpness": round(sh, 1)})
        print(f"  {kind}: {min(c + 200, len(order))}/{len(order)} chips, tiles {dict(stats)}", flush=True)


def main() -> int:
    for sub in ("chips/pre", "chips/post", "chips/later", "masks/road"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    pieces = gpd.read_file(EXT / "derived" / "hokkaido2018_gsi_aerial_pieces.geojson")
    osm = gpd.read_file(EXT / "osm" / "hokkaido2018_roads.geojson").to_crs(CRS)
    mid_ll = pieces.geometry.interpolate(0.5, normalized=True)
    mid = gpd.GeoDataFrame(geometry=mid_ll.to_crs(CRS).values, crs=CRS)
    near = gpd.sjoin_nearest(mid, osm[["geometry"] + [c for c in ("osm_id", "name", "tunnel", "bridge") if c in osm]],
                             how="left", max_distance=3.0)
    near = near[~near.index.duplicated()]
    name = near["name"].fillna("").astype(str)
    keep = ((near["tunnel"].fillna("") != "yes") & ~name.str.contains("仮設|迂回|応急")).values
    cand = pieces["blocked"].values.astype(bool)
    xy = np.column_stack([mid.geometry.x.values, mid.geometry.y.values])
    from scipy.spatial import cKDTree
    d_cand, _ = cKDTree(xy[cand & keep]).query(xy, k=1)
    strata = {"candidate": np.flatnonzero(cand & keep), "near": np.flatnonzero(~cand & keep & (d_cand <= NEAR_M)),
              "random": np.flatnonzero(~cand & keep & (d_cand > NEAR_M))}
    print(f"[population] {len(pieces)} pieces, kept {int(keep.sum())}; strata {{k: len(v) for k, v in strata.items()}} = "
          f"{ {k: len(v) for k, v in strata.items()} }", flush=True)
    rng = np.random.default_rng(SEED)
    lon, lat = mid_ll.x.values, mid_ll.y.values
    px, py = bn.global_px(lon, lat)
    hw, osm_id, bridge = pieces["highway"].values, near["osm_id"].values, (near["bridge"] == "yes").values
    samples = []
    for t, idx in strata.items():
        pick = rng.choice(idx, min(N_PER_STRATUM, len(idx)), replace=False)
        review = set(pick) if t == "candidate" else set(rng.choice(pick, min(N_REVIEW_NONCAND, len(pick)), replace=False))
        for i in sorted(pick):
            samples.append(dict(sample_id=f"hok_{i:05d}", piece=int(i), sample_type=t, in_review=int(i in review),
                                lon=round(float(lon[i]), 7), lat=round(float(lat[i]), 7), highway=hw[i], osm_id=osm_id[i],
                                road_name=name.values[i], bridge=int(bridge[i]),
                                x0=int(round(float(px[i]))) - bn.CHIP // 2, y0=int(round(float(py[i]))) - bn.CHIP // 2))
    for s in samples:
        m = Image.new("L", (bn.CHIP, bn.CHIP), 0)
        width = max(1, round(bn.ROAD_W_M / (40075016.7 * math.cos(math.radians(s["lat"])) / 256 / 2 ** bn.Z)))
        ImageDraw.Draw(m).line(bn.ring_px(pieces.geometry.iloc[s["piece"]].coords, s["x0"], s["y0"]), fill=255, width=width)
        m.save(OUT / "masks/road" / f"{s['sample_id']}.png")
    stats = Counter()
    with ThreadPoolExecutor(6) as pool:
        fill(samples, "pre", PRE_LAYERS, choose_recent, pool, stats)
        fill(samples, "post", POST_LAYERS, choose_post, pool, stats, other_kind="pre")
        fill(samples, "later", LATER_LAYERS, choose_recent, pool, stats)
    with open(OUT / "samples.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore"); w.writeheader(); w.writerows(samples)
    ok = sum(1 for s in samples if s.get("post_layer") and s.get("pre_layer"))
    print(f"[done] {len(samples)} samples, {ok} with pre- and post-event chips; "
          f"post {Counter(s.get('post_date', '') for s in samples)}; pre {Counter(s.get('pre_date', '') for s in samples)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
