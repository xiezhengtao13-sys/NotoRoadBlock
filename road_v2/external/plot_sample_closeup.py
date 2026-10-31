"""Close-up of what a derived training sample looks like: 50 m road pieces on the GSI post-event photo.

Picks the 1.2 km x 0.8 km window in Noto with the most candidate-blocked pieces on main roads, fetches
the earliest GSI post-event orthophoto that fully covers it, and draws the pieces (red = touches a GSI
landslide/deposit polygon, green = clear) plus the landslide outlines. Tiles: "出典：国土地理院".

Usage:
  python road_v2/external/plot_sample_closeup.py
Writes closeup_noto2024.png next to this script.
"""
from __future__ import annotations

import glob
import io
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPolygon
from PIL import Image
from shapely.geometry import box, shape

from gsi_noto.demo_overlay import fetch, lonlat_to_px

HERE = Path(__file__).resolve().parent
Z = 17
LAYERS = ["20240102noto_wazimanaka_0102do", "20240102noto_wazimahigashi_0102do", "20240102noto_suzu_0102do",
          "20240102_noto_suzu_0105do", "20240102_noto_wazimanaka_0105do", "20240102noto_wazimanaka_0111do",
          "20240102noto_wazimanishi_0111do", "20240102noto_suzu_0114do", "20240102noto_wazimahigashi_0114do",
          "20240102noto_wazimanishi_0117do", "20240102noto_0405_0426do"]
MAIN = {"motorway", "trunk", "primary", "secondary", "tertiary"}
W_M, H_M = 1200, 800


def mosaic(layer, x0, y0, x1, y1):
    tx0, ty0, tx1, ty1 = int(x0 // 256), int(y0 // 256), int(x1 // 256), int(y1 // 256)
    canvas = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256), (230, 230, 230))
    got = 0
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            for ext in ("png", "jpg"):
                data = fetch(f"https://cyberjapandata.gsi.go.jp/xyz/{layer}/{Z}/{tx}/{ty}.{ext}")
                if data:
                    canvas.paste(Image.open(io.BytesIO(data)).convert("RGB"), ((tx - tx0) * 256, (ty - ty0) * 256)); got += 1
                    break
    return canvas.crop((int(x0 - tx0 * 256), int(y0 - ty0 * 256), int(x1 - tx0 * 256), int(y1 - ty0 * 256))), got, (tx1 - tx0 + 1) * (ty1 - ty0 + 1)


def main() -> int:
    feats = json.loads((HERE / "derived/noto2024_gsi_aerial_pieces.geojson").read_text(encoding="utf-8"))["features"]
    pieces = [(shape(f["geometry"]), f["properties"]["blocked"], f["properties"]["highway"]) for f in feats]
    cand = np.array([g.centroid.coords[0] for g, b, h in pieces if b and h in MAIN])
    lat0 = cand[:, 1].mean()
    w = W_M / (111320 * math.cos(math.radians(lat0))); hgt = H_M / 110540
    counts = [((np.abs(cand[:, 0] - c[0]) < w / 2) & (np.abs(cand[:, 1] - c[1]) < hgt / 2)).sum() for c in cand]
    cx, cy = cand[int(np.argmax(counts))]
    win = box(cx - w / 2, cy - hgt / 2, cx + w / 2, cy + hgt / 2)
    x0, y1 = lonlat_to_px(cx - w / 2, cy - hgt / 2, Z)
    x1, y0 = lonlat_to_px(cx + w / 2, cy + hgt / 2, Z)
    img, layer = None, None
    for lay in LAYERS:
        im, got, total = mosaic(lay, x0, y0, x1, y1)
        print(f"{lay}: {got}/{total}")
        if got == total:
            img, layer = im, lay
            break
    slides = []
    for p in glob.glob(str(HERE / "gsi_noto/noto_*/hokai*.geojson")):
        d = json.loads(Path(p).read_text(encoding="utf-8-sig"))
        slides += [shape(f["geometry"]) for f in d["features"] if shape(f["geometry"]).intersects(win)]

    fig, ax = plt.subplots(figsize=(11, 7.6), facecolor="#fcfcfb")
    ax.imshow(img)
    to_px = lambda xy: np.array([lonlat_to_px(lon, lat, Z) for lon, lat in xy]) - [x0, y0]
    for g in slides:
        for poly in ([g] if g.geom_type == "Polygon" else list(g.geoms)):
            ax.add_patch(MplPolygon(to_px(poly.exterior.coords), closed=True, fc="none", ec="#eda100", lw=1.4))
    n = {True: 0, False: 0}
    for g, b, h in pieces:
        if not g.intersects(win):
            continue
        xy = to_px(g.coords)
        ax.plot(xy[:, 0], xy[:, 1], color="#e34948" if b else "#1baf7a", lw=4 if b else 2.5, solid_capstyle="butt")
        n[b] += 1
    ax.set_xlim(0, img.size[0]); ax.set_ylim(img.size[1], 0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"Noto 2024, {cy:.4f}N {cx:.4f}E, {W_M} m × {H_M} m, photo: GSI {layer}\n"
                 f"red = candidate blocked 50 m road piece ({n[True]}), green = clear ({n[False]}), "
                 f"orange outline = GSI landslide / deposit polygon", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(HERE / "closeup_noto2024.png", dpi=130, facecolor="#fcfcfb")
    print("[done]", HERE / "closeup_noto2024.png", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
