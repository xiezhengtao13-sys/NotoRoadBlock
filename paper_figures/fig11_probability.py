"""Figure 11 with network output: each 50 m road segment coloured by its predicted blockage probability
(the higher the probability, the redder the segment).

Same extent, layers and close-up as road_v2/paper_revision/draw_landscape.py. Probabilities come from
paper_figures/out/fig11_segment_probabilities.csv (score_fig11.py). Tiles are read from paper_figures/tile_cache or fetched from GSI.
Writes paper_figures/out/Fig11.pdf and Fig11.png
"""
import csv, io, json, math, time, urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle, ConnectionPatch

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'tile_cache'; CACHE.mkdir(exist_ok=True)
FIGS = HERE / 'out'; FIGS.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'Arial', 'font.size': 9})
LAT, LON, W_M, H_M, Z = 37.2641044, 136.9172309, 1200, 800, 17
LAYERS = ['nendophoto2020', '20240102noto_anamizu_0111do']
CORRIDOR_W_M = 10
CMAP = LinearSegmentedColormap.from_list('prob', ['#fff5b1', '#fdae61', '#f46d43', '#d73027', '#7f0000'])


def px(lon, lat, zoom=Z):
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    return np.stack([(lon + 180) / 360 * 256 * 2 ** zoom,
                     (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * 256 * 2 ** zoom], axis=-1)


def fetch(layer, zoom, x, y):
    p = CACHE / f'{layer}_{zoom}_{x}_{y}.png'
    if not p.exists():
        req = urllib.request.Request(f'https://cyberjapandata.gsi.go.jp/xyz/{layer}/{zoom}/{x}/{y}.png',
                                     headers={'User-Agent': 'NotoRoadBlock-research-reconstruction/1.0'})
        with urllib.request.urlopen(req, timeout=40) as r:
            p.write_bytes(r.read())
        time.sleep(0.05)
    return Image.open(p).convert('RGB')


def compose(layer, zoom, origin, size):
    ox, oy = map(int, origin); w, h = map(int, size)
    tiles = [(x, y) for x in range(ox // 256, (ox + w - 1) // 256 + 1) for y in range(oy // 256, (oy + h - 1) // 256 + 1)]
    canvas = Image.new('RGB', ((max(x for x, _ in tiles) - ox // 256 + 1) * 256, (max(y for _, y in tiles) - oy // 256 + 1) * 256))
    for x, y in tiles:
        canvas.paste(fetch(layer, zoom, x, y), ((x - ox // 256) * 256, (y - oy // 256) * 256))
    return canvas.crop((ox % 256, oy % 256, ox % 256 + w, oy % 256 + h))


gsd = math.cos(math.radians(LAT)) * 2 * math.pi * 6378137 / (256 * 2 ** Z)
x0, y0 = np.rint(px(LON, LAT) - [W_M / gsd / 2, H_M / gsd / 2]).astype(int)
width, height = round(W_M / gsd), round(H_M / gsd)
images = [compose(layer, Z, (x0, y0), (width, height)) for layer in LAYERS]

rows = list(csv.DictReader(open(HERE / 'out' / 'fig11_segment_probabilities.csv', encoding='utf-8')))
segs, probs, blocked = [], [], []
for r in rows:
    c = np.asarray(json.loads(r['coords']))
    xy = px(c[:, 0], c[:, 1]) - [x0, y0]
    segs.append(xy); probs.append(float(r['prob']))
    if r['label'] == '1':
        blocked.append(xy)
order = np.argsort(probs)                                 # draw high probabilities on top
bxy = np.vstack(blocked)
cx, cy = (bxy[:, 0].min() + bxy[:, 0].max()) / 2, (bxy[:, 1].min() + bxy[:, 1].max()) / 2
zoom_w_m, zoom_h_m = 220, 220 * 2 / 3
zoom_w, zoom_h = zoom_w_m / gsd, zoom_h_m / gsd
zx, zy = cx - zoom_w / 2, cy - zoom_h / 2
close_origin = np.rint(2 * np.array([x0 + zx, y0 + zy])).astype(int)
close_size = (round(2 * zoom_w), round(2 * zoom_h))
closeup = compose(LAYERS[1], 18, close_origin, close_size)

from figstyle import *  # noqa: E402

g, cbar = .10, .42
pw = (W - g) / 2; ph = pw * height / width
H = 2 * ph + 2 * .27 + .06 + cbar
fig = plt.figure(figsize=(W, H), facecolor='white')
halo = lambda n: [pe.withStroke(linewidth=n, foreground='#222222')]
axes = []
for n, title in enumerate(['Pre-event', 'Post-event', 'Blockage probability', 'Close-up']):
    x, y = (n % 2) * (pw + g), H - .27 - ph - (n // 2) * (ph + .27 + .06)
    ax = fig.add_axes([x / W, y / H, pw / W, ph / H]); axes.append(ax)
    img = images[0 if n == 0 else 1] if n < 3 else closeup
    ax.imshow(img, aspect='auto'); w, h = img.size
    ax.set(xlim=(0, w), ylim=(h, 0)); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.text(x / W, (y + ph + .08) / H, f'({"abcd"[n]})', fontsize=HEAD, fontweight='bold', color=INK)
    fig.text((x + .25) / W, (y + ph + .08) / H, title, fontsize=HEAD, color=INK)
    if n in (0, 3):                                           # (a)-(c) share one extent and one scale
        scale, bar_m = (gsd, 200) if n == 0 else (gsd / 2, 20)
        ax.plot([w * .05, w * .05 + bar_m / scale], [h * .93] * 2, color='white', lw=2.6, solid_capstyle='butt', path_effects=halo(4))
        ax.text(w * .05 + bar_m / scale / 2, h * .895, f'{bar_m} m', color='white', ha='center', fontsize=TEXT, path_effects=halo(2))
    if n == 0:
        ax.annotate('N', xy=(w * .955, h * .055), xytext=(w * .955, h * .20), color='white', ha='center', va='center', fontsize=HEAD, fontweight='bold',
                    arrowprops=dict(arrowstyle='-|>', color='white', lw=1.3), path_effects=halo(2))
ax = axes[2]
lw_pt = CORRIDOR_W_M / gsd * pw / width * 72
norm = Normalize(0, 1)
lc = LineCollection([segs[i] for i in order], cmap=PROB, norm=norm, linewidths=max(lw_pt, 2.2), capstyle='butt',
                    path_effects=[pe.Stroke(linewidth=max(lw_pt, 2.2) + 1.2, foreground='#1a1a1a'), pe.Normal()])
lc.set_array(np.asarray(probs)[order]); ax.add_collection(lc)
ax.add_patch(Rectangle((zx, zy), zoom_w, zoom_h, fill=False, edgecolor='white', linewidth=1.3, path_effects=halo(2.4)))
for oy, dy in ((zy, 0), (zy + zoom_h, close_size[1])):
    fig.add_artist(ConnectionPatch(xyA=(zx + zoom_w, oy), xyB=(0, dy), coordsA='data', coordsB='data', axesA=axes[2], axesB=axes[3],
                                   color='white', linewidth=1, clip_on=False, zorder=5, path_effects=halo(2)))
cax = fig.add_axes([.12 / W, .25 / H, (pw - .24) / W, .09 / H])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=PROB), cax=cax, orientation='horizontal', ticks=[0, .5, 1])
cb.ax.set_xticklabels(['0', '0.5', '1']); cb.ax.tick_params(labelsize=TEXT, length=2, color=LINE); cb.outline.set_visible(False)
save(fig, 'Fig11'); print('segments', len(segs), 'line width pt', round(lw_pt, 2))
