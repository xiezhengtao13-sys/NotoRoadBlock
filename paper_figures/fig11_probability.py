"""Figure 11 with network output: each 50 m road segment coloured by its predicted blockage probability
(advisor comment, 2026-11-23: no binary display; the higher the probability, the redder the segment).

Same extent, layers and close-up as road_v2/paper_revision/draw_landscape.py. Probabilities come from
analysis/out/fig11_segment_probabilities.csv (score_fig11.py). Tiles are read from ../tile_cache or fetched from GSI.
Writes paper_figures/out/Fig11.pdf and Fig11.jpg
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

fig, axes = plt.subplots(2, 2, figsize=(6.3, 5.55), facecolor='white')
titles = ['(a) Pre-event, 2020', '(b) Post-event, 11 January 2024',
          '(c) Predicted blockage probability', '(d) Post-event close-up']
for n, (ax, title) in enumerate(zip(axes.flat, titles)):
    img = images[0 if n == 0 else 1] if n < 3 else closeup
    ax.imshow(img); w, h = img.size
    ax.set(xlim=(0, w), ylim=(h, 0)); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, loc='left', fontsize=9.5, fontweight='bold', pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    scale = gsd if n < 3 else gsd / 2; bar_m = 100 if n < 3 else 20
    ax.plot([w * .055, w * .055 + bar_m / scale], [h * .94] * 2, color='white', lw=3)
    ax.text(w * .055 + bar_m / scale / 2, h * .91, f'{bar_m} m', color='white', ha='center', fontsize=8.5,
            path_effects=[pe.withStroke(linewidth=2, foreground='black')])
    ax.text(w * .96, h * .08, 'N', color='white', ha='center', fontsize=9,
            path_effects=[pe.withStroke(linewidth=2, foreground='black')])

ax = axes[1, 0]
lw_pt = CORRIDOR_W_M / gsd * (ax.get_window_extent().width / width) * 72 / fig.dpi
norm = Normalize(0, 1)
lc = LineCollection([segs[i] for i in order], cmap=CMAP, norm=norm, linewidths=max(lw_pt, 2.2),
                    capstyle='butt', path_effects=[pe.Stroke(linewidth=max(lw_pt, 2.2) + 1.2, foreground='#1a1a1a'), pe.Normal()])
lc.set_array(np.asarray(probs)[order])
ax.add_collection(lc)
ax.add_patch(Rectangle((zx, zy), zoom_w, zoom_h, fill=False, edgecolor='white', linewidth=1, linestyle='--',
                       path_effects=[pe.withStroke(linewidth=2, foreground='#333333')]))
ax.text(zx, zy - 9, 'Detail in (d)', color='white', fontsize=8.5, path_effects=[pe.withStroke(linewidth=2, foreground='#333333')])
fig.subplots_adjust(left=.005, right=.995, top=.96, bottom=.20, hspace=.16, wspace=.035)
for overview_y, detail_y in ((zy, 0), (zy + zoom_h, close_size[1])):
    fig.add_artist(ConnectionPatch(xyA=(zx + zoom_w, overview_y), xyB=(0, detail_y), coordsA='data', coordsB='data',
                                   axesA=axes[1, 0], axesB=axes[1, 1], color='white', linewidth=1, linestyle=(0, (4, 3)),
                                   clip_on=False, zorder=5, path_effects=[pe.withStroke(linewidth=2, foreground='#333333')]))
pos = axes[1, 0].get_position()
cax = fig.add_axes([pos.x0 + .03, .09, pos.width - .06, .018])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation='horizontal')
cb.set_label('Predicted blockage probability', fontsize=8.5)
cb.ax.tick_params(labelsize=8.5)
fig.text(.51, .09, 'Imagery: GSI aerial photographs,\nprocessed by the authors.\nRoads: © OpenStreetMap contributors\n(ODbL).',
         fontsize=8.2, color='#4a5560', va='center')
fig.savefig(FIGS / 'Fig11.pdf', dpi=300)
fig.savefig(FIGS / 'Fig11.jpg', dpi=300, pil_kwargs={'quality': 92})
print('saved Fig11; segments', len(segs), 'line width pt', round(lw_pt, 2))
