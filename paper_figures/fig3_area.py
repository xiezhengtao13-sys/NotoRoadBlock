"""Figure 3 (study area), 2026-12-23: same layers as road_v2/paper_figures.fig_study_area, inset moved inside the map frame.

The GSI hillshade tiles are downloaded on the first run; the vector layers are read from the source GeoJSON files (EXT in figstyle.py).
"""
import csv, json, math
from matplotlib.collections import LineCollection, PolyCollection
from figstyle import *
from fig4_dataprep import rings

Z, LON0, LAT0, LON1, LAT1 = 11, 136.66, 36.98, 137.38, 37.56


def gpx(lon, lat, z=Z):
    n = 256 * 2 ** z; lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    return np.stack([(lon + 180) / 360 * n, (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n], -1)



def hillshade(z, lon0, lat0, lon1, lat1, strength):
    """GSI hillshade, lightened; the tiles are transparent over the sea, which is painted light blue."""
    (x0, y0), (x1, y1) = gpx(lon0, lat1, z), gpx(lon1, lat0, z)
    tx, ty = int(x0 // 256), int(y0 // 256); nx, ny = int(x1 // 256) - tx + 1, int(y1 // 256) - ty + 1
    im = Image.new('RGBA', (nx * 256, ny * 256), (0, 0, 0, 0))
    for i in range(nx):
        for j in range(ny):
            t = tile('hillshademap', z, tx + i, ty + j)
            if t is not None:
                im.paste(t, (i * 256, j * 256))
    a = np.asarray(im.crop((int(x0 - tx * 256), int(y0 - ty * 256), int(x1 - tx * 256), int(y1 - ty * 256)))).astype(float)
    rgb = 255 - (255 - a[..., :3]) * strength; rgb[a[..., 3] == 0] = (214, 230, 245)
    return rgb.clip(0, 255).astype(np.uint8)


base, japan = hillshade(Z, LON0, LAT0, LON1, LAT1, .45), hillshade(5, 128.0, 30.0, 146.5, 45.8, .6)
o, e = gpx(LON0, LAT1), gpx(LON1, LAT0); w, h = np.floor(e - o)
to = lambda c: gpx(np.asarray(c)[:, 0], np.asarray(c)[:, 1]) - o
MW, L, B = 5.20, .50, .22; MH = MW * h / w
fig = plt.figure(figsize=(L + MW + .03, B + MH + .03), facecolor='white'); FW, FH = fig.get_size_inches()
ax = fig.add_axes([L / FW, B / FH, MW / FW, MH / FH])
ax.imshow(base, extent=(0, w, h, 0), zorder=0, interpolation='nearest', aspect='auto')
roads = [np.asarray(f['geometry']['coordinates'], float) for f in json.loads((EXT / 'osm/noto2024_roads.geojson').read_text(encoding='utf-8'))['features']]
ax.add_collection(LineCollection([to(c) for c in roads], colors='#98a1a8', linewidths=.25, zorder=1))
g = EXT / 'gsi_noto'
ax.add_collection(PolyCollection([to(r) for p in sorted(g.glob('noto_*/hokai*.geojson')) for r in rings(p)], facecolors='#f08c00', edgecolors='#f08c00', linewidths=.3, zorder=2))
ax.add_collection(LineCollection([to(r) for p in sorted(g.glob('noto_*/判読範囲*.geojson')) for r in rings(p)], colors=INK, linewidths=.9, zorder=3))
lab = {r['sample_id']: int(r['label']) for r in csv.DictReader(open(DS / 'labels_verified.csv', encoding='utf-8-sig'))}
pts = [(lab.get(r['sample_id'], -9), float(r['lon']), float(r['lat'])) for r in csv.DictReader(open(DS / 'samples.csv', encoding='utf-8-sig'))]
for y, col, s, name in ((0, BLUE, 3.2, 'Clear'), (1, RED, 4.6, 'Blocked')):
    q = to([(a, b) for l, a, b in pts if l == y]); print(name, len(q))
    ax.scatter(*q.T, s=s, color=col, lw=0, zorder=4 + y, label=name)
ax.add_patch(Rectangle((0, 0), 0, 0, fc='#f08c00', label='Slope failure'))
ax.plot([], [], color=INK, lw=1, label='Interpretation area'); ax.plot([], [], color='#98a1a8', lw=.9, label='Road')
ax.legend(loc='lower right', fontsize=TEXT, framealpha=.95, edgecolor='none', fancybox=False, markerscale=2.6, handlelength=1.4, borderpad=.6)
import matplotlib.patheffects as pe
for name, lo, la in (('Suzu–Wajima East', 137.20, 37.47), ('Wajima Central', 136.925, 37.432), ('Wajima West', 136.745, 37.31), ('Anamizu', 136.80, 37.17), ('Nanao', 137.105, 37.10)):
    ax.text(*to([(lo, la)])[0], name, fontsize=HEAD, fontweight='bold', color=INK, ha='center', va='center', zorder=7, path_effects=[pe.withStroke(linewidth=2.6, foreground='white')])
mpp = 40075016.7 * math.cos(math.radians(37.25)) / (256 * 2 ** Z); km = 10000 / mpp
ax.plot([w - 30 - km, w - 30], [h * .60] * 2, color=INK, lw=2.4, zorder=7, solid_capstyle='butt')
ax.text(w - 30 - km / 2, h * .59, '10 km', fontsize=TEXT, color=INK, ha='center', va='bottom', zorder=7)
ax.annotate('N', xy=(w * .955, h * .20), xytext=(w * .955, h * .29), ha='center', va='center', fontsize=HEAD, fontweight='bold', color=INK, arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.3), zorder=7)
ax.set(xlim=(0, w), ylim=(h, 0))
ax.set_xticks([to([(v, LAT0)])[0][0] for v in (136.8, 137.0, 137.2)], ['136.8°E', '137.0°E', '137.2°E'], fontsize=TEXT)
ax.set_yticks([to([(LON0, v)])[0][1] for v in (37.1, 37.3, 37.5)], ['37.1°N', '37.3°N', '37.5°N'], fontsize=TEXT)
ax.tick_params(length=2.5, color=LINE, pad=2)
for s in ax.spines.values(): s.set(color=INK, linewidth=.8)
iw = 1.12; ih = iw * japan.shape[0] / japan.shape[1]
ins = fig.add_axes([(L + .06) / FW, (B + MH - .06 - ih) / FH, iw / FW, ih / FH])
jo, je = gpx(128.0, 45.8, 5), gpx(146.5, 30.0, 5); jw, jh = np.floor(je - jo)
ins.imshow(japan, extent=(0, jw, jh, 0), aspect='auto')
a, b = gpx(LON0, LAT1, 5) - jo, gpx(LON1, LAT0, 5) - jo
ins.add_patch(Rectangle(a, *(b - a), fill=False, ec=RED, lw=1.5)); ins.set_xticks([]); ins.set_yticks([])
for s in ins.spines.values(): s.set(color=INK, linewidth=.6)
save(fig, 'Fig3')
