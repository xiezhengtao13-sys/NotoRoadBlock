"""Figure 4 (dataset preparation), 2026-12-23: the four steps shown with the data themselves.

(a), (b) one 3 km window of the study area: OSM roads and GSI slope-failure polygons, then the sampled segments by stratum;
(c) the patches shown to the interpreter, noto_00999 (blocked) and noto_00796 (clear); (d) one square per 25 segments.
"""
import csv, json
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Circle
from figstyle import *

STRATA = {'candidate': '#7b5ea7', 'near': '#278b80', 'random': '#d9a400'}   # strata, not labels
ORANGE = '#f0a23c'


def rings(path):
    for f in json.loads(path.read_text(encoding='utf-8-sig'))['features']:
        g = f.get('geometry')
        if g:
            for p in (g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]):
                yield np.asarray(p[0], float)[:, :2]


def load():
    roads = [np.asarray(f['geometry']['coordinates'], float) for f in json.loads((EXT / 'osm/noto2024_roads.geojson').read_text(encoding='utf-8'))['features']]
    slides = [r for p in sorted((EXT / 'gsi_noto').glob('noto_*/hokai*.geojson')) for r in rings(p)]
    samples = [(f['properties']['sample_id'], np.asarray(f['geometry']['coordinates'], float)) for f in json.loads((DS / 'samples.geojson').read_text(encoding='utf-8'))['features']]
    kind = {r['sample_id']: r['sample_type'] for r in csv.DictReader(open(DS / 'samples.csv', encoding='utf-8-sig'))}
    return roads, slides, [(kind[i], c) for i, c in samples]


def main():
    roads, slides, samples = load()
    lon, lat, half = 136.90, 37.332, 1.5                        # window centre, half side in km
    km = np.array([111.32 * np.cos(np.radians(lat)), 110.99])
    H, S, y0 = 1.98, 1.58, .06
    M = 1.04                                                    # map height; the key stands below it
    fig, ax = canvas(H)
    xs = [.03, 1.89, 3.75, 5.90]
    for x, l, t in zip(xs, 'abcd', ['Public maps', 'Stratified sample', 'Blind verification', 'Final labels']):
        head(ax, x, H - .20, l, t)

    def window(x):
        ax.add_patch(Rectangle((x, y0 + S - M), S, M, fc='#f3f5f7', ec='none', zorder=1))
        clip = Rectangle((x, y0 + S - M), S, M, transform=ax.transData)
        return clip, lambda c: (np.asarray(c) - [lon, lat]) * km / (2 * half) * S + [x + S / 2, y0 + S - M / 2]

    window_cache = {x: window(x) for x in xs[:2]}

    def lines(x, cs, col, lw, z, **k):
        clip, to = window_cache[x]
        lc = LineCollection([to(c) for c in cs], colors=col, linewidths=lw, zorder=z, **k); ax.add_collection(lc); lc.set_clip_path(clip)

    def key(x, items):                                          # legend below the map
        for i, (name, col, lw) in enumerate(items):
            y = y0 + S - M - .13 - .16 * i
            ax.plot([x + .02, x + .20], [y, y], color=col, lw=lw, solid_capstyle='butt')
            ax.text(x + .27, y - .005, name, fontsize=TEXT, color=INK, va='center')

    clip, to = window_cache[xs[0]]
    pc = PolyCollection([to(r) for r in slides], facecolors=ORANGE, edgecolors='#d9822b', linewidths=.4, zorder=2); ax.add_collection(pc); pc.set_clip_path(clip)
    lines(xs[0], roads, '#5b6770', .9, 3)
    key(xs[0], [('Road', '#5b6770', 1.2), ('Slope failure', ORANGE, 5)])
    lines(xs[1], roads, '#c3cad0', .7, 2)
    for k in ('random', 'near', 'candidate'):
        lines(xs[1], [c for s, c in samples if s == k], STRATA[k], 2.6, 4, capstyle='round')
    key(xs[1], [(k.capitalize(), STRATA[k], 2.6) for k in STRATA])

    # (c) the three patches of a blocked and of a clear segment
    c, g = .54, .04; x0 = xs[2] + .19
    for i, (sid, lab, col) in enumerate((('noto_00999', 'Blocked', RED), ('noto_00796', 'Clear', BLUE))):
        y = y0 + (1 - i) * (c + g + .02)
        for j, kind in enumerate(('pre', 'post', 'post_apr')):
            picture(ax, chip(sid, kind), x0 + j * (c + g), y, c, c, edge='none', lw=0)
        ax.text(xs[2] + .09, y + c / 2, lab, rotation=90, fontsize=TEXT, color=col, ha='center', va='center')
    for j, t in enumerate(('Pre', 'Post', 'Later')):
        ax.text(x0 + j * (c + g) + c / 2, y0 + 2 * c + g + .07, t, fontsize=TEXT, color=MUTED, ha='center')
    xc = x0 + 3 * c + 2 * g

    # (d) one square per 25 segments: 27 blocked, 83 clear
    lab = [int(r['label']) for r in csv.DictReader(open(DS / 'labels_verified.csv', encoding='utf-8-sig'))]
    nb, nc = lab.count(1), lab.count(0); assert (nb, nc) == (671, 2079)
    xd, sq, cols = xs[3], .094, 11
    total, blocked = round((nb + nc) / 25), round(nb / 25)
    for i in range(total):
        r, q = divmod(i, cols)
        ax.add_patch(Rectangle((xd + q * (sq + .012), y0 + S - (r + 1) * (sq + .012) + .012), sq, sq, fc=RED if i < blocked else BLUE, ec='none', zorder=3))
    for y, n, t, col in ((y0 + .24, nb, 'blocked', RED), (y0 + .06, nc, 'clear', BLUE)):
        ax.text(xd + .42, y, str(n), fontsize=HEAD, fontweight='bold', color=col, ha='right', va='center')
        ax.text(xd + .49, y, t, fontsize=TEXT, color=INK, va='center')
    ym = y0 + S - M / 2
    for a, b in ((xs[0] + S, xs[1]), (xs[1] + S, xs[2]), (xc, xs[3])):
        arrow(ax, (a + .05, ym), (b - .05, ym), lw=1.4, scale=11)
    framed(ax, top=.05, bottom=.09); save(fig, 'Fig4')


if __name__ == "__main__":
    main()
