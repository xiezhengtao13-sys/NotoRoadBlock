"""Figure 1 (framework), 2026-12-23: the four stages shown on one real scene, the motorway near Anamizu.

(a) and (d) use the orthophotos and the segment probabilities of Figure 11; (b) is segment noto_00794.
"""
import csv, json, math
import numpy as np
from PIL import Image
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon, Circle, Rectangle
import matplotlib.patheffects as pe
from figstyle import *

LAT, LON, Z, SIDE_M = 37.2641044, 136.9172309, 17, 560
GSD = math.cos(math.radians(LAT)) * 2 * math.pi * 6378137 / (256 * 2 ** Z)


def px(lon, lat):
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    return np.stack([(lon + 180) / 360 * 256 * 2 ** Z, (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * 256 * 2 ** Z], -1)


def compose(layer, origin, n):
    ox, oy = map(int, origin); im = Image.new('RGB', (n, n))
    for tx in range(ox // 256, (ox + n - 1) // 256 + 1):
        for ty in range(oy // 256, (oy + n - 1) // 256 + 1):
            im.paste(tile(layer, Z, tx, ty).convert('RGB'), (tx * 256 - ox, ty * 256 - oy))
    return im


def main():
    n = round(SIDE_M / GSD)
    rows = list(csv.DictReader(open(HERE / 'out/fig11_segment_probabilities.csv', encoding='utf-8')))
    target = next(r for r in rows if r['sample_id'] == 'noto_00794')
    centre = px(float(target['lon']), float(target['lat'])) + [0, 20]
    origin = np.rint(centre - n / 2).astype(int)
    segs = [px(*np.array(json.loads(r['coords'])).T) - origin for r in rows]
    prob = np.array([float(r['prob']) for r in rows])

    H, S, y0 = 1.95, 1.52, .05
    fig, ax = canvas(H)
    step = (W - .06 - S) / 3; xs = [.03 + i * step for i in range(4)]
    for x, l, t in zip(xs, 'abcd', ['Road segments', 'Image pairs', 'Siamese network', 'Inspection ranking']):
        head(ax, x, H - .22, l, t)
    ym = y0 + S / 2

    def scene(x, layer, gain, lift=0):
        im = np.asarray(compose(layer, origin, n)).astype(float) * gain + 255 * lift
        clip = photo(ax, im.clip(0, 255).astype(np.uint8), x, y0, S, S)
        return [np.column_stack([x + q[:, 0] / n * S, y0 + S - q[:, 1] / n * S]) for q in segs], clip

    # (a) network divided into 50 m segments
    ls, clip = scene(xs[0], 'nendophoto2020', .86, .10)
    lc = LineCollection(ls, colors='white', linewidths=3.6, capstyle='butt', zorder=4,
                        path_effects=[pe.Stroke(linewidth=4.6, foreground=SLATE), pe.Normal()])
    ax.add_collection(lc); lc.set_clip_path(clip)
    for q in ls:                                                # a tick across the road at every segment end
        for p0, p1 in ((q[0], q[1]), (q[-1], q[-2])):
            t = (p1 - p0) / np.hypot(*(p1 - p0)); nrm = np.array([-t[1], t[0]]) * .026
            ln, = ax.plot(*np.array([p0 - nrm, p0 + nrm]).T, color=SLATE, lw=1, zorder=5, solid_capstyle='butt'); ln.set_clip_path(clip)
    tgt = ls[[r['sample_id'] for r in rows].index('noto_00794')]  # the segment shown in (b)
    ax.plot(*tgt.T, color=OUTLINE, lw=3.4, solid_capstyle='butt', zorder=6)
    ax.add_patch(Circle(tgt.mean(0), .155, fill=False, ec=OUTLINE, lw=1.3, zorder=6))

    # (b) the pair of one segment
    c = .97
    for kind, x, y, col, t, z in (('pre', xs[1], y0 + S - c, PRE, 'Pre-event', 3), ('post', xs[1] + S - c, y0, POST, 'Post-event', 5)):
        photo(ax, chip('noto_00794', kind), x, y, c, c, edge='white', lw=2.2, z=z)
    ax.text(xs[1] + c + .05, y0 + S - .10, 'Pre-', fontsize=TEXT, color=PRE, va='center')
    ax.text(xs[1] + c + .05, y0 + S - .24, 'event', fontsize=TEXT, color=PRE, va='center')
    ax.text(xs[1] + S - c - .05, y0 + .21, 'Post-', fontsize=TEXT, color=POST, va='center', ha='right')
    ax.text(xs[1] + S - c - .05, y0 + .07, 'event', fontsize=TEXT, color=POST, va='center', ha='right')

    # (c) one encoder for both acquisitions, their comparison, one probability
    x = xs[2]; rounded(ax, x, y0, S, S, .05, fc=PANEL, ec='none', zorder=1)
    module(ax, x + .24, ym, .53, .54, 'Shared\nencoder')
    for dy, col in ((.085, PRE), (-.085, POST)):
        arrow(ax, (x + .06, ym + dy), (x + .225, ym + dy), color=col, lw=1.2, scale=8, zorder=3)
        arrow(ax, (x + .785, ym + dy), (x + .915, ym + dy), color=col, lw=1.2, scale=8, zorder=3)
    ax.add_patch(Circle((x + 1.05, ym), .135, fc='white', ec=CHANGE, lw=1.5, zorder=4))
    ax.text(x + 1.05, ym - .005, r'$\Delta$', fontsize=11, color=CHANGE, ha='center', va='center', zorder=5)
    p = float(target['prob'])
    arrow(ax, (x + 1.20, ym), (x + 1.315, ym), color=SLATE, lw=1, scale=8, zorder=3)
    gauge(ax, x + 1.36, ym - .56, .10, 1.04, p)
    ax.text(x + 1.27, ym + .55, f'$p$ = {p:.2f}', fontsize=TEXT, color=INK, ha='center', va='bottom', zorder=4)

    # (d) segments ranked by their predicted probability
    ls, clip = scene(xs[3], '20240102noto_anamizu_0111do', .78)
    o = np.argsort(prob)
    lc = LineCollection([ls[i] for i in o], colors=PROB(prob[o]), linewidths=4, capstyle='butt', zorder=4,
                        path_effects=[pe.Stroke(linewidth=5, foreground='#10161b'), pe.Normal()])
    ax.add_collection(lc); lc.set_clip_path(clip)
    rank = {int(i): k + 1 for k, i in enumerate(o[::-1][:3])}
    top = sorted(rank, key=lambda i: -ls[i].mean(0)[1]); yc = np.mean([ls[i].mean(0)[1] for i in top])
    for j, i in enumerate(top):                                 # the three highest probabilities in this extent
        q = ls[i][np.argsort(-ls[i][:, 1])]
        m = q[int(round((len(q) - 1) * (.5, .25, .8)[j]))]      # leaders end at different heights, so they do not merge
        by, bx = yc + .25 * (1 - j), xs[3] + 1.27
        ax.plot([m[0], bx - .09], [m[1], by], color='white', lw=1, zorder=6, marker='o', markevery=[0], ms=2.4)
        ax.add_patch(Circle((bx, by), .095, fc='white', ec='none', zorder=7))
        ax.text(bx, by - .005, str(rank[i]), fontsize=TEXT, fontweight='bold', color=INK, ha='center', va='center', zorder=8)
        print('rank', rank[i], rows[i]['sample_id'], prob[i], rows[i]['label'])
    for a, b in zip(xs[:-1], xs[1:]):                           # chevrons between the panels
        mid = (a + S + b) / 2
        ax.plot([mid - .035, mid + .035, mid - .035], [ym + .08, ym, ym - .08], color=SLATE, lw=1.8, solid_capstyle='round', solid_joinstyle='round')
    framed(ax, top=.04); save(fig, 'Fig1')


if __name__ == "__main__":
    main()
