"""Figure 2 (network), 2026-12-23, second pass: the operations drawn as feature maps and vectors.

Global branch: F4 -> pooled vectors -> their difference. Local branch: F3 -> 3 x 3 matching -> change map C, pooled with
the road weights a_u. The road weights and p are the actual values of segment noto_00794. The feature maps are schematic:
their shading is the image brightness averaged to the grid of each map (for C, the absolute brightness difference).
"""
import csv
from figstyle import *

SID = 'noto_00794'
LOCAL = '#278b80'                                           # local change along the road


def road_weights():
    m = Image.open(DS / f'masks/road/{SID}.png').convert('L').crop((16, 16, 240, 240)).filter(ImageFilter.MaxFilter(31))
    return (np.asarray(m, float) / 255).reshape(14, 16, 14, 16).mean((1, 3))


def fmap(ax, v, x, y, s, col, z=3, lo=.10, hi=.95):
    n = len(v); cm = LinearSegmentedColormap.from_list('t', [tint(col, lo), tint(col, hi)])
    im = ax.imshow(v, extent=(x, x + s, y, y + s), cmap=cm, vmin=0, vmax=1, zorder=z, interpolation='nearest', aspect='auto')
    clip = rounded(ax, x, y, s, s, .02, fc='none', ec='none'); im.set_clip_path(clip)
    for i in range(1, n):
        ax.plot([x, x + s], [y + i * s / n] * 2, color='white', lw=.35, zorder=z + .1, solid_capstyle='butt')
        ax.plot([x + i * s / n] * 2, [y, y + s], color='white', lw=.35, zorder=z + .1, solid_capstyle='butt')
    rounded(ax, x, y, s, s, .02, fc='none', ec=col, lw=.9, zorder=z + .2)


def stack(ax, v, x, y, s, col, layers=4, d=.042, z=3):
    """Feature map with its channels indicated by layers behind it; returns the right edge."""
    for i in range(layers - 1, 0, -1):
        rounded(ax, x + i * d, y + i * d, s, s, .02, fc=tint(col, .42 - .09 * i), ec='white', lw=.8, zorder=z - .1 * i)
    fmap(ax, v, x, y, s, col, z=z); return x + s + (layers - 1) * d


def vector(ax, x, y, h, col, w=.10, n=8, z=4, seed=0):
    v = np.random.default_rng(seed).uniform(.30, .95, n)[:, None]
    im = ax.imshow(v, extent=(x, x + w, y, y + h), cmap=LinearSegmentedColormap.from_list('t', ['white', col]), vmin=0, vmax=1, zorder=z, interpolation='nearest', aspect='auto')
    im.set_clip_path(rounded(ax, x, y, w, h, .022, fc='none', ec='none'))
    for i in range(1, n):
        ax.plot([x, x + w], [y + i * h / n] * 2, color='white', lw=.45, zorder=z + .1, solid_capstyle='butt')


def line(ax, *pts, col=SLATE, lw=1):
    """Polyline with an arrow head on its last leg."""
    if len(pts) > 2:
        ax.plot(*np.array(pts[:-1]).T, color=col, lw=lw, solid_joinstyle='miter', solid_capstyle='projecting', zorder=2)
    arrow(ax, pts[-2], pts[-1], color=col, lw=lw, scale=8 + (lw > 1), zorder=2)


def main():
    H = 3.10
    fig, ax = canvas(H)
    yg, yl = 2.22, .72                                          # centre lines of the global and local branches
    ym = (yg + yl) / 2; lx, lw_ = 1.98, 3.12
    for y, h, t, col in ((1.66, 1.40, 'Global branch', '#f3f4f9'), (.04, 1.54, 'Local change branch', '#eff6f5')):
        rounded(ax, lx, y, lw_, h, .06, fc=col, ec='none', zorder=0)
        ax.text(lx + .10, y + h - .20, t, fontsize=HEAD, fontweight='bold', color=INK)

    # inputs, and one encoder for both
    c = .90
    for y, kind, name, col in ((yg, 'pre', 'Pre-event', PRE), (yl, 'post', 'Post-event', POST)):
        photo(ax, chip(SID, kind, outline=False), .03, y - c / 2, c, c, edge=col, lw=1.4)
        ax.text(.03 + c / 2, y + c / 2 + .07, name, fontsize=TEXT, color=col, ha='center')
        yi = ym + (.16 if y > ym else -.16)
        line(ax, (.95, y), (1.05, y), (1.05, yi), (1.20, yi), col=col, lw=1.2)
    module(ax, 1.22, ym, .53, .60, 'Shared\nencoder')
    line(ax, (1.765, ym + .16), (1.87, ym + .16), (1.87, yg), (2.10, yg))
    line(ax, (1.765, ym - .16), (1.87, ym - .16), (1.87, yl), (2.10, yl))

    # global branch: F4 -> pooled vectors and their difference
    s4 = .32
    r = stack(ax, cells(SID, 'pre', 7), 2.16, yg + .05, s4, PRE); stack(ax, cells(SID, 'post', 7), 2.16, yg - .47, s4, POST)
    ax.text(r + .06, yg - .01, r'$\mathbf{F}_4$', fontsize=HEAD, color=INK, va='center')
    line(ax, (2.90, yg), (3.24, yg)); ax.text(3.06, yg + .07, 'GAP', fontsize=TEXT, color=MUTED, ha='center')
    h, vx = .60, (3.46, 3.92, 4.38)
    rounded(ax, 3.29, 1.72, 1.36, .88, .05, fc='white', ec='#d5dbe0', lw=.8, zorder=1)
    for i, (x, col, t) in enumerate(zip(vx, (PRE, POST, CHANGE), (r'$\mathbf{f}^{\mathrm{pre}}$', r'$\mathbf{f}^{\mathrm{post}}$', r'$|\Delta\mathbf{f}|$'))):
        vector(ax, x, yg - .28, h, col, seed=i); ax.text(x + .05, yg - .455, t, fontsize=HEAD, color=col, ha='center', va='baseline')
    line(ax, (4.69, yg), (5.33, yg))

    # local branch: 3 x 3 matching of F3 -> change map C -> pooled over the road and over the patch
    s, n = .56, 14; cs = s / n; gx0 = 2.16; gy = (yl + .02, yl - .62)
    fmap(ax, cells(SID, 'pre', 14), gx0, gy[0], s, PRE); fmap(ax, cells(SID, 'post', 14), gx0, gy[1], s, POST)
    q, k = (gx0 + 7 * cs, gy[1] + 8 * cs), (gx0 + 6 * cs, gy[0] + 4 * cs)
    ax.add_patch(Polygon([k, (k[0] + 3 * cs, k[1]), (q[0] + cs, q[1] + cs), (q[0], q[1] + cs)], closed=True, fc=INK, alpha=.16, ec='none', zorder=4.5))
    for dx, e in ((0, 0), (cs, 3 * cs)):
        ax.plot([q[0] + dx, k[0] + e], [q[1] + cs, k[1]], color=INK, lw=.7, zorder=5)
    for (x, y), m in ((q, cs), (k, 3 * cs)):
        ax.add_patch(Rectangle((x, y), m, m, fill=False, ec='white', lw=2.4, zorder=5)); ax.add_patch(Rectangle((x, y), m, m, fill=False, ec=INK, lw=1.1, zorder=5.1))
    ax.text(gx0 + s + .06, yl - .01, r'$\mathbf{F}_3$', fontsize=HEAD, color=INK, va='center')
    line(ax, (2.97, yl), (3.20, yl)); ax.text(3.07, yl + .07, '3×3', fontsize=TEXT, color=MUTED, ha='center')
    d = np.abs(cells(SID, 'post', 14) - cells(SID, 'pre', 14)); d = d / d.max()
    r = stack(ax, d, 3.26, yl - .28, .44, LOCAL)
    ax.text(3.26 + .27, yl + .345, r'$\mathbf{C}$', fontsize=HEAD, color=LOCAL, ha='center')
    yw, gs = .96, .48; gx = r + .19
    ax.text(r + .095, yw - .10, '×', fontsize=12, color=INK, ha='center', va='center')
    fmap(ax, road_weights(), gx, yw - gs / 2, gs, SLATE, lo=.06, hi=1.15)
    ax.text(gx + gs / 2, yw - gs / 2 - .05, 'Road weights', fontsize=TEXT, color=INK, ha='center', va='top')
    wx = 4.65
    for i, (y0, t) in enumerate(((.78, r'$\mathbf{g}^{\mathrm{road}}$'), (.13, r'$\mathbf{g}^{\mathrm{all}}$'))):
        vector(ax, wx, y0, .36, LOCAL, n=5, seed=4 + i); ax.text(wx + .14, y0 + .13, t, fontsize=HEAD, color=LOCAL)
    line(ax, (gx + gs + .03, yw), (wx - .03, yw))
    line(ax, (3.48, yl - .30), (3.48, .25), (wx - .03, .25))
    line(ax, (5.13, yl), (5.33, yl))

    # fusion: concatenated vector z in the order of Equation (7), then the two heads
    zx, zh = 5.38, .385; y = ym - 2.5 * zh - .04
    for i, col in ((5, LOCAL), (4, LOCAL), (2, CHANGE), (0, PRE), (1, POST)):
        vector(ax, zx, y, zh, col, w=.13, n=5, seed=i); y += zh + .02
    ax.text(zx + .065, ym - 2.5 * zh - .13, r'$\mathbf{z}$', fontsize=HEAD, color=INK, ha='center', va='top')

    hx, yp, mx = 5.72, 2.77, 6.535
    line(ax, (zx + .16, ym), (hx - .02, ym)); module(ax, hx, ym, .46, .30, 'Fused')
    line(ax, (vx[1] + .05, yg - .28 + h + .02), (vx[1] + .05, yp), (hx - .02, yp)); module(ax, hx, yp, .46, .30, 'Post', POST)
    line(ax, (hx + .475, ym), (mx - .21, ym)); line(ax, (hx + .475, yp), (mx, yp), (mx, ym + .13))
    rounded(ax, mx - .19, ym - .105, .38, .21, .05, fc='white', ec=SLATE, lw=1, zorder=3)
    ax.text(mx, ym - .005, 'Mean', fontsize=TEXT, ha='center', va='center', color=INK, zorder=4)
    p = next(float(r['prob']) for r in csv.DictReader(open(HERE / 'out/fig11_segment_probabilities.csv', encoding='utf-8')) if r['sample_id'] == SID)
    line(ax, (mx + .20, ym), (mx + .325, ym)); gauge(ax, 6.93, ym - .42, .095, .84, p)
    ax.text(6.977, ym + .46, '$p$', fontsize=HEAD + 1, color=INK, ha='center', va='bottom')
    framed(ax); save(fig, 'Fig2')


if __name__ == "__main__":
    main()
