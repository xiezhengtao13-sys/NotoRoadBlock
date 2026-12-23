"""Shared style of the manuscript figures (2026-12-23): one typeface, one palette, few words.

Colours carry one meaning in every figure: PRE and POST for the two acquisitions, CHANGE for their comparison,
RED for blocked segments and the proposed network, BLUE for clear segments. Diagrams are drawn in inches at the
printed width, so font sizes are the printed sizes.
"""
import os, sys, time, urllib.error, urllib.request
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, Polygon
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
ROAD = HERE.parent / 'road_v2'
DS = ROAD / 'dataset_noto2024_v0'
FIGS = HERE / 'out'; FIGS.mkdir(exist_ok=True)
CACHE = HERE / 'tile_cache'; CACHE.mkdir(exist_ok=True)
# OSM roads and GSI polygons (Figures 3 and 4 only); see docs/data_sources.md. NOTO_EXTERNAL can point to another folder.
EXT = Path(os.environ.get('NOTO_EXTERNAL', ROAD / 'external'))
sys.path.insert(0, str(ROAD))
from paper_plot_style import apply_fonts  # noqa: E402
apply_fonts()

W = 7.09                                  # text width of the manuscript, inches (180 mm)
INK, MUTED, LINE = '#1f2a33', '#66727c', '#9aa5ad'
PRE, POST, CHANGE = '#2f6fb0', '#d9822b', '#7b5ea7'
RED, BLUE = '#c0392b', '#2f6fb0'
OUTLINE = '#ff2bd6'
PROB = LinearSegmentedColormap.from_list('prob', ['#fff5b1', '#fdae61', '#f46d43', '#d73027', '#7f0000'])
HEAD, TEXT = 9.5, 8.5


def canvas(h, w=W):
    """Axes in inches: 1 data unit = 1 printed inch."""
    fig = plt.figure(figsize=(w, h), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, w), ylim=(0, h)); ax.axis('off')
    return fig, ax


def tile(layer, z, x, y):
    """One GSI map tile as an RGBA image, read from tile_cache or downloaded; None where GSI has no tile."""
    p = CACHE / f'{layer}_{z}_{x}_{y}.png'
    if not p.exists():
        req = urllib.request.Request(f'https://cyberjapandata.gsi.go.jp/xyz/{layer}/{z}/{x}/{y}.png',
                                     headers={'User-Agent': 'NotoRoadBlock-research-reconstruction/1.0'})
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                p.write_bytes(r.read())
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            raise
        time.sleep(.05)
    return Image.open(p).convert('RGBA')


def head(ax, x, y, letter, title):
    ax.text(x, y, f'({letter})', fontsize=HEAD, fontweight='bold', color=INK, ha='left', va='baseline')
    ax.text(x + .25, y, title, fontsize=HEAD, color=INK, ha='left', va='baseline')


def arrow(ax, a, b, color=INK, lw=1.1, scale=9, **k):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=scale, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, joinstyle='miter', **k))


def picture(ax, img, x, y, w, h, edge='white', lw=.8, z=3):
    ax.imshow(img, extent=(x, x + w, y, y + h), zorder=z, interpolation='lanczos', aspect='auto')
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=edge, lw=lw, zorder=z + .1))


def chip(sid, kind, outline=True, ds=DS):
    """Image patch with the target segment outlined (same 20 m corridor as the examples figure), at 3x for clean edges."""
    im = Image.open(ds / 'chips' / kind / f'{sid}.jpg').convert('RGB')
    if not outline:
        return np.array(im)
    big = np.array(im.resize((768, 768), Image.LANCZOS))
    m = Image.open(ds / 'masks/road' / f'{sid}.png').convert('L').filter(ImageFilter.MaxFilter(15))
    m = m.resize((768, 768), Image.BICUBIC).filter(ImageFilter.GaussianBlur(4)).point(lambda v: 255 if v > 127 else 0)
    e = (np.array(m) > 0) & ~(np.array(m.filter(ImageFilter.MinFilter(11))) > 0)
    big[e] = (255, 43, 214)
    return big


def finish(ax):
    """imshow resets the limits of the inch canvas."""
    w, h = ax.figure.get_size_inches(); ax.set(xlim=(0, w), ylim=(0, h)); ax.set_aspect('auto')



def framed(ax, top=.12, side=.13, bottom=.12):
    """Close a diagram (Figures 1, 2 and 4) with a light grey frame; the margins, in inches, are added around the drawing."""
    w, h = ax.figure.get_size_inches()
    ax.figure.set_size_inches(w + 2 * side, h + top + bottom)
    ax.set(xlim=(-side, w + side), ylim=(-bottom, h + top)); ax.set_aspect('auto')
    e = .012
    ax.add_patch(Rectangle((-side + e, -bottom + e), w + 2 * (side - e), h + top + bottom - 2 * e, fill=False, ec='#cdd3d8', lw=.9, joinstyle='miter', zorder=0))


def save(fig, name):
    fig.savefig(FIGS / f'{name}.pdf', dpi=300, facecolor='white')
    fig.savefig(FIGS / f'{name}.png', dpi=300, facecolor='white')
    plt.close(fig); print('saved', name)


# ---- shared elements of the two network figures (Figures 1 and 2) ----
from matplotlib.patches import FancyBboxPatch  # noqa: E402
SLATE, PANEL = '#4a5763', '#f4f6f8'


def tint(c, a):
    r = np.array(matplotlib.colors.to_rgb(c)); return tuple(1 - (1 - r) * a)


def rounded(ax, x, y, w, h, r=.05, **k):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', **k); ax.add_patch(p); return p


def photo(ax, img, x, y, w, h, r=.05, edge=None, lw=1.2, z=3):
    """Picture with rounded corners; returns the clip patch for anything drawn on top of it."""
    im = ax.imshow(img, extent=(x, x + w, y, y + h), zorder=z, interpolation='lanczos', aspect='auto')
    clip = rounded(ax, x, y, w, h, r, fc='none', ec='none'); im.set_clip_path(clip)
    if edge:
        rounded(ax, x, y, w, h, r, fc='none', ec=edge, lw=lw, zorder=z + .5)
    return clip


def gauge(ax, x, y, w, h, p, z=3):
    """Probability scale from 0 to 1 with the value of one segment marked."""
    im = ax.imshow(np.linspace(1, 0, 256)[:, None], extent=(x, x + w, y, y + h), cmap=PROB, vmin=0, vmax=1, zorder=z, aspect='auto')
    im.set_clip_path(rounded(ax, x, y, w, h, .03, fc='none', ec='none'))
    yp = y + h * p
    ax.add_patch(Polygon([(x - .025, yp), (x - .095, yp + .042), (x - .095, yp - .042)], closed=True, fc=INK, ec='none', zorder=z + 1))
    return yp


def cells(sid, kind, n):
    """Central 224 x 224 window of a patch, averaged to n x n and scaled to 0..1."""
    g = np.asarray(Image.open(DS / f'chips/{kind}/{sid}.jpg').convert('L').crop((16, 16, 240, 240)), float)
    g = g.reshape(n, 224 // n, n, 224 // n).mean((1, 3)); return (g - g.min()) / (g.max() - g.min())


def module(ax, x, y, w, h, text, col=SLATE, z=3):
    """Learned part of the network: a small rounded box with its name; (x, y) is the middle of the left side."""
    rounded(ax, x, y - h / 2, w, h, .05, fc=tint(col, .12), ec=col, lw=1, zorder=z)
    ax.text(x + w / 2, y - .005, text, fontsize=TEXT, color=INK, ha='center', va='center', linespacing=1.15, zorder=z + 1)
