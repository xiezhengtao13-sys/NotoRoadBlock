"""Figure 1 (framework overview), 2026-12-14 layout for the 180 mm text width of the BEE manuscript.

Based on repo/road_v2/paper_revision/nh_figures.py workflow(): same four panels and the same GSI image pair, drawn on a
6.7 in canvas (printed at about 1.07x) so that the lettering prints at about 9-10 pt, with wider boxes so that no label
touches a box edge.
"""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
from matplotlib.collections import LineCollection
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'road_v2'
sys.path.insert(0, str(ROOT))
from paper_plot_style import apply_fonts  # noqa: E402
apply_fonts()
INK, BLUE = '#18384b', '#326d9a'
TITLE_FS, TEXT_FS, BOX_FS = 9.5, 9, 9


def main():
    fig = plt.figure(figsize=(6.7, 2.95))
    gap = .04
    widths = [.215, .215, .27, .18]
    lefts = np.cumsum([0] + [w + gap for w in widths[:-1]])
    axs = [fig.add_axes([l, 0, w, 1]) for l, w in zip(lefts, widths)]
    titles = ['(a) Road\nsegments', '(b) Paired\ninputs', '(c) Siamese\nnetwork', '(d) Inspection\nranking']
    for ax, title in zip(axs, titles):
        ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
        ax.text(.5, .985, title, ha='center', va='top', fontsize=TITLE_FS, fontweight='bold', color=INK, linespacing=1.15)

    ax = axs[0]
    ax.add_patch(Rectangle((.03, .22), .94, .58, fc='#eef3e8', ec='#d3ddd0', lw=.7))
    for pts in [[(.08, .70), (.27, .40), (.55, .51), (.89, .29)], [(.22, .25), (.39, .50), (.65, .67), (.91, .74)]]:
        ax.plot(*np.array(pts).T, lw=8, color='white', solid_capstyle='round')
        ax.plot(*np.array(pts).T, lw=1.6, color='#6f7e81')
    pts = np.array([[.08, .70], [.15, .59], [.21, .495], [.27, .40], [.40, .45], [.55, .51], [.69, .43], [.89, .29]])
    ax.scatter(*pts.T, s=15, facecolor=BLUE, edgecolor='white', linewidth=.5, zorder=4)
    ax.text(.5, .095, 'Divide mapped roads\ninto 50 m segments', ha='center', va='center', fontsize=TEXT_FS, color=INK)

    ax = axs[1]
    for phase, x, label in [('pre', .02, 'Pre-event'), ('post', .52, 'Post-event')]:
        a = ax.inset_axes([x, .47, .46, .30])
        a.imshow(Image.open(ROOT / f'dataset_noto2024_v0/chips/{phase}/noto_00794.jpg')); a.axis('off')
        ax.text(x + .23, .785, label, ha='center', va='bottom', fontsize=TEXT_FS - .5, color=INK)
    a = ax.inset_axes([.31, .21, .38, .21])
    a.imshow(Image.open(ROOT / 'dataset_noto2024_v0/masks/road/noto_00794.png'), cmap='gray', vmin=0, vmax=255); a.axis('off')
    ax.text(.5, .095, 'Road-centred patches\nand a target-road mask', ha='center', va='center', fontsize=TEXT_FS, color=INK)

    ax = axs[2]
    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=.008,rounding_size=.02', fc=fc, ec=BLUE, lw=.7))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=BOX_FS, color=INK, linespacing=1.3)
    def arr(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=8, lw=.8, color=INK))
    box(.12, .64, .76, .15, 'Shared image\nencoder', '#edf4f9')
    box(.02, .375, .45, .17, 'Global\nfeatures', '#edf4f9')
    box(.53, .375, .45, .17, 'Local road\nchange', '#ecf8f5')
    arr((.35, .632), (.25, .553)); arr((.65, .632), (.755, .553))
    box(.12, .14, .76, .15, 'Blockage\nprobability', '#fff4e4')
    arr((.245, .367), (.38, .298)); arr((.755, .367), (.62, .298))

    ax = axs[3]
    pts = np.array([[.12, .74], [.30, .645], [.44, .49], [.60, .395], [.80, .30], [.93, .235]])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    ax.add_collection(LineCollection(segs, colors=['#f6c76a', '#e68847', '#bb352f', '#df6840', '#f2b55f'],
                                     linewidths=6, zorder=2))
    ax.scatter(*pts.T, s=15, color='white', edgecolor='#7f8c8d', linewidth=.6, zorder=3)
    ax.annotate('Inspect first', xy=(.52, .45), xytext=(.62, .70), fontsize=TEXT_FS - .5, ha='center', color=INK,
                arrowprops={'arrowstyle': '->', 'lw': .8, 'color': INK})
    ax.text(.5, .095, 'Rank segments for\nfollow-up inspection', ha='center', va='center', fontsize=TEXT_FS, color=INK)

    for i in range(3):
        x = lefts[i] + widths[i] + gap / 2
        fig.add_artist(FancyArrowPatch((x - .011, .50), (x + .011, .50), transform=fig.transFigure,
                                       arrowstyle='-|>', mutation_scale=8, lw=.8, color=INK))
    (HERE / 'out').mkdir(exist_ok=True)
    out = HERE / 'out' / 'Fig1.pdf'
    fig.savefig(out, bbox_inches='tight', pad_inches=.04, facecolor='white')
    fig.savefig(out.with_suffix('.png'), dpi=600, bbox_inches='tight', pad_inches=.04, facecolor='white')
    plt.close(fig)
    print('saved', out)


if __name__ == '__main__':
    main()
