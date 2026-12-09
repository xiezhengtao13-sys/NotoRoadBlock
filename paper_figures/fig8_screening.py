"""Figure 8 (network-level screening) redrawn at the printed width (advisor figure-font comment, 2026-11-25).

Same curves as repo/road_v2/paper_results.py fig_screening (saved out-of-fold probabilities, population weighting);
6.3 in wide, text 8.5 pt or larger, and plain tick labels (0.1, 1, 10, 100) instead of small powers of ten.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'road_v2'))
import paper_results as pr  # noqa: E402  (reads results_noto/*.csv; no images needed)

plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
                     'legend.fontsize': 8.5})
src = 'verified'
curves = [(pr.oof(pr.PROP_CFG, src), 'Proposed network', pr.RED, '-'),
          (pr.oof('convnext_post', src), 'ConvNeXt-T fine-tuned, post', pr.ORANGE, '--')]
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.85))
prev = None
for d, name, col, ls in curves:
    r, sh, prc, prev, _, _ = pr.screening(d)
    axes[0].plot(sh * 100, r * 100, color=col, lw=1.6, ls=ls, label=name)
    axes[1].plot(r * 100, prc * 100, color=col, lw=1.6, ls=ls)
xr = np.logspace(-1, 2, 200)
axes[0].plot(xr, xr, color=pr.GREY, ls=':', lw=0.9, label='Random inspection')
axes[0].set_xscale('log'); axes[0].set_xlim(0.1, 100); axes[0].set_ylim(0, 100)
axes[0].xaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
axes[0].xaxis.set_major_formatter(FixedFormatter(['0.1', '1', '10', '100']))
axes[0].xaxis.set_minor_locator(NullLocator())
axes[0].set_xlabel('Share of road segments inspected (%)'); axes[0].set_ylabel('Blocked segments found (%)')
handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.02))
axes[1].set_xlabel('Recall (%)'); axes[1].set_ylabel('Precision (%)'); axes[1].set_ylim(0, 100)
axes[1].axhline(prev * 100, color=pr.GREY, ls=':', lw=0.9)
axes[1].text(2, prev * 100 + 2.5, 'random inspection', fontsize=8.5, color=pr.GREY)
fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=2.0)
fig.savefig(HERE / 'out' / 'Fig8.pdf', facecolor='white')
fig.savefig(HERE / 'out' / 'Fig8.png', dpi=300, facecolor='white')
print('saved Fig8; prevalence %.2f%%' % (prev * 100))
