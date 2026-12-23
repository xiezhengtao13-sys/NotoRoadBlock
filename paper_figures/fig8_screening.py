"""Figure 8 (network-level screening), 2026-12-23.

Same curves as road_v2/paper_results.py fig_screening (saved out-of-fold probabilities, population weighting);
drawn at the printed width, with plain tick labels (0.1, 1, 10, 100) instead of small powers of ten.
"""
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from figstyle import *
from results_io import pr

src = 'verified'
curves = [(pr.oof(pr.PROP_CFG, src), 'Proposed', RED, '-'),
          (pr.oof('convnext_post', src), 'Single-temporal', POST, '--')]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.55))
fig.subplots_adjust(left=.075, right=.975, top=.955, bottom=.175, wspace=.24)
for d, name, col, ls in curves:
    r, sh, prc, prev, _, _ = pr.screening(d)
    axes[0].plot(sh * 100, r * 100, color=col, lw=1.8, ls=ls, label=name, zorder=3)
    axes[1].plot(r * 100, prc * 100, color=col, lw=1.8, ls=ls, zorder=3)
xr = np.logspace(-1, 2, 200)
axes[0].plot(xr, xr, color=MUTED, ls=':', lw=1.2, label='Random'); axes[1].axhline(prev * 100, color=MUTED, ls=':', lw=1.2)
axes[0].set_xscale('log'); axes[0].set_xlim(.1, 100)
axes[0].xaxis.set_major_locator(FixedLocator([.1, 1, 10, 100])); axes[0].xaxis.set_major_formatter(FixedFormatter(['0.1', '1', '10', '100']))
axes[0].xaxis.set_minor_locator(NullLocator())
axes[0].set_xlabel('Segments inspected (%)'); axes[0].set_ylabel('Blocked segments found (%)')
axes[1].set_xlabel('Blocked segments found (%)'); axes[1].set_ylabel('Precision (%)'); axes[1].set_xlim(0, 100)
for ax in axes:
    ax.set_ylim(0, 102); ax.set_yticks([0, 25, 50, 75, 100]); ax.grid(color='#e6eaed', lw=.7); ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False); ax.spines[['left', 'bottom']].set_color(LINE)
    ax.tick_params(labelsize=TEXT, color=LINE); ax.xaxis.label.set(size=HEAD - .5, color=INK); ax.yaxis.label.set(size=HEAD - .5, color=INK)
axes[1].legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=TEXT, loc='upper right', handlelength=2)
save(fig, 'Fig8'); print('prevalence %.2f%%' % (prev * 100))
