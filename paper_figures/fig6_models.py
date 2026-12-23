"""Figure 6 (model comparison), 2026-12-23: means and standard deviations as points, grouped as in Table 4."""
from figstyle import *
from results_io import pr

rows, _ = pr.collect('verified'); by = {r['name']: r for r in rows}
GROUPS = [('No deep features', '#7a858e', [('Road class only (no image)', 'Road class'), ('Colour statistics, post', 'Colour statistics')]),
          ('Frozen features', BLUE, [('ConvNeXt-T frozen, post', 'ConvNeXt-T'), ('DINOv2-B frozen, post', 'DINOv2-B'),
                                     ('DINOv2-B frozen, post, road-pooled', 'DINOv2-B, road'),
                                     ('DINOv2-B frozen, pre + post, road-pooled', 'DINOv2-B, pre + post, road'),
                                     ('DINOv2-B frozen, road change only (pre vs. post)', 'DINOv2-B, change'),
                                     ('DINOv2-B frozen, post, road-pooled + road change', 'DINOv2-B, road + change')]),
          ('Single-temporal', POST, [('ResNet-50 fine-tuned, post', 'ResNet-50'), ('Swin-T fine-tuned, post', 'Swin-T'),
                                     ('ConvNeXt-T fine-tuned, post', 'ConvNeXt-T'),
                                     ('ConvNeXt-T fine-tuned, post + road mask', 'ConvNeXt-T, road mask')]),
          ('Bi-temporal', RED, [(pr.GLOBAL, 'Conventional Siamese'), (pr.PROPOSED, 'Proposed network')])]
assert sum(len(g[2]) for g in GROUPS) == len(rows)
fig, axes = plt.subplots(1, 2, figsize=(W, 3.75), sharey=True)
fig.subplots_adjust(left=.375, right=.99, top=.925, bottom=.075, wspace=.10)
y, ticks = 0, []
for name, col, items in GROUPS:
    top = y
    for key, lab in items:
        r = by[key]; bold = key == pr.PROPOSED
        for ax, m in zip(axes, ('AUROC', 'AUPRC')):
            v, e = r[f'{m}_mean'], r[f'{m}_sd']
            ax.errorbar(v, -y, xerr=e, fmt='o', ms=6 if bold else 4.8, color=col, lw=1.3, capsize=0, zorder=3)
            ax.text(1.115 if m == 'AUROC' else 1.13, -y, f'{v:.2f}', fontsize=TEXT, color=INK, ha='right', va='center', fontweight='bold' if bold else 'normal')
        axes[0].text(-.03, -y, lab, transform=axes[0].get_yaxis_transform(), fontsize=TEXT, color=INK, ha='right', va='center',
                     fontweight='bold' if bold else 'normal')
        y += 1
    axes[0].text(-1.02, -(top + y - 1) / 2, name, transform=axes[0].get_yaxis_transform(), fontsize=TEXT, color=col,
                 fontweight='bold', ha='center', va='center', rotation=0)
    y += .55
for ax, m, ch in zip(axes, ('AUROC', 'AUPRC'), (.5, rows[0]['chance_AUPRC_mean'])):
    ax.set(xlim=(.45 if m == 'AUROC' else .2, 1.12 if m == 'AUROC' else 1.135), ylim=(-y + 1, .7)); ax.set_yticks([])
    ax.axvline(ch, color=MUTED, ls=(0, (3, 3)), lw=.9, zorder=1)
    ax.spines['bottom'].set_bounds(ax.get_xlim()[0], 1)
    ax.set_title(m, fontsize=HEAD, fontweight='bold', color=INK, pad=5)
    ax.grid(axis='x', color='#e6eaed', lw=.7); ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.spines['bottom'].set_color(LINE)
    ax.tick_params(axis='x', labelsize=TEXT, color=LINE)
axes[0].set_xticks([.5, .6, .7, .8, .9, 1]); axes[1].set_xticks([.2, .4, .6, .8, 1])
axes[0].text(.507, -y + 1.1, 'chance', fontsize=TEXT, color=MUTED, va='bottom')
save(fig, 'Fig6')
