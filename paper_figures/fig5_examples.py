"""Figure 5 (dataset examples), 2026-12-23: one heading per column and row; dates and road classes are given in the text."""
import csv
from figstyle import *

SAMPLES = [('noto_00794', 1), ('noto_00028', 1), ('noto_00999', 1), ('noto_00796', 0), ('noto_02759', 0)]
rows = {r['sample_id']: r for r in csv.DictReader(open(DS / 'samples.csv', encoding='utf-8-sig'))}
labels = {r['sample_id']: int(r['label']) for r in csv.DictReader(open(DS / 'labels_verified.csv', encoding='utf-8-sig'))}
assert all(labels[s] == y for s, y in SAMPLES)
x0, g, gap = .24, .05, .16                                     # gap separates the blocked from the clear segments
c = (W - x0 - .03 - 3 * g - gap) / 5
H = 3 * c + 2 * g + .30
fig, ax = canvas(H)
for j, (sid, y) in enumerate(SAMPLES):
    x = x0 + j * (c + g) + (gap - g if j > 2 else 0)
    ax.text(x, H - .20, f'({"abcde"[j]})', fontsize=HEAD, fontweight='bold', color=INK)
    ax.text(x + .25, H - .20, 'Blocked' if y else 'Clear', fontsize=HEAD, color=RED if y else BLUE)
    for i, kind in enumerate(('pre', 'post', 'post_apr')):
        picture(ax, chip(sid, kind), x, H - .30 - (i + 1) * c - i * g, c, c, edge='none', lw=0)
    print(sid, y, rows[sid]['highway'], *(rows[sid][k] for k in ('pre_date', 'post_date', 'post_apr_date')))
for i, t in enumerate(('Pre-event', 'Post-event', 'Later')):
    ax.text(.12, H - .30 - (i + .5) * c - i * g, t, rotation=90, fontsize=HEAD, color=INK, ha='center', va='center')
finish(ax); save(fig, 'Fig5')
