"""Figures 9 and 10 (detections, false alarms, misses), 2026-12-23: the same segments as before (seeded draws recorded in
paper_results.fig_examples and results_hokkaido/fig_examples_provenance.json); one heading per column, score inside the patch."""
import json
from figstyle import *
from results_io import pr

HK = ROAD / 'dataset_hokkaido2018_v0'


def noto():
    d = pr.oof(pr.PROP_CFG, 'verified')
    rows = [(i, int(y), float(s)) for i, y, s in zip(d['id'], d['y'], d['s'])]
    rng = np.random.default_rng(3)
    pick = lambda c: [c[i] for i in sorted(rng.choice(len(c), 2, replace=False))]
    g = [pick([r for r in rows if r[1] == 1 and r[2] > .9]), pick([r for r in rows if r[1] == 0 and r[2] > .8]),
         pick([r for r in rows if r[1] == 1 and r[2] < .2])]
    g[1][1] = next(r for r in rows if r[0] == 'noto_01082')
    return [[(r[0], r[2]) for r in q] for q in g]


def hokkaido():
    p = json.loads((ROAD / 'results_hokkaido/fig_examples_provenance.json').read_text(encoding='utf-8'))
    return [[(r['sample_id'], r['score']) for r in p if r['row'] == i] for i in (1, 2, 3)]


def draw(groups, ds, name):
    x0, g, gap = .24, .05, .18
    c = (W - x0 - .03 - 2 * g - gap) / 4; H = 3 * c + 2 * g + .26
    fig, ax = canvas(H)
    xs = [x0, x0 + c + g, x0 + 2 * c + g + gap, x0 + 3 * c + 2 * g + gap]
    for x, t in zip(xs, ('Pre-event', 'Post-event') * 2):
        ax.text(x + c / 2, H - .17, t, fontsize=HEAD, color=INK, ha='center')
    for i, (t, items) in enumerate(zip(('Detected', 'False alarm', 'Missed'), groups)):
        y = H - .26 - (i + 1) * c - i * g
        ax.text(.12, y + c / 2, t, rotation=90, fontsize=HEAD, color=INK, ha='center', va='center')
        for j, (sid, p) in enumerate(items):
            for k, kind in enumerate(('pre', 'post')):
                picture(ax, chip(sid, kind, ds=ds), xs[2 * j + k], y, c, c, edge='none', lw=0)
            ax.text(xs[2 * j + 1] + c - .06, y + .07, f'$p$ = {p:.2f}', fontsize=TEXT, color=INK, ha='right', va='bottom', zorder=6,
                    bbox=dict(boxstyle='square,pad=.22', fc='white', ec='none', alpha=.92))
            print(name, t, sid, round(p, 2))
    finish(ax); save(fig, name)


draw(noto(), DS, 'Fig9'); draw(hokkaido(), HK, 'Fig10')
