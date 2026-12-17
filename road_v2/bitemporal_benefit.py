"""What the pre-event image changes in practice (2026-12-17). Reads only saved out-of-fold predictions.

Compares the proposed network with the single-temporal ConvNeXt-T in the spatially blocked cross-validation of
NotoRoadBlock, with the scores of the three seeds averaged per segment (and, for reference, the first seed alone):

1. Among the GSI candidates, i.e. the segments that the slope-failure map alone would send crews to: how many passable
   candidates are inspected before 80, 90 and 95% of the blocked candidates are found.
2. At the population-weighted 80%-recall threshold of each model (Section 4.3): how many verified negatives of each
   kind receive a score above the threshold.
3. The AUROC gain grouped by the year of the pre-event image.
4. The post-event head of the proposed network, which needs no pre-event image at inference, against the separately
   trained single-temporal ConvNeXt-T.

Differences come with 95% block-bootstrap intervals over the 2 km blocks (2000 resamples), as in the manuscript.
Writes road_v2/results_noto/bitemporal_benefit.json.
"""
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_results as pr  # noqa: E402

SRC = 'verified'
PROP, POST = pr.PROP_CFG, 'convnext_post'


def seed_avg(cfg):
    runs = [pr.oof(n, SRC) for n in (cfg, cfg + '_s2', cfg + '_s3')]
    for d in runs[1:]:
        assert (d['id'] == runs[0]['id']).all()
    return dict(runs[0], s=np.mean([d['s'] for d in runs], axis=0)), runs[0]


def take(d, sel):
    return {k: v[sel] for k, v in d.items()}


def clear_before_recall(d, target):
    """Passable candidates ranked at or above the score at which `target` of the blocked candidates are found."""
    c = d['t'] == 'candidate'
    y, s = d['y'][c], d['s'][c]
    pos = np.sort(s[y == 1])[::-1]
    k = int(np.ceil(target * len(pos))) - 1
    thr = pos[k]
    return int(((y == 0) & (s >= thr)).sum())


def threshold_80(d):
    """Score threshold at which the population-weighted ranking reaches 80% recall (pr.screening, Section 4.3)."""
    keep = (d['t'] == 'candidate') | (d['t'] == 'random')
    r = pr.screening(d)[0]
    i = int(np.searchsorted(r, 0.8))
    return np.sort(d['s'][keep])[::-1][i]


def flagged_negatives(d, thr):
    return {k: int(((d['y'] == 0) & (d['t'] == k) & (d['s'] >= thr)).sum()) for k in ('candidate', 'near', 'random')}


def ci(ids, fn):
    lo, hi = pr.block_bootstrap(ids, fn)
    return [float(np.round(lo, 4)), float(np.round(hi, 4))]


def main():
    out = {}
    (pa, pa1), (pb, pb1) = seed_avg(PROP), seed_avg(POST)
    assert (pa['id'] == pb['id']).all()
    ids = pa['id']
    c = pa['t'] == 'candidate'
    out['candidates'] = dict(blocked=int((pa['y'][c] == 1).sum()), passable=int((pa['y'][c] == 0).sum()))

    # 1. passable candidates inspected before a given share of the blocked candidates is found
    out['passable_candidates_inspected'] = {}
    for target in (0.8, 0.9, 0.95):
        row = {}
        for label, a, b in (('seed_mean', pa, pb), ('first_seed', pa1, pb1)):
            na, nb = clear_before_recall(a, target), clear_before_recall(b, target)
            row[label] = dict(proposed=na, single_temporal=nb, difference=na - nb,
                              ci=ci(ids, lambda sel, a=a, b=b, t=target: clear_before_recall(take(a, sel), t)
                                    - clear_before_recall(take(b, sel), t)))
        out['passable_candidates_inspected'][f'{int(target * 100)}%'] = row

    # 2. verified negatives above the population-weighted 80%-recall threshold of each model
    out['negatives_above_80pct_threshold'] = {}
    for label, a, b in (('seed_mean', pa, pb), ('first_seed', pa1, pb1)):
        ta, tb = threshold_80(a), threshold_80(b)
        out['negatives_above_80pct_threshold'][label] = dict(
            proposed=dict(threshold=round(float(ta), 3), **flagged_negatives(a, ta)),
            single_temporal=dict(threshold=round(float(tb), 3), **flagged_negatives(b, tb)))

    # 2b. false alarms near slope failures (candidate-clear and near negatives) above each model's own threshold
    def near_alarms(d):
        thr = threshold_80(d)
        return int(((d['y'] == 0) & np.isin(d['t'], ['candidate', 'near']) & (d['s'] >= thr)).sum())
    for label, a, b in (('seed_mean', pa, pb), ('first_seed', pa1, pb1)):
        na, nb = near_alarms(a), near_alarms(b)
        out['negatives_above_80pct_threshold'][label]['near_slope_failures_difference'] = dict(
            proposed=na, single_temporal=nb, difference=na - nb,
            ci=ci(ids, lambda sel, a=a, b=b: near_alarms(take(a, sel)) - near_alarms(take(b, sel))))

    # 4. post-event head of the proposed network (no pre-event image at inference) vs the single-temporal network
    heads = [pr.oof(n + ':post', SRC) for n in (PROP, PROP + '_s2', PROP + '_s3')]
    ph = dict(heads[0], s=np.mean([d['s'] for d in heads], axis=0))
    out['post_head_vs_single_temporal'] = {}
    for label, a, b in (('seed_mean', ph, pb), ('first_seed', heads[0], pb1)):
        assert (a['id'] == b['id']).all()
        f = lambda sel, a=a, b=b: np.array([pr.roc_auc_score(a['y'][sel], a['s'][sel]) - pr.roc_auc_score(b['y'][sel], b['s'][sel]),
                                            pr.average_precision_score(a['y'][sel], a['s'][sel]) - pr.average_precision_score(b['y'][sel], b['s'][sel]),
                                            pr.auroc_vs(a, 'candidate', sel) - pr.auroc_vs(b, 'candidate', sel)])
        obs = f(np.arange(len(a['y'])))
        lo, hi = pr.block_bootstrap(a['id'], f)
        out['post_head_vs_single_temporal'][label] = {
            m: dict(post_head=round(float(v), 4), gain=round(float(o), 4), ci=[round(float(l), 4), round(float(h), 4)])
            for m, v, o, l, h in zip(('AUROC', 'AUPRC', 'AUROC_candidate_clear'),
                                     (pr.roc_auc_score(a['y'], a['s']), pr.average_precision_score(a['y'], a['s']),
                                      pr.auroc_vs(a, 'candidate')), obs, lo, hi)}

    # 3. AUROC gain (seed means) by year of the pre-event image
    year = np.array([pr.SAMPLES[i]['pre_date'][:4] for i in ids])
    groups = {'2022': year == '2022', '2021': year == '2021', '2020': year == '2020',
              '2010 or 2014': np.isin(year, ['2010', '2014'])}
    out['gain_by_pre_event_year'] = {}
    for g, m in groups.items():
        sub_a, sub_b = take(pa, m), take(pb, m)
        row = dict(segments=int(m.sum()), blocked=int(sub_a['y'].sum()),
                   passable_candidates=int(((sub_a['y'] == 0) & (sub_a['t'] == 'candidate')).sum()))
        for kind in ('all', 'candidate'):
            try:
                obs = pr.auroc_vs(sub_a, kind) - pr.auroc_vs(sub_b, kind)
                row[kind] = dict(gain=round(float(obs), 4),
                                 ci=ci(sub_a['id'], lambda sel, k=kind: pr.auroc_vs(sub_a, k, sel) - pr.auroc_vs(sub_b, k, sel)))
            except ValueError:
                row[kind] = None
        out['gain_by_pre_event_year'][g] = row

    p = HERE / 'results_noto' / 'bitemporal_benefit.json'
    p.write_text(json.dumps(out, indent=1), encoding='utf-8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
