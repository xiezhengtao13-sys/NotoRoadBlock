"""Verify saved evaluation outputs without retraining or downloading imagery."""
from pathlib import Path
import csv, json, math, zipfile
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / 'road_v2/dataset_noto2024_v0'
RES = ROOT / 'road_v2/results_noto'
def read(path):
    with open(path, encoding='utf-8-sig') as handle: return list(csv.DictReader(handle))

samples = {r['sample_id']: r for r in read(DS / 'samples.csv')}
labels = {r['sample_id']: r for r in read(DS / 'labels_verified.csv')}
final = {s: r for s, r in labels.items() if int(r['label']) >= 0}
assert len(final) == 2750 and sum(int(r['label']) for r in final.values()) == 671
block_folds = {}
for sid in final:
    sample = samples[sid]; block, fold = sample['block_id'], sample['fold']
    assert sample['tunnel'] == '0' and sample['post_event_road'] == '0' and sample['post_date']
    assert block not in block_folds or block_folds[block] == fold
    block_folds[block] = fold
assert set(block_folds.values()) == {'0', '1', '2', '3', '4'}
checked = []
models = {}
for path in sorted(RES.glob('oof_ft_*verified*.csv')):
    if path.stem.endswith('_heads'): continue
    rows = read(path); ids = [r['sample_id'] for r in rows]
    assert len(set(ids)) == len(ids) and set(ids) == set(final), path.name
    for row in rows:
        assert row['label'] == final[row['sample_id']]['label']
        assert row['sample_type'] == samples[row['sample_id']]['sample_type']
        score = float(row['score']); assert math.isfinite(score) and 0 <= score <= 1
        if path.stem.endswith('_loro'): assert row['group'] == samples[row['sample_id']]['region']
        else: assert row['group'] == samples[row['sample_id']]['fold']
    y = np.array([int(r['label']) for r in rows]); score = np.array([float(r['score']) for r in rows])
    folds = [sorted(set(r['group'] for r in rows))][0]
    per = []
    for fold in folds:
        idx = np.array([r['group'] == fold for r in rows]); per.append((roc_auc_score(y[idx],score[idx]), average_precision_score(y[idx],score[idx])))
    model = {'pooled_AUROC': float(roc_auc_score(y, score)), 'pooled_AUPRC': float(average_precision_score(y,score)),
             'fold_mean_AUROC': float(np.mean(per,axis=0)[0]), 'fold_mean_AUPRC': float(np.mean(per,axis=0)[1])}
    result_file = RES / path.name.replace('oof_ft_', 'ft_').replace('.csv', '.json')
    if result_file.exists():
        saved = json.loads(result_file.read_text(encoding='utf-8'))['folds']
        assert abs(saved['AUROC_mean'] - model['fold_mean_AUROC']) < .001
        assert abs(saved['AUPRC_mean'] - model['fold_mean_AUPRC']) < .001
    heads_file = path.with_name(path.stem + '_heads.csv')
    if heads_file.exists():
        heads = {r['sample_id']: r for r in read(heads_file)}
        assert set(heads) == set(final)
        for row in rows:
            head = heads[row['sample_id']]
            assert abs(float(row['score']) - (float(head['score_fused'])+float(head['score_post']))/2) < .00002
    checked.append(path.name); models[path.stem] = model
with zipfile.ZipFile(ROOT / 'data/noto_masks.zip') as archive:
    assert archive.testzip() is None
    mask_names = set(archive.namelist())
    for sid in final:
        for kind in ('road', 'slide_aerial', 'slide_lidar'): assert f'masks/{kind}/{sid}.png' in mask_names
# Hokkaido test set (experiment E7): labels, scores and the reported metrics
HK, HKRES = ROOT / 'road_v2/dataset_hokkaido2018_v0', ROOT / 'road_v2/results_hokkaido'
hk_samples = {r['sample_id']: r for r in read(HK / 'samples.csv')}
hk_labels = {r['sample_id']: r for r in read(HK / 'labels_verified.csv')}
hk_scores = {r['sample_id']: r for r in read(HKRES / 'scores.csv')}
assert set(hk_labels) == set(hk_scores) == {s for s, r in hk_samples.items() if r['pre_layer'] and r['post_layer']}
hk_final = [s for s in hk_samples if s in hk_labels and int(hk_labels[s]['label']) >= 0]
assert len(hk_final) == 726 and sum(int(hk_labels[s]['label']) for s in hk_final) == 155
for s in hk_final:  # blocked segments are confirmed candidates; reviewed segments keep their answer
    label, row = int(hk_labels[s]['label']), hk_labels[s]
    assert label == 0 or hk_samples[s]['sample_type'] == 'candidate'
    assert row['in_review'] == hk_samples[s]['in_review'] and (row['in_review'] == '0' or row['review_label'] in ('blocked', 'clear'))
for row in hk_scores.values():
    assert abs(float(row['score_proposed']) - (float(row['score_fused']) + float(row['score_posthead'])) / 2) < .00002
saved = json.loads((HKRES / 'metrics.json').read_text(encoding='utf-8'))
y = np.array([int(hk_labels[s]['label']) for s in hk_final])
hk_models = {}
for k in ('proposed', 'post'):
    score = np.array([float(hk_scores[s][f'score_{k}']) for s in hk_final])
    hk_models[k] = {'AUROC': float(roc_auc_score(y, score)), 'AUPRC': float(average_precision_score(y, score))}
    for metric, value in hk_models[k].items(): assert abs(value - saved['models'][k][metric]) < 1e-9, (k, metric)
with zipfile.ZipFile(ROOT / 'data/hokkaido_masks.zip') as archive:
    assert archive.testzip() is None
    assert {f'masks/road/{s}.png' for s in hk_samples} <= set(archive.namelist())
summary = {'final_segments': len(final), 'blocked': 671, 'clear': 2079, 'spatial_blocks': len(block_folds),
           'checked_oof_files': len(checked), 'models': models,
           'hokkaido': {'scored_segments': len(hk_scores), 'evaluated_segments': len(hk_final), 'blocked': int(y.sum()),
                        'models': hk_models}}
(ROOT / 'audit_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k not in ('models', 'hokkaido')}, indent=2))
print('Hokkaido:', json.dumps(summary['hokkaido']))
print('Proposed:', json.dumps(models['oof_ft_convnext_siamese_v2_verified']))
