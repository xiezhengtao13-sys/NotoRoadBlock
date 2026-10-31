"""Second-event evaluation on the 2018 Hokkaido Eastern Iburi test set: networks trained on all NotoRoadBlock segments
(train_full_noto.py), applied without any Hokkaido training (score_event.py).

Labels: dataset_hokkaido2018_v0/labels_verified.csv (merge_hokkaido_review.py, the NotoRoadBlock rule of
merge_review.py): blocked = candidate confirmed blocked by the blind review; clear = reviewed clear, or a non-candidate
segment outside the review sample; excluded (label < 0) = undeterminable and non-candidate segments judged obstructed. Differences between models: block bootstrap over 2 km blocks (2000 resamples).
Screening: candidate and random strata reweighted to the population (53,692 segments, 1,153 candidates).

Usage (sam3 env): python -I road_v2/eval_hokkaido.py
Writes results_hokkaido/metrics.json.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
DS, RES = ROOT / "dataset_hokkaido2018_v0", ROOT / "results_hokkaido"
POPULATION, POP_CANDIDATES = 53692, 1153
TAU = {"proposed": 0.6277, "fused": 0.6277, "posthead": 0.6277, "post": 0.58936}  # 80%-recall thresholds from Noto CV
MODELS = ("proposed", "fused", "posthead", "post")


def main() -> int:
    lab = {r["sample_id"]: int(r["label"]) for r in csv.DictReader(open(DS / "labels_verified.csv", encoding="utf-8"))}
    meta = {r["sample_id"]: r for r in csv.DictReader(open(DS / "samples.csv", encoding="utf-8"))}
    sc = {r["sample_id"]: r for r in csv.DictReader(open(RES / "scores.csv", encoding="utf-8"))}
    ids, y, t = [], [], []
    for i, m in meta.items():
        if i not in sc or lab.get(i, -9) < 0:
            continue  # no chips, undeterminable, not reviewed, or obstruction not attributable to a mapped slope failure
        ids.append(i); y.append(lab[i]); t.append(m["sample_type"])
    y, t = np.array(y), np.array(t)
    s = {k: np.array([float(sc[i][f"score_{k}"]) for i in ids]) for k in MODELS}
    lat, lon = np.array([float(meta[i]["lat"]) for i in ids]), np.array([float(meta[i]["lon"]) for i in ids])
    bx = (6371000 * np.cos(np.radians(42.7)) * np.radians(lon - 141.9) // 2000).astype(int)
    by = (6371000 * np.radians(lat - 42.7) // 2000).astype(int)
    blocks = np.array([f"{a}_{b}" for a, b in zip(bx, by)])

    def vs(k, kind, sel):
        m = sel & ((y == 1) | ((y == 0) & (t == kind)))
        return roc_auc_score(y[m], s[k][m])

    def screening(k, sel, target=0.8):
        m = sel & ((t == "candidate") | (t == "random"))
        w = np.where(t[m] == "candidate", POP_CANDIDATES / (t[m] == "candidate").sum(), (POPULATION - POP_CANDIDATES) / (t[m] == "random").sum())
        o = np.argsort(-s[k][m]); yy, ww = y[m][o], w[o]
        rec = np.cumsum(ww * yy) / (ww * yy).sum(); share = np.cumsum(ww) / ww.sum()
        return float(share[int(np.searchsorted(rec, target))] * 100)

    allsel = np.ones(len(y), bool)
    out = dict(n=int(len(y)), n_blocked=int(y.sum()), prevalence=round(float(y.mean()), 3),
               negatives={k: int(((y == 0) & (t == k)).sum()) for k in ("candidate", "near", "random")}, models={})
    for k in MODELS:
        p = s[k] >= TAU[k]
        out["models"][k] = dict(AUROC=roc_auc_score(y, s[k]), AUPRC=average_precision_score(y, s[k]),
                                cand_clear=vs(k, "candidate", allsel), near=vs(k, "near", allsel), random=vs(k, "random", allsel),
                                F1_at_noto_tau=f1_score(y, p), recall_at_noto_tau=float(p[y == 1].mean()),
                                precision_at_noto_tau=float(y[p].mean()) if p.any() else None,
                                share_at_80_recall=screening(k, allsel))
    rng = np.random.default_rng(0); ub = np.unique(blocks); where = {b: np.flatnonzero(blocks == b) for b in ub}
    diffs = []
    for _ in range(2000):
        sel_idx = np.concatenate([where[b] for b in rng.choice(ub, len(ub), replace=True)])
        sel = np.zeros(len(y), bool); sel[sel_idx] = True  # presence only; duplicates handled by weighting below
        ys, ss = y[sel_idx], {k: s[k][sel_idx] for k in ("proposed", "post")}
        ts = t[sel_idx]
        if ys.min() == ys.max():
            continue
        def auc_vs(k, kind):
            m = (ys == 1) | ((ys == 0) & (ts == kind))
            return roc_auc_score(ys[m], ss[k][m])
        diffs.append([roc_auc_score(ys, ss["proposed"]) - roc_auc_score(ys, ss["post"]),
                      average_precision_score(ys, ss["proposed"]) - average_precision_score(ys, ss["post"]),
                      auc_vs("proposed", "candidate") - auc_vs("post", "candidate")])
    d = np.array(diffs); obs = [out["models"]["proposed"][m] - out["models"]["post"][m] for m in ("AUROC", "AUPRC", "cand_clear")]
    out["proposed_minus_post"] = {m: dict(obs=o, lo=float(np.percentile(d[:, j], 2.5)), hi=float(np.percentile(d[:, j], 97.5)))
                                  for j, (m, o) in enumerate(zip(("AUROC", "AUPRC", "cand_clear"), obs))}
    (RES / "metrics.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"n={out['n']} blocked={out['n_blocked']} prevalence={out['prevalence']} negatives={out['negatives']}")
    for k, m in out["models"].items():
        print(f"{k:9s} AUROC {m['AUROC']:.3f} AUPRC {m['AUPRC']:.3f} | vs cand-clear {m['cand_clear']:.3f} near {m['near']:.3f} "
              f"random {m['random']:.3f} | at Noto tau: recall {m['recall_at_noto_tau']:.2f} precision {m['precision_at_noto_tau']:.2f} "
              f"F1 {m['F1_at_noto_tau']:.2f} | share@80% {m['share_at_80_recall']:.2f}%")
    for m, v in out["proposed_minus_post"].items():
        print(f"proposed - post {m}: {v['obs']:+.3f} ({v['lo']:+.3f} to {v['hi']:+.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
