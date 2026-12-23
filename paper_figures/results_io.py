"""Saved results of the paper (road_v2/paper_results.py), importable without scikit-learn."""
import sys
import numpy as np
import figstyle  # noqa: F401  (adds road_v2 to the path)

try:
    import sklearn.metrics  # noqa: F401
except ImportError:
    # scikit-learn is not installed on every machine that redraws the figures. These two functions give the same
    # values as sklearn.metrics (rank-based AUROC with tied ranks averaged; AP over distinct score thresholds).
    import types
    def roc_auc_score(y, s):
        y = np.asarray(y).astype(bool); s = np.asarray(s, float)
        order = np.argsort(s, kind='mergesort'); ranks = np.empty(len(s)); ss = s[order]
        i = 0
        while i < len(ss):
            j = i
            while j + 1 < len(ss) and ss[j + 1] == ss[i]:
                j += 1
            ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
        npos = y.sum(); nneg = len(y) - npos
        return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    def average_precision_score(y, s):
        y = np.asarray(y).astype(int); s = np.asarray(s, float)
        o = np.argsort(-s, kind='mergesort'); y, s = y[o], s[o]
        last = np.r_[np.where(np.diff(s))[0], len(s) - 1]
        tps = np.cumsum(y)[last]; fps = (last + 1) - tps
        prec = tps / (tps + fps); rec = tps / tps[-1]
        return float(np.sum(np.diff(np.r_[0, rec]) * prec))
    mod = types.ModuleType('sklearn.metrics')
    mod.roc_auc_score, mod.average_precision_score = roc_auc_score, average_precision_score
    sys.modules['sklearn'] = types.ModuleType('sklearn'); sys.modules['sklearn.metrics'] = mod

import paper_results as pr  # noqa: E402
