"""Figure 7 (leave-one-region-out transfer), 2026-12-14 layout.

The two panels share one region axis, so the region names are printed once; AUROC and AUPRC are y-axis labels
instead of panel titles; the legend sits directly above the plot. Reads only the saved results, through
road_v2/paper_results.py (collect, loro_numbers) as fig67_results.py does.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'road_v2'))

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

src = 'verified'
rows, fz = pr.collect(src)
# Only the quantities drawn here, from pr.loro_numbers (without its bootstrap differences).
lo = {}
for name in (pr.PROP_CFG, "convnext_siamese", "convnext_post"):
    f = pr.RES / f"ft_{name}_{src}_loro.json"
    if f.exists():
        import json
        lo[name] = json.loads(f.read_text(encoding="utf-8"))["per_group"]
d = pr.oof(pr.PROP_CFG, src)
reg = np.array([pr.SAMPLES[i]["region"] for i in d["id"]])
lo["spatial_cv_by_region"] = {g: pr.roc_auc_score(d["y"][reg == g], d["s"][reg == g]) for g in np.unique(reg)}
lo["frozen"] = {t["region"]: t for t in fz["loro"] if t["features"] == "DINOv2-B, after + road-pooled"}
print('spatial CV AUROC by region', {k: round(v, 3) for k, v in lo["spatial_cv_by_region"].items()})
print('pooled CV AUROC / AUPRC', round(pr.roc_auc_score(d["y"], d["s"]), 4), round(pr.average_precision_score(d["y"], d["s"]), 4))
for name in (pr.PROP_CFG, "convnext_siamese", "convnext_post", "frozen"):
    print(name, {g: round(lo[name][g]["AUROC"], 3) for g in lo[name]})
regs = list(pr.REGION_EN)
series = [(lo.get(pr.PROP_CFG), "Proposed network", pr.RED),
          (lo.get("convnext_siamese"), "Conventional Siamese network", pr.PURPLE),
          (lo.get("convnext_post"), "Single-temporal ConvNeXt-T", pr.ORANGE),
          (lo.get("frozen"), "DINOv2-B frozen, road-pooled", pr.BLUE)]
series = [s for s in series if s[0]]
n_pos = {g: lo["frozen"][g]["n_pos"] for g in regs}

fig, axes = plt.subplots(2, 1, figsize=(6.3, 4.6), sharex=True)
x = np.arange(len(regs)); w = 0.8 / len(series)
for ax, m in zip(axes, ("AUROC", "AUPRC")):
    for k, (data, name, col) in enumerate(series):
        ax.bar(x - 0.4 + w * (k + 0.5), [data[g][m] for g in regs], w, color=col, label=name)
    if m == "AUROC":
        cv = lo["spatial_cv_by_region"]
        ax.scatter(x - 0.4 + w * 0.5, [cv[g] for g in regs], marker="D", s=16, color=pr.INK, zorder=5,
                   label="Same region, spatial CV (proposed)")
    else:
        ax.scatter(x, [lo["frozen"][g]["chance_AUPRC"] for g in regs], marker="_", s=300, color=pr.INK, zorder=5,
                   label="Chance (prevalence)")
    ax.set_ylim(0.5 if m == "AUROC" else 0.0, 1.0)
    ax.set_ylabel(m, fontsize=pr.LABEL)
    ax.spines[['top', 'right']].set_visible(False)
axes[1].set_xticks(x, [f"{pr.REGION_EN[g]}\n({n_pos[g]})" for g in regs], fontsize=pr.SMALL)
axes[0].tick_params(axis='x', length=0)
axes[1].set_xlabel("Held-out region (number of blocked segments)", fontsize=pr.LABEL)
handles, labels = [], []
for ax in axes:
    for h, l in zip(*ax.get_legend_handles_labels()):
        if l not in labels:
            handles.append(h); labels.append(l)
# Models first, then the two reference markers; three columns of two entries.
order = [labels.index(l) for l in [s[1] for s in series] + ["Same region, spatial CV (proposed)", "Chance (prevalence)"]]
handles, labels = [handles[i] for i in order], [labels[i] for i in order]
fig.tight_layout(rect=(0, 0, 1, 0.89), h_pad=1.4)
fig.legend(handles, labels, fontsize=pr.SMALL, frameon=False, loc="lower center", ncol=3,
           bbox_to_anchor=(0.53, 0.885), handlelength=1.6, columnspacing=1.4)
(HERE / 'out').mkdir(exist_ok=True)
out = HERE / 'out' / 'Fig7.pdf'
fig.savefig(out, facecolor="white", bbox_inches="tight", pad_inches=0.03)
fig.savefig(out.with_suffix('.png'), dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
print('saved', out)
