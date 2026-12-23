"""Figure 7 (leave-one-region-out transfer), 2026-12-23: short model names, legend in one row.

The two panels share one region axis, so the region names are printed once; AUROC and AUPRC are y-axis labels
instead of panel titles; the legend sits directly above the plot. Reads only the saved results, through
road_v2/paper_results.py (collect, oof).
"""
from figstyle import *
from results_io import pr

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
series = [(lo.get(pr.PROP_CFG), "Proposed", RED), (lo.get("convnext_siamese"), "Conventional Siamese", CHANGE),
          (lo.get("convnext_post"), "Single-temporal", POST), (lo.get("frozen"), "DINOv2-B", BLUE)]
series = [s for s in series if s[0]]
n_pos = {g: lo["frozen"][g]["n_pos"] for g in regs}

fig, axes = plt.subplots(2, 1, figsize=(W, 3.9), sharex=True)
fig.subplots_adjust(left=.075, right=.995, top=.915, bottom=.115, hspace=.14)
x = np.arange(len(regs)); w = .19
for ax, m in zip(axes, ("AUROC", "AUPRC")):
    for k, (data, name, col) in enumerate(series):
        ax.bar(x + w * (k - 1.5), [data[g][m] for g in regs], w * .92, color=col, label=name, zorder=2)
    ax.set_ylim(.5 if m == "AUROC" else 0, 1); ax.set_ylabel(m, fontsize=HEAD, color=INK)
    ax.set_yticks([.5, .75, 1] if m == "AUROC" else [0, .5, 1])
    ax.grid(axis='y', color='#e6eaed', lw=.7, zorder=0); ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color(LINE); ax.tick_params(labelsize=TEXT, length=0)
cv = lo["spatial_cv_by_region"]
axes[0].scatter(x - 1.5 * w, [cv[g] for g in regs], marker="D", s=20, color=INK, ec='white', lw=.6, zorder=5, label="Spatial CV")
for i, g in enumerate(regs):
    axes[1].plot([i - 2 * w, i + 2 * w], [lo["frozen"][g]["chance_AUPRC"]] * 2, color=INK, lw=1.4, zorder=5, label="Chance" if i == 0 else None)
axes[1].set_xticks(x, [pr.REGION_EN[g].replace("–\n", "–").replace("\n", " ") + f"\n{n_pos[g]} blocked" for g in regs], fontsize=TEXT, color=INK)
hl = {l: h for ax in axes for h, l in zip(*ax.get_legend_handles_labels())}
fig.legend(hl.values(), hl.keys(), fontsize=TEXT, frameon=False, loc="upper center", ncol=6, bbox_to_anchor=(.53, 1.012),
           handlelength=1.1, handletextpad=.5, columnspacing=1.5)
save(fig, 'Fig7')
