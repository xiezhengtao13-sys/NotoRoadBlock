"""Example figure of the Hokkaido transfer test (experiment E7): confident detections, false alarms and missed segments
of the proposed network trained on NotoRoadBlock, drawn at random with a fixed seed from the evaluated test set, laid
out like the NotoRoadBlock example figure (paper_results.fig_examples).

Usage (sam3 env): python -I road_v2/paper_hokkaido_examples.py [out.pdf]
Writes the PDF (default paper_natural_hazards/Fig_hokkaido_examples.pdf), a JPG preview next to it and
results_hokkaido/fig_examples_provenance.json.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_plot_style import LABEL, TITLE, apply_fonts  # noqa: E402

ROOT = Path(__file__).resolve().parent
DS, RES = ROOT / "dataset_hokkaido2018_v0", ROOT / "results_hokkaido"
SEED, N = 3, 2


def outline(sid):
    m = Image.open(DS / "masks/road" / f"{sid}.png")
    corridor = np.array(m.filter(ImageFilter.MaxFilter(15))) > 0
    inner = np.array(Image.fromarray(corridor.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(5))) > 0
    return corridor & ~inner


def labelled():
    """Evaluated segments and labels, as in eval_hokkaido.py."""
    lab = {r["sample_id"]: int(r["label"]) for r in csv.DictReader(open(DS / "labels_verified.csv", encoding="utf-8"))}
    sc = {r["sample_id"]: float(r["score_proposed"]) for r in csv.DictReader(open(RES / "scores.csv", encoding="utf-8"))}
    rows = []
    for m in csv.DictReader(open(DS / "samples.csv", encoding="utf-8")):
        i = m["sample_id"]
        if i not in sc or lab.get(i, -9) < 0:
            continue
        rows.append(dict(sample_id=i, label=lab[i], score=sc[i], pre=m["pre_date"], post=m["post_date"], stratum=m["sample_type"]))
    return rows


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper_natural_hazards" / "Fig_hokkaido_examples.pdf"
    apply_fonts()
    rows = labelled()
    rng = np.random.default_rng(SEED)
    pick = lambda c: [c[i] for i in sorted(rng.choice(len(c), min(N, len(c)), replace=False))]
    groups = [("Detected", pick([r for r in rows if r["label"] == 1 and r["score"] > 0.9])),
              ("False alarm", pick([r for r in rows if r["label"] == 0 and r["score"] > 0.8])),
              ("Missed", pick([r for r in rows if r["label"] == 1 and r["score"] < 0.2]))]
    fig, axes = plt.subplots(3, 2 * N, figsize=(7.2, 5.6))
    for i, (g, items) in enumerate(groups):
        for j in range(N):
            for k, kind in enumerate(("pre", "post")):
                a = axes[i, 2 * j + k]; a.set_xticks([]); a.set_yticks([])
                if j >= len(items):
                    a.axis("off"); continue
                r = items[j]
                rgb = np.array(Image.open(DS / f"chips/{kind}" / f"{r['sample_id']}.jpg").convert("RGB"))
                rgb[outline(r["sample_id"])] = (255, 43, 214)
                a.imshow(rgb)
                title = f"Pre-event ({r['pre']})" if kind == "pre" else f"Post-event, score {r['score']:.2f}"
                a.set_title(title, fontsize=LABEL, fontweight="normal", pad=3)
                if j == 0 and k == 0:
                    a.set_ylabel(g, fontsize=TITLE)
    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    fig.savefig(out, facecolor="white")
    fig.savefig(out.with_suffix(".jpg"), dpi=200, facecolor="white", pil_kwargs={"quality": 90})
    plt.close(fig)
    prov = [dict(r, category=g, row=i + 1, selection=f"seeded random draw (seed {SEED})") for i, (g, items) in enumerate(groups) for r in items]
    (RES / "fig_examples_provenance.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
    print("[done]", out, {g: len(items) for g, items in groups},
          "pools:", {g: n for g, n in (("detected", sum(r["label"] == 1 and r["score"] > 0.9 for r in rows)),
                                       ("false alarm", sum(r["label"] == 0 and r["score"] > 0.8 for r in rows)),
                                       ("missed", sum(r["label"] == 1 and r["score"] < 0.2 for r in rows)))})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
