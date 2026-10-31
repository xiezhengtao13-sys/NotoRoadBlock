"""Apply the networks trained on all NotoRoadBlock segments (train_full_noto.py) to the road segments of another
earthquake, without any training on that event (experiment E7: the 2018 Hokkaido Eastern Iburi test set).

Scores: proposed network (mean of both heads, as in the paper), its fused and post-event heads, and the single-temporal
ConvNeXt-T. Segments without a post-event or pre-event chip are skipped.

Usage (sam3 env): python -I road_v2/score_event.py [--ds dataset_hokkaido2018_v0] [--out results_hokkaido]
Reads checkpoints/v2_aux0_al1_co1_lo1_foldfull_seed999.pt and checkpoints/post_convnext_tiny.in12k_ft_in1k_seed999.pt,
writes <out>/scores.csv.
"""
from __future__ import annotations

import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune_noto as base  # noqa: E402
import finetune_noto_v2 as v2  # noqa: E402

ROOT = Path(__file__).resolve().parent
_arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
DS = ROOT / _arg("--ds", "dataset_hokkaido2018_v0")
OUT = ROOT / _arg("--out", "results_hokkaido")
CKPT = ROOT / "checkpoints"
BATCH = 256


def read(i):
    post = np.asarray(Image.open(DS / "chips/post" / f"{i}.jpg").convert("RGB"))
    pre = np.asarray(Image.open(DS / "chips/pre" / f"{i}.jpg").convert("RGB"))
    road = (np.asarray(Image.open(DS / "masks/road" / f"{i}.png")) > 0).astype(np.uint8)
    return post, pre, road


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ids = [r["sample_id"] for r in csv.DictReader(open(DS / "samples.csv", encoding="utf-8"))
           if r["post_layer"] and r["pre_layer"]]
    prop = v2.NetV2(aux=False).to(base.DEVICE)
    prop.load_state_dict(torch.load(CKPT / "v2_aux0_al1_co1_lo1_foldfull_seed999.pt", map_location=base.DEVICE)); prop.eval()
    post_net = base.Net(base.CONFIGS["convnext_post"]["backbone"], "post").to(base.DEVICE)
    post_net.load_state_dict(torch.load(CKPT / f"post_{base.CONFIGS['convnext_post']['backbone']}_seed999.pt", map_location=base.DEVICE))
    post_net.eval()
    gen = torch.Generator().manual_seed(0)
    t0 = time.time()
    with open(OUT / "scores.csv", "w", newline="", encoding="utf-8") as out, ThreadPoolExecutor(8) as pool, torch.no_grad():
        w = csv.writer(out); w.writerow(["sample_id", "score_proposed", "score_fused", "score_posthead", "score_post"])
        for b0 in range(0, len(ids), BATCH):
            b = ids[b0:b0 + BATCH]
            post, pre, road = map(np.stack, zip(*pool.map(read, b)))
            p_post, p_pre, p_road, _ = v2.batch_views(base.to_gpu(post), base.to_gpu(pre), base.to_gpu(road), None, False, gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lf, lp, _ = prop(p_post, p_pre, p_road)
                ls = post_net(base.batch_views(base.to_gpu(post), None, None, False, gen)[0], None, None)
            sf, sp, ss = (torch.sigmoid(x.float()).cpu().numpy() for x in (lf, lp, ls))
            w.writerows([[i, round(float(0.5 * a + 0.5 * c), 5), round(float(a), 5), round(float(c), 5), round(float(d), 5)]
                         for i, a, c, d in zip(b, sf, sp, ss)])
            print(f"  {b0 + len(b)}/{len(ids)} segments, {(b0 + len(b)) / (time.time() - t0):.1f}/s", flush=True)
    print(f"[done] {len(ids)} segments scored in {(time.time() - t0) / 60:.1f} min -> {OUT / 'scores.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
