"""Train the proposed and the single-temporal network on all NotoRoadBlock segments (verified labels, same recipe as
in cross-validation, seed 999) and save the weights, for the application to other earthquakes (score_event.py).

Usage (sam3 env): python -I road_v2/train_full_noto.py
Writes checkpoints/v2_aux0_al1_co1_lo1_foldfull_seed999.pt and checkpoints/post_convnext_tiny.in12k_ft_in1k_seed999.pt.
"""
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
os.environ["FT_SAVE_DIR"] = str(ROOT / "checkpoints")  # read by finetune_noto at import
sys.path.insert(0, str(ROOT))
import finetune_noto as base  # noqa: E402
import finetune_noto_v2 as v2  # noqa: E402

rows = base.paper_rows("verified")
ids = [r["sample_id"] for r in rows]
data = dict(post=base.load(ids, "post"), pre=base.load(ids, "pre"),
            road_mask=np.stack([np.asarray(Image.open(base.DS / "masks/road" / f"{i}.png")) > 0 for i in ids]).astype(np.uint8),
            y=np.array([r["y"] for r in rows]))
tr, te = np.arange(len(ids)), np.arange(1)  # te is a dummy: the models are only saved
print(f"[data] {len(ids)} segments, {int(data['y'].sum())} blocked", flush=True)
v2.train_and_predict(v2.CONFIGS["convnext_siamese_v2"], data, tr, te, seed=999, fold_idx="full")
base.train_and_predict(base.CONFIGS["convnext_post"], data, tr, te, seed=999)
print("[done] weights saved to", os.environ["FT_SAVE_DIR"], flush=True)
