"""Blind review page for the 2018 Hokkaido Eastern Iburi test set (after build_hokkaido_dataset.py).

Review set: the segments with in_review = 1 (all sampled candidates, 200 near and 200 random segments), shuffled with a
fixed seed; the page is the NotoRoadBlock review page (make_noto_review.py) with the pre-event, post-event and a later
(2019-2021) photo, and neither the candidate label nor the slope-failure polygons are shown.

Usage (sam3 env): python -I road_v2/make_hokkaido_review.py
Then serve it with review_server.py and REVIEW_DS=dataset_hokkaido2018_v0 (port 8773; start_review_hokkaido.bat on
Windows). Answers go to dataset_hokkaido2018_v0/review/labels_<name>.csv; merge them with merge_hokkaido_review.py.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_noto_review as mnr  # noqa: E402

ROOT = Path(__file__).resolve().parent
DS = ROOT / "dataset_hokkaido2018_v0"
mnr.DS, mnr.OUT = DS, DS / "review"
SEED = 2018


def main() -> int:
    rows = [r for r in csv.DictReader(open(DS / "samples.csv", encoding="utf-8"))
            if r["in_review"] == "1" and r["post_layer"] and r["pre_layer"]]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(rows))
    (mnr.OUT / "road_outline").mkdir(parents=True, exist_ok=True); (mnr.OUT / "road_outline_pre").mkdir(exist_ok=True)
    pieces = json.loads((ROOT / "external/derived/hokkaido2018_gsi_aerial_pieces.geojson").read_text(encoding="utf-8"))["features"]
    npx = 256 * 2 ** 18
    items = []
    for j in order:
        r = rows[j]
        c = np.asarray(pieces[int(r["sample_id"].split("_")[1])]["geometry"]["coordinates"])
        line = np.column_stack([(c[:, 0] + 180) / 360 * npx - int(r["x0"]),
                                (1 - np.arcsinh(np.tan(np.radians(c[:, 1]))) / np.pi) / 2 * npx - int(r["y0"])])
        mnr.outline(r["sample_id"], line)
        items.append(dict(id=r["sample_id"], d0=r["pre_date"], d1=r["post_date"], d2=r["later_date"]))
    (mnr.OUT / "review_list.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    page = mnr.PAGE
    for a, b in (("主要看<b>震后 1 月</b>的照片；震前照片用来确认路原来在哪；4 月照片作参考（4 月还在抢修，说明当时很可能被堵或被冲断）。",
                  "主要看<b>震后（2018 年 9 月）</b>的照片；震前照片用来确认路原来在哪；第三张是 2019–2021 年的照片，作参考（路面重修、新挡墙说明当时可能被毁）。"),
                 ("震后 1 月的航拍是震后紧急制作的", "震后的航拍是震后紧急制作的"),
                 ('im("post", it.d1, "震后 1 月")', 'im("post", it.d1, "震后")'),
                 ('im("post_apr", it.d2, "2024 年 4 月")', 'im("later", it.d2, "震后数年")'),
                 ('["pre", "post", "post_apr"]', '["pre", "post", "later"]'),
                 ("<h1>道路堵塞人工审核</h1>", "<h1>道路堵塞人工审核（2018 北海道）</h1>"),
                 ("<title>Road Review</title>", "<title>Road Review Hokkaido</title>")):
        assert page.count(a) >= 1, a
        page = page.replace(a, b)
    (mnr.OUT / "review.html").write_text(page.replace("__N__", str(len(items))), encoding="utf-8")
    from collections import Counter
    print(f"[done] {len(items)} segments {dict(Counter(r['sample_type'] for r in rows))} -> {mnr.OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
