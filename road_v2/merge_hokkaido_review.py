"""Merge the blind review of the 2018 Hokkaido Eastern Iburi test set into final labels, with the rules of
merge_review.py (NotoRoadBlock). The test subset is the sampled segments with a pre-event and a post-event chip.
  candidate, reviewed blocked:            1
  candidate, reviewed clear:              0
  non-candidate, reviewed clear:          0
  non-candidate, not in the review set:   0 (no mapped slope failure within 5 m)
  non-candidate, reviewed blocked:        -3, excluded (obstruction that cannot be attributed to a mapped slope failure)
  reviewed undeterminable ('unclear'):    -1, excluded
  in the review set but not reviewed:     -2, excluded
The review was a single blind pass by one interpreter. The column label_reviewed keeps the plain review answer (1/0,
-1 if undeterminable or outside the review set).

Usage: python -I road_v2/merge_hokkaido_review.py [reviewer]
Reads dataset_hokkaido2018_v0/review/labels_<reviewer>.csv, writes dataset_hokkaido2018_v0/labels_verified.csv.
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
DS = ROOT / "dataset_hokkaido2018_v0"
CODE = {"blocked": 1, "clear": 0, "unclear": -1}


def main() -> int:
    reviewer = sys.argv[1] if len(sys.argv) > 1 else "123"
    ans = {}
    with open(DS / "review" / f"labels_{reviewer}.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            ans[r["sample_id"]] = r["label"]  # newest row wins
    out = []
    for r in csv.DictReader(open(DS / "samples.csv", encoding="utf-8")):
        if not (r["post_layer"] and r["pre_layer"]):
            continue
        sid, in_rev, cand = r["sample_id"], r["in_review"] == "1", r["sample_type"] == "candidate"
        if in_rev:
            a = ans.get(sid, "")
            if not a:
                label = reviewed = -2
            else:
                reviewed = CODE[a]
                label = -3 if (not cand and a == "blocked") else reviewed  # -3: conflict, excluded
        else:
            a, label, reviewed = "", 0, -1
        out.append(dict(sample_id=sid, sample_type=r["sample_type"], in_review=int(in_rev), review_label=a, label=label,
                        label_reviewed=reviewed))
    with open(DS / "labels_verified.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    final = [o for o in out if o["label"] >= 0]
    print(f"[done] {len(out)} segments with both chips, {sum(o['in_review'] for o in out)} in the review set; "
          f"label codes {dict(sorted(Counter(o['label'] for o in out).items()))}; "
          f"final {len(final)} segments, {sum(o['label'] == 1 for o in final)} blocked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
