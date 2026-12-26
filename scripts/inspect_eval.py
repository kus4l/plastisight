"""Per-image view of a saved evaluation: what each stream scored and what a baseline predicted.

    python scripts\\inspect_eval.py runs\\eval\\dev_test
    python scripts\\inspect_eval.py runs\\eval\\dev_test --baseline B3 --wrong

Reads results.json and the stream cache it names (runs/eval_cache). Prints one line per test
image: true label, prediction and confidence, the top two logo and text scores, and the detector
box confidence (or "whole" when the detector found nothing and the whole photo was used).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from plastisight.config import REPO_ROOT, load_config
from plastisight.eval.collect import load_cache


def top2(scores: dict) -> str:
    items = sorted(scores.items(), key=lambda kv: -kv[1])[:2]
    return ", ".join(f"{b} {s:.2f}" for b, s in items) or "-"


def main() -> int:
    parser = argparse.ArgumentParser(description="Per-image view of an evaluation")
    parser.add_argument("folder", help="runs/eval/<label>")
    parser.add_argument("--baseline", default="B2")
    parser.add_argument("--wrong", action="store_true", help="only images predicted wrongly")
    args = parser.parse_args()
    folder = Path(args.folder)
    folder = folder if folder.is_absolute() else REPO_ROOT / folder
    payload = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    cfg = load_config("eval.yaml")
    cache_dir = Path(cfg["eval"]["cache_dir"])
    cache_dir = cache_dir if cache_dir.is_absolute() else REPO_ROOT / cache_dir
    cache = load_cache(cache_dir / payload["stream_cache"])
    res = payload["results"][args.baseline]
    print(f"{args.baseline} ({res['description']}) on {payload['label']}: {res['tuned']}")
    print(f"{'image':14s} {'label':10s} {'predicted':10s} {'conf':>5s}  {'det':>5s}  "
          f"{'logo top 2':34s} text top 2")  # fmt: skip
    rows = zip(payload["image_ids"], payload["labels"], res["predictions"], res["confidence"],
               strict=True)  # fmt: skip
    for image_id, label, pred, conf in rows:
        if args.wrong and pred == label:
            continue
        rec = cache.get(image_id, {})
        det = "whole" if rec.get("det_fallback") else f"{rec.get('det_confidence', 0):.2f}"
        mark = " " if pred == label else "x"
        logo, text = top2(rec.get("logo_scores", {})), top2(rec.get("text_scores", {}))
        print(f"{image_id[:14]:14s} {label:10s} {pred:10s} {conf:5.2f}{mark} {det:>5s}  "
              f"{logo:34s} {text}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
