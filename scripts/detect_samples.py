"""Run the detector on a few photos, save them with boxes drawn, and print per-image latency.

    python scripts/detect_samples.py data/taco_yolo/images/val --limit 10
    python scripts/detect_samples.py path/to/photo.jpg detector.backend=whole_image

Output: runs/detect_samples/<name>.jpg (boxes) and <name>_crop<k>.jpg (the crops passed on).
This is for checking by eye; it does not write to the experiment log.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

from plastisight.config import load_config, resolve_path
from plastisight.detector import build_detector
from plastisight.imageio import load_rgb

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect items in sample photos")
    parser.add_argument("source", help="an image file or a folder of images")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config("detector.yaml", overrides=args.overrides)
    src = Path(args.source)
    paths = (
        [src] if src.is_file() else sorted(p for p in src.glob("*") if p.suffix.lower() in SUFFIXES)
    )
    paths = paths[: args.limit]
    if not paths:
        print(f"No images found at {src}")
        return 1

    t0 = time.perf_counter()
    detector = build_detector(cfg)  # model loaded once
    print(f"Loaded detector '{detector.name}' in {time.perf_counter() - t0:.2f} s")
    out = resolve_path(cfg, "runs_dir") / "detect_samples"
    out.mkdir(parents=True, exist_ok=True)

    times = []
    for p in paths:
        image = load_rgb(p)
        t = time.perf_counter()
        dets = detector.detect(image)
        times.append(time.perf_counter() - t)
        canvas = Image.fromarray(image)
        draw = ImageDraw.Draw(canvas)
        width = max(2, image.shape[1] // 300)
        for k, det in enumerate(dets):
            colour = (255, 160, 0) if det.is_fallback else (255, 0, 0)
            draw.rectangle(det.box, outline=colour, width=width)
            draw.text((det.box[0] + 4, det.box[1] + 4), f"{det.confidence:.2f}", fill=colour)
            Image.fromarray(det.crop).save(out / f"{p.stem}_crop{k}.jpg", quality=90)
        canvas.save(out / f"{p.stem}.jpg", quality=90)
        summary = (
            "whole image (fallback)"
            if dets[0].is_fallback
            else ", ".join(f"{d.confidence:.2f}" for d in dets)
        )
        print(f"{p.name:<40} {times[-1] * 1000:7.1f} ms  {len(dets)} item(s): {summary}")

    # The first call includes warm-up, so report the median as well.
    times_ms = sorted(t * 1000 for t in times)
    print(
        f"\nLatency per image: median {times_ms[len(times_ms) // 2]:.1f} ms, "
        f"first {times[0] * 1000:.1f} ms"
    )
    print(f"Pictures saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
