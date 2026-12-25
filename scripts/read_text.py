"""Run the text stream on a few images and print what OCR read and which brands matched.

    python scripts\\read_text.py data\\dev\\images\\coca_cola --limit 5
    python scripts\\read_text.py photo.jpg text.preprocess.glare_reduction=true --save

With --save, the image exactly as OCR saw it (after resizing / glare reduction) is written to
runs/read_text/, so you can check by eye what the preprocessing did. Nothing is logged.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

from plastisight.config import REPO_ROOT, load_config
from plastisight.imageio import load_rgb
from plastisight.text.stream import build_text_stream

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Read brand text from images")
    parser.add_argument("source", help="an image file or a folder of images")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--save", action="store_true", help="save the preprocessed images")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config("text.yaml", overrides=args.overrides)
    src = Path(args.source)
    paths = (
        [src]
        if src.is_file()
        else sorted(p for p in src.rglob("*") if p.suffix.lower() in SUFFIXES)
    )
    paths = paths[: args.limit]
    if not paths:
        print(f"No images found at {src}")
        return 1
    stream = build_text_stream(cfg)
    print(f"Text stream: {stream.describe()}")
    out_dir = REPO_ROOT / "runs" / "read_text"
    for p in paths:
        image = load_rgb(p)
        res = stream.run(image)
        print(f"\n{p.name}")
        print(
            "  OCR:    "
            + (", ".join(f"{t.text!r} ({t.confidence:.2f})" for t in res.tokens) or "(no text)")
        )
        if res.matches:
            for m in res.matches:
                print(
                    f"  match:  {m.brand:12s} {m.score:.2f}  {m.ocr_text!r} ~ {m.alias!r}"
                    f"  (ocr {m.ocr_confidence:.2f})"
                )
        else:
            print("  match:  none")
        if args.save:
            out_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(stream.prepare(image)[0]).save(
                out_dir / f"{p.stem}_ocr_input.jpg", quality=92
            )
    if args.save:
        print(f"\nPreprocessed images saved in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
