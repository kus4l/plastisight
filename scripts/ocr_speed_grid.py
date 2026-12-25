"""Try several RapidOCR speed settings in one go, on the same images, and print one table.

    python scripts\\ocr_speed_grid.py              # CPU settings
    python scripts\\ocr_speed_grid.py --dml        # also on the GPU through DirectML (if installed)
    python scripts\\ocr_speed_grid.py --only small_max960 medium_max960

Each setting is logged as its own run (stage "text_ocr_compare") and saved as
runs/ocr_compare/rapidocr_<setting>.json, so `compare_ocr.py --summary` shows them next to the
earlier engines. The images are loaded once. The first image of each setting is not timed
(warm-up). Only dev-set or val rows are used (see compare_ocr.py). Choose the fastest setting
that keeps "right brand" and "wrong brand" where PaddleOCR had them.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from plastisight.config import REPO_ROOT, load_config
from plastisight.data.manifest import dataset_version
from plastisight.imageio import load_rgb
from plastisight.text.compare import load_rows, run_logged, summary_table
from plastisight.text.stream import build_text_stream

# name -> overrides of text.rapidocr. "max960" caps the LONGER side of the detector input at 960 px
# (PaddleOCR's classic setting); the default "min736" only ever enlarges, never shrinks.
SETTINGS: dict[str, dict] = {
    "medium_max960": {"model_type": "medium", "det_limit_type": "max", "det_limit_side_len": 960},
    "medium_max960_nocls": {
        "model_type": "medium", "det_limit_type": "max", "det_limit_side_len": 960,
        "use_cls": False,
    },
    "medium_max736": {"model_type": "medium", "det_limit_type": "max", "det_limit_side_len": 736},
    "small_max960": {"model_type": "small", "det_limit_type": "max", "det_limit_side_len": 960},
    "small_max960_nocls": {
        "model_type": "small", "det_limit_type": "max", "det_limit_side_len": 960,
        "use_cls": False,
    },
    "tiny_max960": {"model_type": "tiny", "det_limit_type": "max", "det_limit_side_len": 960},
    # Mixed sizes: find text with one model, read it with another.
    "smalldet_mediumrec_max960": {
        "model_type": "medium", "det_model_type": "small", "det_limit_type": "max",
        "det_limit_side_len": 960,
    },
    "smalldet_mediumrec_min736": {"model_type": "medium", "det_model_type": "small"},
    "mediumdet_smallrec_max960": {
        "model_type": "medium", "rec_model_type": "small", "det_limit_type": "max",
        "det_limit_side_len": 960,
    },
}  # fmt: skip
DML_SETTINGS = ["medium_min736", "medium_max960", "smalldet_mediumrec_max960"]
EXTRA = {"medium_min736": {"model_type": "medium"}}  # the current default, for the GPU run


def dml_available() -> bool:
    try:
        import onnxruntime
    except ImportError:
        return False
    return "DmlExecutionProvider" in onnxruntime.get_available_providers()


def main() -> int:
    parser = argparse.ArgumentParser(description="RapidOCR speed settings, one table")
    parser.add_argument("--manifest", default="data/dev/manifest.csv")
    parser.add_argument("--root", default=None)
    parser.add_argument("--dml", action="store_true", help="also run on the GPU via DirectML")
    parser.add_argument("--only", nargs="*", default=None, help="run only these settings")
    parser.add_argument("--out-dir", default="runs/ocr_compare")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir = out_dir if out_dir.is_absolute() else REPO_ROOT / out_dir

    plan = [(name, dict(o), False) for name, o in SETTINGS.items()]
    if args.dml:
        if dml_available():
            plan += [(f"{n}_dml", {**{**SETTINGS, **EXTRA}[n], "use_dml": True}, True)
                     for n in DML_SETTINGS]  # fmt: skip
        else:
            print("DirectML is not installed (no DmlExecutionProvider); skipping the GPU runs.")
    if args.only:
        plan = [p for p in plan if p[0] in args.only]
        if not plan:
            print(f"No settings match {args.only}. Choose from: {', '.join(SETTINGS)}")
            return 1

    rows, root, partition, manifest = load_rows(args.manifest, args.root)
    print(f"{len(rows)} images from {manifest.name} (partition: {partition})")
    images = [(r, load_rgb(root / r.image_path)) for r in rows]
    version = dataset_version(manifest)

    for i, (name, settings, _) in enumerate(plan, 1):
        overrides = ["text.engine=rapidocr", *args.overrides]
        overrides += [f"text.rapidocr.{k}={v}" for k, v in settings.items()]
        cfg = load_config("text.yaml", overrides=overrides)
        t0 = time.perf_counter()
        stream = build_text_stream(cfg)
        load_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        record, m, _ = run_logged(
            cfg, stream, images, label=f"rapidocr_{name}", partition=partition,
            dataset_version=version, out_dir=out_dir, extra={"model_load_s": load_s},
            notes=f"RapidOCR speed grid: {name}",
        )  # fmt: skip
        print(
            f"[{i}/{len(plan)}] {name:24s} right {m.get('known_top1', 0):.2f}  "
            f"wrong {m.get('known_wrong', 0):.2f}  median {m['latency_ms_median']:.0f} ms  "
            f"({time.perf_counter() - t0:.0f} s, run {record['run_id']})"
        )

    print()
    print(summary_table(out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
