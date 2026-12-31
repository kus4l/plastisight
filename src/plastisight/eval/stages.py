"""Load the pipeline stages named in the config (shared by evaluate.py and trial_photos.py)."""

from __future__ import annotations

from plastisight.config import REPO_ROOT


def build_stages(cfg: dict):
    """Load the enabled stages once. Returns (detector, text, logo, describe)."""
    from plastisight.logo.model import file_fingerprint

    describe = {}
    detector = None
    if cfg["eval"].get("use_detector", True):
        from plastisight.detector import build_detector

        detector = build_detector(cfg)
        d = cfg["detector"]
        describe["detector"] = {"backend": d["backend"]}
        if d["backend"] == "yolo":
            describe["detector"]["weights"] = file_fingerprint(REPO_ROOT / d["weights"])
    text = None
    if cfg["text"].get("enabled", True):
        from plastisight.text.stream import build_text_stream

        text = build_text_stream(cfg)
        describe["text"] = text.describe()
    logo = None
    if cfg["logo"].get("enabled", True):
        from plastisight.logo.stream import build_logo_stream

        logo = build_logo_stream(cfg)
        describe["logo"] = logo.describe()
    return detector, text, logo, describe
