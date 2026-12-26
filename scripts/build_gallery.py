"""Embed the reference logos (data/gallery/<brand>/) into the local FAISS gallery.

    python scripts\\build_gallery.py                      # with the fine-tuned weights
    python scripts\\build_gallery.py logo.model.weights=null   # pretrained backbone (baseline)

Writes models/logo/gallery.faiss and gallery.json (gitignored: logos stay on this machine).
Rebuild after every retraining; the logo stream refuses a gallery made with other weights.
"""

from __future__ import annotations

import sys
from collections import Counter

from plastisight.config import CONFIG_DIR, REPO_ROOT, load_config
from plastisight.data.brands import load_brands
from plastisight.logo.gallery import build_gallery
from plastisight.logo.model import build_embedder


def main() -> int:
    cfg = load_config("logo.yaml", overrides=sys.argv[1:])
    g = cfg["logo"]["gallery"]
    catalog = load_brands(CONFIG_DIR / "brands.yaml")
    embedder = build_embedder(cfg)
    gallery = build_gallery(embedder, catalog, REPO_ROOT / g["dir"])
    gallery.save(REPO_ROOT / g["index"], REPO_ROOT / g["meta"])
    counts = Counter(gallery.brands)
    print(f"Gallery: {len(gallery)} reference logos, model {embedder.fingerprint}")
    for b in catalog.names:
        print(
            f"  {b:<12} {counts.get(b, 0):>4}"
            + ("   (none: text stream only)" if not counts.get(b) else "")
        )
    print(f"Saved {REPO_ROOT / g['index']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
