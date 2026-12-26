"""The logo stream: item crop -> windows -> embeddings -> nearest reference logos -> LogoResult.

    stream = build_logo_stream(load_config("logo.yaml"))
    result = stream.run(detection.crop)        # or stream.run_detection(detection)

Each brand's score is its best cosine similarity over all windows and its reference logos. Brands
without any reference logo never appear. With ``logo.enabled: false`` every call returns an empty
``LogoResult``: the text-only ablation.
"""

from __future__ import annotations

import numpy as np

from plastisight.config import REPO_ROOT
from plastisight.contracts import BrandScore, Detection, LogoResult
from plastisight.imageio import to_rgb_array
from plastisight.logo.gallery import Gallery
from plastisight.logo.proposals import propose


class LogoStream:
    def __init__(
        self,
        embedder,
        gallery: Gallery | None,
        proposals: dict | None = None,
        top_k: int = 10,
        enabled: bool = True,
    ):
        self.embedder = embedder
        self.gallery = gallery
        self.proposals = dict(proposals or {"mode": "windows"})
        self.top_k = top_k
        self.enabled = enabled
        self.last_best_windows: dict[str, tuple] = {}  # brand -> window box, for the evidence trail

    def run(self, image) -> LogoResult:
        if not self.enabled or self.gallery is None or len(self.gallery) == 0:
            return LogoResult()
        img = to_rgb_array(image)
        crops, boxes = propose(img, self.proposals)
        sims, pos = self.gallery.search(self.embedder.embed(crops), self.top_k)
        best: dict[str, tuple[float, str, tuple]] = {}  # brand -> (sim, gallery id, window)
        for w in range(sims.shape[0]):
            for s, p in zip(sims[w], pos[w], strict=True):
                if p < 0:
                    continue
                brand = self.gallery.brands[p]
                s = float(np.clip(s, -1.0, 1.0))
                if brand not in best or s > best[brand][0]:
                    best[brand] = (s, self.gallery.ids[p], boxes[w])
        ranked = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))
        self.last_best_windows = {b: v[2] for b, v in ranked}
        return LogoResult.from_scores(
            [BrandScore(brand=b, score=v[0]) for b, v in ranked], [v[1] for _, v in ranked]
        )

    def run_detection(self, detection: Detection) -> LogoResult:
        if detection.crop is None:
            raise ValueError("detection has no crop; the detector must attach one")
        return self.run(detection.crop)

    def describe(self) -> dict:
        return {
            "enabled": self.enabled,
            "model": getattr(self.embedder, "fingerprint", None),
            "gallery_size": len(self.gallery) if self.gallery is not None else 0,
            "proposals": self.proposals,
            "top_k": self.top_k,
        }


def build_logo_stream(config: dict, embedder=None, gallery: Gallery | None = None) -> LogoStream:
    """Load the model and the gallery named in ``configs/logo.yaml`` (unless passed in)."""
    lg = config["logo"]
    if not lg.get("enabled", True):
        return LogoStream(None, None, enabled=False)
    if embedder is None:
        from plastisight.logo.model import build_embedder

        embedder = build_embedder(config)
    if gallery is None:
        g = lg["gallery"]
        gallery = Gallery.load(
            REPO_ROOT / g["index"], REPO_ROOT / g["meta"], fingerprint=embedder.fingerprint
        )
    return LogoStream(embedder, gallery, lg.get("proposals"), lg.get("top_k", 10))
