"""Logo embedding model: a pretrained timm backbone + a linear projection, L2-normalized.

Two logos of the same brand should get embeddings with a high cosine similarity, logos of
different brands a low one. The backbone is used as is (pretrained baseline) or fine-tuned with a
metric-learning loss on LogoDet-3K training brands (``train.py``).

Images are letterboxed (scaled to fit, padded with grey) onto a square, so wide logos such as
"Coca-Cola" keep their shape instead of being squashed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

PAD_VALUE = 128


def letterbox(image: np.ndarray, size: int) -> np.ndarray:
    """(H, W, 3) uint8 RGB -> (size, size, 3) uint8, aspect ratio kept, grey padding."""
    h, w = image.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = np.asarray(
        Image.fromarray(image).resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.uint8
    )
    out = np.full((size, size, 3), PAD_VALUE, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top : top + nh, left : left + nw] = resized
    return out


def _torch():
    import torch

    return torch


def build_model(backbone: str, embedding_dim: int, pretrained: bool = True, project: bool = True):
    """Create the embedding network (a ``torch.nn.Module``).

    ``project=False`` skips the linear projection and uses the backbone's pooled features
    directly. That is the pretrained baseline: an untrained projection would be random.

    Construction uses a fixed random seed, so any freshly initialized layer is the same in every
    process (the gallery and the queries must be embedded by exactly the same network).
    """
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LogoEmbedder(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
            cfg = self.backbone.pretrained_cfg or {}
            self.mean = tuple(cfg.get("mean", (0.485, 0.456, 0.406)))
            self.std = tuple(cfg.get("std", (0.229, 0.224, 0.225)))
            features = self.backbone.num_features
            self.head = nn.Linear(features, embedding_dim) if project else nn.Identity()
            self.out_dim = embedding_dim if project else features

        def forward(self, x):
            return F.normalize(self.head(self.backbone(x)), dim=1)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return LogoEmbedder()


def to_batch(images: list[np.ndarray], size: int, mean, std):
    """Letterbox, scale to [0, 1] and normalize a list of RGB images -> (N, 3, size, size)."""
    torch = _torch()
    arr = np.stack([letterbox(im, size) for im in images]).astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(0, 3, 1, 2)
    m = torch.tensor(mean).view(1, 3, 1, 1)
    s = torch.tensor(std).view(1, 3, 1, 1)
    return (t - m) / s


def file_fingerprint(path: str | Path | None) -> str:
    """Short hash of a weights file ("pretrained" when there is none). Stored with the gallery so a
    gallery built with other weights is detected instead of silently giving wrong matches."""
    if path is None:
        return "pretrained"
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


class Embedder:
    """Loaded model + preprocessing: ``embed(list of RGB crops) -> (N, D) float32``, unit length."""

    def __init__(
        self,
        backbone: str,
        embedding_dim: int,
        image_size: int,
        weights: str | Path | None = None,
        pretrained: bool = True,
        device: str = "cpu",
        batch_size: int = 32,
        model=None,
    ):
        torch = _torch()
        self.image_size = image_size
        self.device = device
        self.batch_size = batch_size
        self.weights = Path(weights) if weights else None
        if model is None:
            # With fine-tuned weights the timm download is unnecessary: they replace it anyway.
            # Without them (pretrained baseline) there is no trained projection, so none is used.
            model = build_model(backbone, embedding_dim, pretrained=pretrained and not weights,
                                project=bool(weights))  # fmt: skip
            if self.weights is not None:
                if not self.weights.is_file():
                    raise FileNotFoundError(
                        f"logo weights not found: {self.weights}. Train with "
                        "scripts/train_logo.py, or set logo.model.weights=null for the "
                        "pretrained backbone"
                    )
                state = torch.load(self.weights, map_location="cpu", weights_only=True)
                model.load_state_dict(state["model"] if "model" in state else state)
        self.model = model.to(device).eval()
        self.fingerprint = f"{backbone}:{self.model.out_dim}:{image_size}:" + file_fingerprint(
            self.weights
        )

    def embed(self, images: list[np.ndarray]) -> np.ndarray:
        torch = _torch()
        if not images:
            return np.zeros((0, self.model.out_dim), np.float32)
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), self.batch_size):
                x = to_batch(images[i : i + self.batch_size], self.image_size,
                             self.model.mean, self.model.std).to(self.device)  # fmt: skip
                out.append(self.model(x).float().cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def build_embedder(config: dict, models_root: Path | None = None, weights="config") -> Embedder:
    """Embedder from ``config["logo"]["model"]``. ``weights`` overrides the configured file."""
    from plastisight.config import REPO_ROOT
    from plastisight.device import pick_device

    m = config["logo"]["model"]
    w = m.get("weights") if weights == "config" else weights
    if w:
        w = Path(w)
        w = w if w.is_absolute() else (models_root or REPO_ROOT) / w
    return Embedder(
        backbone=m["backbone"],
        embedding_dim=m["embedding_dim"],
        image_size=m["image_size"],
        weights=w,
        pretrained=m.get("pretrained", True),
        device=pick_device(config.get("device", "auto")),
        batch_size=config["logo"].get("batch_size", 32),
    )
