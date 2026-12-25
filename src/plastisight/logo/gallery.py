"""The reference logo gallery: embeddings of the local reference logos in a FAISS index.

    data/gallery/<brand>/*.jpg  --embed-->  models/logo/gallery.faiss + gallery.json

The gallery stays on this machine (rule 8: no trademark logos in git). ``gallery.json`` records,
for each vector, the image path and brand, plus the fingerprint of the model that made the
embeddings. Loading a gallery with a different model is refused, because the vectors would no
longer be comparable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from plastisight.data.brands import BrandCatalog
from plastisight.imageio import load_rgb


class GalleryMismatchError(RuntimeError):
    pass


@dataclass
class Gallery:
    embeddings: np.ndarray  # (N, D) float32, unit length
    ids: list[str]  # reference image path relative to the gallery folder
    brands: list[str]
    fingerprint: str  # model that produced the embeddings
    _index: object = None

    def __post_init__(self):
        if len(self.ids) != len(self.brands) or len(self.ids) != len(self.embeddings):
            raise ValueError("ids, brands and embeddings must have the same length")

    @property
    def index(self):
        if self._index is None:
            import faiss

            index = faiss.IndexFlatIP(self.embeddings.shape[1])  # inner product = cosine here
            if len(self.embeddings):
                index.add(np.ascontiguousarray(self.embeddings, dtype=np.float32))
            self._index = index
        return self._index

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(similarities, gallery positions), each (Q, k'), with k' = min(k, len(gallery))."""
        k = min(k, len(self))
        if k == 0 or len(queries) == 0:
            return np.zeros((len(queries), 0), np.float32), np.zeros((len(queries), 0), np.int64)
        return self.index.search(np.ascontiguousarray(queries, dtype=np.float32), k)

    def save(self, index_path: str | Path, meta_path: str | Path) -> None:
        import faiss

        index_path, meta_path = Path(index_path), Path(meta_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        meta = {"fingerprint": self.fingerprint, "ids": self.ids, "brands": self.brands}
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, index_path: str | Path, meta_path: str | Path, fingerprint: str | None = None):
        import faiss

        index_path, meta_path = Path(index_path), Path(meta_path)
        if not index_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(
                f"no logo gallery at {index_path}; build it with scripts/build_gallery.py"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if fingerprint is not None and meta["fingerprint"] != fingerprint:
            raise GalleryMismatchError(
                f"the gallery was built with model {meta['fingerprint']}, but the current model "
                f"is {fingerprint}. Rebuild it: python scripts/build_gallery.py"
            )
        index = faiss.read_index(str(index_path))
        emb = index.reconstruct_n(0, index.ntotal) if index.ntotal else np.zeros((0, index.d))
        return cls(np.asarray(emb, np.float32), meta["ids"], meta["brands"],
                   meta["fingerprint"], index)  # fmt: skip


def gallery_images(catalog: BrandCatalog, gallery_dir: str | Path) -> list[tuple[str, str, Path]]:
    """(id, brand, path) for every reference logo of every brands.yaml brand."""
    gallery_dir = Path(gallery_dir)
    items = []
    for brand, paths in catalog.reference_logo_paths(gallery_dir).items():
        for p in paths:
            try:
                rid = p.relative_to(gallery_dir).as_posix()
            except ValueError:
                rid = p.as_posix()
            items.append((rid, brand, p))
    return items


def build_gallery(embedder, catalog: BrandCatalog, gallery_dir: str | Path) -> Gallery:
    """Embed every reference logo. Brands without reference logos are simply absent: the logo
    stream cannot support them, and only the text stream can name them."""
    items = gallery_images(catalog, gallery_dir)
    emb = embedder.embed([load_rgb(p) for _, _, p in items])
    if not items:
        emb = np.zeros((0, embedder.model.head.out_features), np.float32)
    return Gallery(emb, [i for i, _, _ in items], [b for _, b, _ in items], embedder.fingerprint)
