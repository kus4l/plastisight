"""Training and validation data for the logo embedding, from LogoDet-3K crops (Step 3).

Brand-level split (decision D019): the model is trained on ``train`` brands, the epoch is chosen
on ``val`` brands (open-set retrieval: brands the model has never seen), and ``test`` brands are
never read here. All brands.yaml brands are reserved to ``test``; ``check_split_for_training``
refuses to start if any of their folders shows up elsewhere.
"""

from __future__ import annotations

from collections import defaultdict

import albumentations as A
import numpy as np

from plastisight.data.brands import BrandCatalog
from plastisight.data.logodet import LogoCrop, check_reserved_held_out


class LogoSplitError(RuntimeError):
    pass


def check_split_for_training(crops: list[LogoCrop], catalog: BrandCatalog) -> dict:
    """Refuse to train unless (1) every crop has a split, (2) each brand is in one split only and
    (3) every LogoDet-3K folder of every brands.yaml brand is in ``test``. Returns the report of
    reserved folders (printed by the scripts)."""
    problems = []
    unassigned = sum(1 for c in crops if c.brand_split not in ("train", "val", "test"))
    if unassigned:
        problems.append(f"{unassigned} crops have no brand_split; run scripts/prepare_logodet.py")
    where: dict[str, set[str]] = defaultdict(set)
    for c in crops:
        where[c.brand].add(c.brand_split)
    multi = sorted(b for b, s in where.items() if len(s) > 1)
    if multi:
        problems.append(f"brands in more than one split: {multi[:5]}")
    names = {b.name: b.logodet_names for b in catalog.brands if b.logodet_names}
    report = check_reserved_held_out(crops, names)
    problems += report["problems"]
    if problems:
        raise LogoSplitError("logo split is not safe to train on:\n  " + "\n  ".join(problems))
    return report


def crops_of(crops: list[LogoCrop], split: str) -> list[LogoCrop]:
    if split == "test":
        raise LogoSplitError("test brands are never used for training or model selection")
    return [c for c in crops if c.brand_split == split]


def subsample_brands(crops: list[LogoCrop], n: int, seed: int) -> list[LogoCrop]:
    """Keep the crops of ``n`` brands chosen at random (seeded). Used by the smoke test."""
    brands = sorted({c.brand for c in crops})
    if n >= len(brands):
        return crops
    keep = set(np.random.default_rng(seed).choice(brands, n, replace=False).tolist())
    return [c for c in crops if c.brand in keep]


def label_map(crops: list[LogoCrop]) -> dict[str, int]:
    return {b: i for i, b in enumerate(sorted({c.brand for c in crops}))}


def retrieval_split(
    crops: list[LogoCrop], gallery_per_brand: int, queries_per_brand: int, seed: int
) -> tuple[list[LogoCrop], list[LogoCrop]]:
    """Per brand: ``gallery_per_brand`` crops as references, up to ``queries_per_brand`` OTHER
    crops as queries, never from the same source image as a reference (a photo with two copies
    of a logo would make the task too easy). Brands with too few crops are skipped."""
    rng = np.random.default_rng(seed)
    by_brand: dict[str, list[LogoCrop]] = defaultdict(list)
    for c in crops:
        by_brand[c.brand].append(c)
    gallery, queries = [], []
    for b in sorted(by_brand):
        cs = sorted(by_brand[b], key=lambda c: c.crop_id)
        cs = [cs[i] for i in rng.permutation(len(cs))]
        g = cs[:gallery_per_brand]
        g_imgs = {c.source_image for c in g}
        q = [c for c in cs[gallery_per_brand:] if c.source_image not in g_imgs][:queries_per_brand]
        if len(g) == gallery_per_brand and q:
            gallery += g
            queries += q
    return gallery, queries


class PartialCrop(A.ImageOnlyTransform):
    """Keep a random part of the logo (``keep`` = share of width and height), like a torn or
    folded label that shows only half of the brand name."""

    def __init__(self, keep=(0.6, 0.9), p=0.3):
        super().__init__(p=p)
        self.keep = tuple(keep)

    def get_params_dependent_on_data(self, params, data):
        h, w = params["shape"][:2]
        kh, kw = self.py_random.uniform(*self.keep), self.py_random.uniform(*self.keep)
        ch, cw = max(1, int(h * kh)), max(1, int(w * kw))
        return {"y": self.py_random.randint(0, h - ch), "x": self.py_random.randint(0, w - cw),
                "ch": ch, "cw": cw}  # fmt: skip

    def apply(self, img, x=0, y=0, ch=1, cw=1, **params):
        return np.ascontiguousarray(img[y : y + ch, x : x + cw])

    def get_transform_init_args_names(self):
        return ("keep",)


def build_train_transform(aug_cfg: dict | None):
    """Albumentations pipeline for training crops (``logo.train.augment``), or None."""
    if not aug_cfg or not aug_cfg.get("enabled", False):
        return None
    from plastisight.detector.augment import build_augmentations

    t: list = []
    if (c := aug_cfg.get("partial")) and c["p"] > 0:
        t.append(PartialCrop(keep=c["keep"], p=c["p"]))
    if (c := aug_cfg.get("geometric")) and c["p"] > 0:
        t.append(
            A.OneOf(
                [
                    A.Affine(
                        rotate=(-c["rotate"], c["rotate"]), scale=tuple(c["scale"]), fill=128, p=1.0
                    ),  # fmt: skip
                    A.Perspective(scale=(0.0, c["perspective"]), fill=128, p=1.0),
                ],
                p=c["p"],
            )
        )
    if (c := aug_cfg.get("grayscale")) and c["p"] > 0:
        t.append(A.ToGray(p=c["p"]))
    t += build_augmentations({**aug_cfg, "enabled": True})
    return A.Compose(t)


class CropDataset:
    """(image tensor, label) pairs for a list of crops. Picklable, so Windows data-loader worker
    processes can use it."""

    def __init__(self, crops, root, labels, image_size, mean, std, transform=None):
        self.paths = [str(root / c.crop_path) for c in crops]
        self.targets = [labels[c.brand] for c in crops]
        self.image_size, self.mean, self.std = image_size, mean, std
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from plastisight.imageio import load_rgb
        from plastisight.logo.model import to_batch

        img = load_rgb(self.paths[i])
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        return to_batch([img], self.image_size, self.mean, self.std)[0], self.targets[i]
