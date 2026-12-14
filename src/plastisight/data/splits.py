"""Item-level, stratified train / val / calib / test splits for manifests.

Rules (data rule 5 and decision D005):
- The unit that is split is the ITEM, not the photo: all photos of one physical item go to the
  same partition. Otherwise a model could be tested on a near-copy of a photo it was tuned on.
- Within that constraint we stratify by (brand, damage level), so every partition has a similar
  mix of brands and damage. Groups too small to spread over all partitions fall back to
  stratifying by brand only, and then to one shared pool of rare items.
- Splitting is seeded and deterministic: same manifest + same seed = same split.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from plastisight.contracts import ManifestRow, Split

SPLIT_ORDER = (Split.TRAIN, Split.VAL, Split.CALIB, Split.TEST)


def check_fractions(fractions: dict[str, float]) -> dict[Split, float]:
    parsed = {Split(k): float(v) for k, v in fractions.items()}
    if Split.UNASSIGNED in parsed:
        raise ValueError("'unassigned' cannot have a fraction")
    if any(v < 0 for v in parsed.values()):
        raise ValueError("fractions must be >= 0")
    if abs(sum(parsed.values()) - 1.0) > 1e-6:
        raise ValueError(f"fractions must sum to 1, got {sum(parsed.values()):.4f}")
    return {s: parsed.get(s, 0.0) for s in SPLIT_ORDER}


def allocate(
    n: int, fractions: dict[Split, float], behind: dict[Split, float] | None = None
) -> dict[Split, int]:
    """Split ``n`` items into whole counts that follow ``fractions`` as closely as possible
    (largest remainder method). Counts always add up to ``n``.

    ``behind`` (optional) says how many items each split is already short of its target from
    earlier groups. Left-over items go to the splits that are furthest behind, so rounding in many
    small groups does not add up to a biased total.
    """
    behind = behind or {s: 0.0 for s in fractions}
    exact = {s: n * f for s, f in fractions.items()}
    counts = {s: int(np.floor(v)) for s, v in exact.items()}
    left = n - sum(counts.values())
    shortfall = {s: exact[s] - counts[s] + behind.get(s, 0.0) for s in fractions}
    eligible = [s for s in fractions if fractions[s] > 0]
    order = sorted(eligible, key=lambda s: (-shortfall[s], SPLIT_ORDER.index(s)))
    for s in order[:left]:
        counts[s] += 1
    return counts


def _item_damage(rows: list[ManifestRow]) -> int:
    """An item's damage level = the most common level among its photos (-1 if none given)."""
    levels = [int(r.damage_level) for r in rows if r.damage_level is not None]
    if not levels:
        return -1
    return Counter(levels).most_common(1)[0][0]


def assign_splits(
    rows: list[ManifestRow], fractions: dict[str, float], seed: int
) -> list[ManifestRow]:
    """Return copies of ``rows`` with ``split`` filled in at item level."""
    fr = check_fractions(fractions)
    n_active = sum(1 for v in fr.values() if v > 0)

    items: dict[str, list[ManifestRow]] = defaultdict(list)
    for r in rows:
        items[r.item_id].append(r)

    # Decide each item's stratum, falling back to coarser groups when a group is too small.
    fine = {i: (rs[0].brand, _item_damage(rs)) for i, rs in items.items()}
    fine_counts = Counter(fine.values())
    brand_counts = Counter(rs[0].brand for rs in items.values())
    stratum = {}
    for item, key in fine.items():
        if fine_counts[key] >= n_active:
            stratum[item] = ("brand+damage", *key)
        elif brand_counts[key[0]] >= n_active:
            stratum[item] = ("brand", key[0])
        else:
            stratum[item] = ("rare",)

    groups: dict[tuple, list[str]] = defaultdict(list)
    for item, key in stratum.items():
        groups[key].append(item)

    rng = np.random.default_rng(seed)
    item_split: dict[str, Split] = {}
    behind = {s: 0.0 for s in SPLIT_ORDER}  # running shortfall of each split vs its target
    for key in sorted(groups, key=str):
        members = sorted(groups[key])
        order = [members[i] for i in rng.permutation(len(members))]
        counts = allocate(len(order), fr, behind)
        for s in SPLIT_ORDER:
            behind[s] += len(order) * fr[s] - counts[s]
        pos = 0
        for s in SPLIT_ORDER:
            for item in order[pos : pos + counts[s]]:
                item_split[item] = s
            pos += counts[s]

    return [r.model_copy(update={"split": item_split[r.item_id]}) for r in rows]


def split_summary(rows: list[ManifestRow]) -> dict:
    """Items, images, brands and damage levels per split."""
    summary: dict = {}
    for s in (*SPLIT_ORDER, Split.UNASSIGNED):
        part = [r for r in rows if r.split == s]
        if not part:
            continue
        summary[s.value] = {
            "items": len({r.item_id for r in part}),
            "images": len(part),
            "brands": dict(sorted(Counter(r.brand for r in part).items())),
            "damage": dict(
                sorted(
                    Counter(
                        r.damage_level.name.lower() if r.damage_level is not None else "-"
                        for r in part
                    ).items()
                )
            ),
        }
    return summary
