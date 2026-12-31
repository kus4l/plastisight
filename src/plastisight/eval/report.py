"""Tables and figures from a saved ``results.json`` (runs/eval/<label>/)."""

from __future__ import annotations

import json
from pathlib import Path

COLUMNS = [
    ("top1", "top-1", "{:.2f}"),
    ("top3", "top-3", "{:.2f}"),
    ("macro_f1", "macro-F1", "{:.2f}"),
    ("ece", "ECE", "{:.3f}"),
    ("brier", "Brier", "{:.3f}"),
    ("aurc", "AURC", "{:.3f}"),
    ("coverage", "coverage", "{:.2f}"),
    ("selective_risk", "risk", "{:.2f}"),
]


def _cell(m: dict, key: str, fmt: str, width: int = 10) -> str:
    v = m.get(key)
    return f"{'-':>{width}s}" if v is None else f"{fmt.format(v):>{width}s}"


def main_table(payload: dict) -> str:
    res = payload["results"]
    lines = [
        f"{payload['label']}: {payload['split']} ({payload['note']})",
        f"{'':4s} {'images':>6s} " + " ".join(f"{h:>10s}" for _, h, _ in COLUMNS)
        + f" {'ms/image':>10s}",
    ]  # fmt: skip
    for name, r in res.items():
        total = sum(v.get("median", 0.0) for v in r["latency_ms"].values())
        lines.append(
            f"{name:4s} {r['eval_images']:>6d} "
            + " ".join(_cell(r["overall"], k, f) for k, _, f in COLUMNS)
            + f" {total:>10.0f}"
        )
    lines.append("")
    lines.append("95% bootstrap intervals (items resampled):")
    for name, r in res.items():
        parts = []
        for k, h, _ in COLUMNS:
            if k in r["ci"]:
                lo, hi = r["ci"][k]
                parts.append(f"{h} {lo:.2f}-{hi:.2f}")
        lines.append(f"  {name}: " + ", ".join(parts))
    lines.append("")
    lines.append("Settings chosen on val:")
    for name, r in res.items():
        t = r["tuned"]
        if t.get("fusion") == "learned":
            lines.append(
                f"  {name}: learned weight (L2 {t['l2']:g}), unknown score "
                f"{t['unknown_score']:.2f}, temperature {t['temperature']:.3g}, mean text weight "
                f"{t.get('mean_text_weight_eval', float('nan')):.2f} on these images"
                + (f"  WARNING: {', '.join(t['at_grid_edge'])} at the end of its grid"
                   if t.get("at_grid_edge") else "")
            )  # fmt: skip
            continue
        s = (f"  {name}: text weight {t['text_weight']:.1f}, unknown score "
             f"{t['unknown_score']:.2f}, temperature {t['temperature']:g}")  # fmt: skip
        if t.get("threshold") is not None:
            s += f", threshold {t['threshold']:.4f} (val coverage {t['val_coverage']:.2f})"
        if t.get("at_grid_edge"):
            s += f"  WARNING: {', '.join(t['at_grid_edge'])} at the end of its grid"
        lines.append(s)
    return "\n".join(lines)


def damage_table(payload: dict) -> str:
    res = payload["results"]
    levels = sorted({lv for r in res.values() for lv in r["by_damage"]})
    lines = ["Top-1 by damage level (images):"]
    head = "".join(f"{lv:>14s}" for lv in levels)
    lines.append(f"{'':4s}{head}")
    for name, r in res.items():
        cells = []
        for lv in levels:
            m = r["by_damage"].get(lv)
            cells.append(f"{m['top1']:>8.2f} ({int(m['images']):>3d})" if m else f"{'-':>14s}")
        lines.append(f"{name:4s}" + "".join(cells))
    return "\n".join(lines)


def latency_table(payload: dict) -> str:
    res = payload["results"]
    first = next(iter(res.values()))["latency_ms"]
    stages = list(first)
    lines = ["Median ms per image by stage: " + ", ".join(
        f"{s} {first[s]['median']:.0f}" if s != "fusion" else f"{s} {first[s]['median']:.3f}"
        for s in stages
    )]  # fmt: skip
    return "\n".join(lines)


def report(path: Path) -> str:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    parts = [main_table(payload), damage_table(payload), latency_table(payload)]
    return "\n\n".join(parts)


def plot(path: Path) -> list[Path]:
    """Reliability diagrams and risk-coverage curves as PNGs next to results.json.
    Returns the files written (none if matplotlib is not installed)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    res = payload["results"]
    written = []

    n = len(res)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.4), squeeze=False)
    for ax, (name, r) in zip(axes[0], res.items(), strict=True):
        bins = [b for b in r["reliability"] if b["count"] > 0]
        width = r["reliability"][0]["hi"] - r["reliability"][0]["lo"]
        ax.bar([b["lo"] for b in bins], [b["accuracy"] for b in bins], width=width,
               align="edge", edgecolor="black", color="#4C78A8", label="accuracy")  # fmt: skip
        ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.set_title(f"{name}  ECE {r['overall']['ece']:.3f}")
        ax.set_xlabel("confidence (top probability)")
    axes[0][0].set_ylabel("accuracy")
    axes[0][0].legend(loc="upper left", fontsize=7)
    fig.suptitle(f"Reliability diagrams: {payload['label']} ({payload['note']})", fontsize=9)
    fig.tight_layout()
    out = path.parent / "reliability.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    written.append(out)

    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    for name, r in res.items():
        rc = r["risk_coverage"]
        ax.plot(rc["coverage"], rc["risk"], label=f"{name} (AURC {r['overall']['aurc']:.3f})")
    ax.set_xlabel("coverage (share of images accepted)")
    ax.set_ylabel("risk (error rate among accepted)")
    ax.set_xlim(0, 1), ax.set_ylim(0, None)
    ax.legend(fontsize=7)
    ax.set_title(f"Risk-coverage: {payload['label']}", fontsize=9)
    fig.tight_layout()
    out = path.parent / "risk_coverage.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    written.append(out)
    return written
