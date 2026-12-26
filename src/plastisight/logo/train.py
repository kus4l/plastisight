"""Metric-learning fine-tuning of the logo embedding on LogoDet-3K training brands.

Each epoch draws ``samples_per_epoch`` crops with ``m_per_class`` crops per brand per batch,
trains with ArcFace (or another pytorch-metric-learning loss), then measures open-set retrieval
on the val brands (recall@1: is the nearest val brand the right one?). The best epoch by val
recall@1 is kept. ``last.pt`` is written after every epoch, so an interrupted run continues with
``resume=True`` from the next epoch.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np

from plastisight.config import REPO_ROOT, config_hash
from plastisight.data.logodet import read_crops_csv
from plastisight.logo.data import (
    CropDataset,
    build_train_transform,
    crops_of,
    label_map,
    retrieval_split,
    subsample_brands,
)
from plastisight.logo.metrics import retrieval_metrics
from plastisight.logo.model import build_model


class ResumeError(RuntimeError):
    pass


def _make_loss(train_cfg: dict, num_classes: int, dim: int):
    from pytorch_metric_learning import losses

    name = train_cfg["loss"]
    if name == "arcface":
        a = train_cfg.get("arcface", {})
        return losses.ArcFaceLoss(num_classes, dim, margin=a.get("margin", 28.6),
                                  scale=a.get("scale", 64))  # fmt: skip
    if name == "proxy_anchor":
        return losses.ProxyAnchorLoss(num_classes, dim)
    if name == "multi_similarity":
        return losses.MultiSimilarityLoss()
    raise ValueError(f"unknown loss {name!r}; use arcface, proxy_anchor or multi_similarity")


def resume_key(cfg: dict, labels: dict[str, int]) -> str:
    """Settings that must not change between an interrupted run and its continuation."""
    m, t = cfg["logo"]["model"], cfg["logo"]["train"]
    keep = {
        "model": {k: m[k] for k in ("backbone", "embedding_dim", "image_size")},
        "train": {k: v for k, v in t.items() if k not in ("epochs", "patience", "out_dir")},
        "brands": sorted(labels),
        "seed": cfg["seed"],
    }
    return config_hash(keep)


def embed_crops(model, crops, root, image_size, device, batch_size=64, num_workers=0):
    import torch

    ds = CropDataset(crops, root, {c.brand: 0 for c in crops}, image_size, model.mean, model.std)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
    out = []
    model.eval()
    with torch.inference_mode():
        for x, _ in loader:
            out.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.out_dim), np.float32)


def train_logo(
    cfg: dict,
    out_dir: Path,
    device: str,
    smoke: bool = False,
    resume: bool = False,
    log=print,
) -> dict:
    """Train; return a summary for the experiment log. Writes ``out_dir/{last,best}.pt``."""
    import torch

    lg = cfg["logo"]
    t = dict(lg["train"])
    m = lg["model"]
    seed = cfg["seed"]
    if smoke:
        s = lg["smoke"]
        t.update(epochs=s["epochs"], samples_per_epoch=s["samples_per_epoch"],
                 batch_size=s["batch_size"], patience=s["epochs"])  # fmt: skip
    root = REPO_ROOT / t["crops_dir"]  # an absolute path in the config stays as it is
    crops = read_crops_csv(REPO_ROOT / t["crops_csv"])
    train_crops, val_crops = crops_of(crops, "train"), crops_of(crops, "val")
    if smoke:
        train_crops = subsample_brands(train_crops, lg["smoke"]["train_brands"], seed)
        val_crops = subsample_brands(val_crops, lg["smoke"]["val_brands"], seed)
    labels = label_map(train_crops)
    if len(labels) < 2:
        raise ValueError("need at least 2 training brands")
    v = t["val"]
    val_gallery, val_queries = retrieval_split(
        val_crops, v["gallery_per_brand"], v["queries_per_brand"], seed
    )
    n_val = len({c.brand for c in val_gallery})
    log(
        f"train: {len(train_crops)} crops of {len(labels)} brands; "
        f"val: {len(val_queries)} queries against {n_val} brands"
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = build_model(m["backbone"], m["embedding_dim"], pretrained=m.get("pretrained", True))
    model.to(device)
    loss_fn = _make_loss(t, len(labels), m["embedding_dim"]).to(device)
    head_lr = t["lr"] * 10
    groups = [
        {"params": model.backbone.parameters(), "lr": t["lr"]},
        {"params": model.head.parameters(), "lr": head_lr},
    ]
    loss_params = list(loss_fn.parameters())
    if loss_params:
        groups.append({"params": loss_params, "lr": head_lr})
    opt = torch.optim.AdamW(groups, weight_decay=t["weight_decay"])

    from pytorch_metric_learning.samplers import MPerClassSampler

    ds = CropDataset(train_crops, root, labels, m["image_size"], model.mean, model.std,
                     build_train_transform(t.get("augment")))  # fmt: skip
    batch = t["batch_size"] - t["batch_size"] % t["m_per_class"]
    sampler = MPerClassSampler(ds.targets, t["m_per_class"], batch_size=batch,
                               length_before_new_iter=t["samples_per_epoch"])  # fmt: skip
    workers = cfg.get("num_workers", 0)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch, sampler=sampler, num_workers=workers, drop_last=True,
        pin_memory=device == "cuda", persistent_workers=workers > 0,
    )  # fmt: skip
    steps_per_epoch = max(1, len(loader))
    total = steps_per_epoch * t["epochs"]
    warm = steps_per_epoch * t.get("warmup_epochs", 0)

    def lr_factor(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    use_amp = bool(t.get("amp", True)) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    key = resume_key(cfg, labels)
    start_epoch, best, best_epoch, stale, history = 0, -1.0, -1, 0, []
    if resume and last_path.is_file():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        if ck["resume_key"] != key:
            raise ResumeError(
                f"{last_path} was made with different settings or brands; start a new run "
                "(--name) or delete it"
            )
        model.load_state_dict(ck["model"])
        loss_fn.load_state_dict(ck["loss"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, best_epoch = ck["epoch"] + 1, ck["best"], ck["best_epoch"]
        stale, history = ck["stale"], ck["history"]
        random.setstate(ck["py_rng"])
        np.random.set_state(ck["np_rng"])
        torch.set_rng_state(ck["torch_rng"])
        log(f"resumed from {last_path} at epoch {start_epoch + 1}")
    elif resume:
        log(f"nothing to resume in {out_dir}; starting from scratch")

    baseline = {}
    if start_epoch == 0:
        # The same val retrieval with the pretrained backbone's own features (no training): the
        # number fine-tuning has to beat (D047).
        base = build_model(m["backbone"], m["embedding_dim"], pretrained=m.get("pretrained", True),
                           project=False).to(device)  # fmt: skip
        g = embed_crops(base, val_gallery, root, m["image_size"], device, num_workers=workers)
        q = embed_crops(base, val_queries, root, m["image_size"], device, num_workers=workers)
        baseline = retrieval_metrics(q, [c.brand for c in val_queries], g,
                                     [c.brand for c in val_gallery])  # fmt: skip
        del base
        log(f"pretrained baseline (no training): val recall@1 {baseline.get('recall_at_1', 0):.3f}")
    elif resume and last_path.is_file():
        baseline = ck.get("baseline", {})

    t_start = time.time()
    epochs_this_session = 0
    for epoch in range(start_epoch, t["epochs"]):
        if stale >= t["patience"]:
            log(f"early stop: no val improvement for {stale} epochs")
            break
        model.train()
        t0, losses_seen = time.time(), []
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                emb = model(x)
            loss = loss_fn(emb.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses_seen.append(float(loss.detach()))
            if (step + 1) % 100 == 0:
                rate = (step + 1) * batch / (time.time() - t0)
                eta = (steps_per_epoch - step - 1) * batch / rate / 60
                log(f"  epoch {epoch + 1} step {step + 1}/{steps_per_epoch} "
                    f"loss {np.mean(losses_seen[-100:]):.3f}  {rate:.0f} crops/s  "
                    f"~{eta:.0f} min left in this epoch")  # fmt: skip
        g = embed_crops(model, val_gallery, root, m["image_size"], device, num_workers=workers)
        q = embed_crops(model, val_queries, root, m["image_size"], device, num_workers=workers)
        vm = retrieval_metrics(q, [c.brand for c in val_queries], g, [c.brand for c in val_gallery])
        r1 = vm.get("recall_at_1", 0.0)
        entry = {"epoch": epoch + 1, "loss": float(np.mean(losses_seen)) if losses_seen else 0.0,
                 **{k: vm[k] for k in ("recall_at_1", "recall_at_5", "mean_margin") if k in vm},
                 "seconds": round(time.time() - t0, 1)}  # fmt: skip
        history.append(entry)
        epochs_this_session += 1
        improved = r1 > best
        if improved:
            best, best_epoch, stale = r1, epoch + 1, 0
            torch.save({"model": model.state_dict(), "labels": labels, "epoch": epoch + 1,
                        "val": vm}, best_path)  # fmt: skip
        else:
            stale += 1
        torch.save(
            {"model": model.state_dict(), "loss": loss_fn.state_dict(),
             "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
             "scaler": scaler.state_dict(), "epoch": epoch, "best": best,
             "best_epoch": best_epoch, "stale": stale, "history": history,
             "resume_key": key, "baseline": baseline, "py_rng": random.getstate(),
             "np_rng": np.random.get_state(),
             "torch_rng": torch.get_rng_state()},
            last_path,
        )  # fmt: skip
        log(f"epoch {epoch + 1}/{t['epochs']}: loss {entry['loss']:.3f}  val recall@1 {r1:.3f}"
            f"{'  (best)' if improved else ''}  [{entry['seconds']:.0f} s]")  # fmt: skip

    (out_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    best_entry = next((h for h in history if h["epoch"] == best_epoch), {})
    return {
        "best_epoch": best_epoch,
        "val_recall_at_1": best_entry.get("recall_at_1", 0.0),
        "val_recall_at_5": best_entry.get("recall_at_5", 0.0),
        "val_mean_margin": best_entry.get("mean_margin", 0.0),
        "baseline_val_recall_at_1": baseline.get("recall_at_1", 0.0),
        "baseline_val_recall_at_5": baseline.get("recall_at_5", 0.0),
        "epochs_run": len(history),
        "epochs_this_session": epochs_this_session,
        "train_brands": len(labels),
        "train_crops": len(train_crops),
        "val_brands": len({c.brand for c in val_gallery}),
        "val_queries": len(val_queries),
        "train_minutes": round((time.time() - t_start) / 60, 2),
        "history": history,
    }
