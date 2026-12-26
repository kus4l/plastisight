"""End-to-end logo stream on synthetic LogoDet-3K data (CPU, tiny model, no downloads):

prepare crops -> split check (incl. a brand folder that exists in two categories) -> smoke
training -> resume -> gallery -> dev-set evaluation, plus the refusals: an unsafe split stops
training, and a gallery built with other weights is refused.
"""

import csv
import json

import pytest

from plastisight.config import load_config
from plastisight.data.logodet import read_crops_csv, write_crops_csv
from plastisight.logo.gallery import Gallery, GalleryMismatchError
from plastisight.logo.model import build_embedder
from plastisight.logo.stream import build_logo_stream
from tests.helpers import run_script
from tests.synthetic import make_logodet, noise_image, voc_xml

pytestmark = [pytest.mark.integration, pytest.mark.slow]
pytest.importorskip("timm")
pytest.importorskip("faiss")
pytest.importorskip("pytorch_metric_learning")


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("logo")
    root = make_logodet(tmp / "LogoDet-3K", images_per_brand=12)
    # A second "Nestle" folder in another category: its brand ID gets a category prefix
    # ("drinks__nestle"), and it must still be held out.
    for n in range(1, 7):
        noise_image(root / "Drinks" / "Nestle" / f"{n}.jpg", (96, 64), 9000 + n)
        voc_xml(root / "Drinks" / "Nestle" / f"{n}.xml", "Nestle", (96, 64), [(10, 10, 60, 50)])
    return tmp


def data_overrides(ws):
    return [
        f"data.logodet.root={ws.as_posix()}/LogoDet-3K",
        f"data.logodet.crops_dir={ws.as_posix()}/crops",
        f"data.devset.out_dir={ws.as_posix()}/dev",
        f"data.gallery_dir={ws.as_posix()}/gallery",
        "data.devset.unknown_images=6",
        "data.devset.images_per_brand=4",
        "data.devset.gallery_per_brand=3",
    ]


def logo_overrides(ws, weights="null"):
    return [
        "logo.model.backbone=resnet18",
        "logo.model.pretrained=false",
        "logo.model.image_size=64",
        "logo.model.embedding_dim=16",
        f"logo.model.weights={weights}",
        f"logo.train.crops_csv={ws.as_posix()}/crops/crops.csv",
        f"logo.train.crops_dir={ws.as_posix()}/crops",
        f"logo.train.out_dir={ws.as_posix()}/runs",
        f"logo.gallery.dir={ws.as_posix()}/gallery",
        f"logo.gallery.index={ws.as_posix()}/models/gallery.faiss",
        f"logo.gallery.meta={ws.as_posix()}/models/gallery.json",
        "logo.smoke.train_brands=10",
        "logo.smoke.val_brands=5",
        "logo.smoke.samples_per_epoch=64",
        "logo.smoke.batch_size=16",
        "logo.train.val.gallery_per_brand=2",
        "logo.train.val.queries_per_brand=3",
        "num_workers=0",
        "device=cpu",
        f"paths.experiment_log={ws.as_posix()}/log.jsonl",
    ]


def test_prepare_and_split_check(ws):
    code, out = run_script("prepare_logodet.py", *data_overrides(ws))
    assert code == 0, out
    code, out = run_script("check_logo_split.py", *logo_overrides(ws))
    assert code == 0, out
    assert "pepsi jazz" in out and "pepsi lime" in out and "Coca-Cola" in out
    crops = read_crops_csv(ws / "crops" / "crops.csv")
    nestle_ids = {c.brand for c in crops if c.brand_name == "Nestle"}
    assert nestle_ids == {"drinks__nestle", "food__nestle"}  # both category-prefixed
    assert {c.brand_split for c in crops if c.brand in nestle_ids} == {"test"}
    assert "OK:" in out


def test_smoke_training_resume_gallery_and_eval(ws):
    code, out = run_script("train_logo.py", "--smoke", "--allow-cpu", *logo_overrides(ws),
                           "logo.smoke.epochs=1")  # fmt: skip
    assert code == 0, out
    best = ws / "runs" / "smoke" / "best.pt"
    assert best.is_file() and (ws / "runs" / "smoke" / "last.pt").is_file()
    run = json.loads((ws / "log.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert run["stage"] == "logo_smoke" and 0 <= run["metrics"]["val_recall_at_1"] <= 1
    assert 0 <= run["metrics"]["baseline_val_recall_at_1"] <= 1
    assert "pretrained baseline" in out

    # Interrupted after epoch 1 of 2: --resume continues at epoch 2.
    code, out = run_script("train_logo.py", "--smoke", "--allow-cpu", "--resume",
                           *logo_overrides(ws), "logo.smoke.epochs=2")  # fmt: skip
    assert code == 0, out
    assert "resumed" in out and "epoch 2/2" in out
    run = json.loads((ws / "log.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert run["metrics"]["epochs_run"] == 2
    assert "baseline_val_recall_at_1" in run["metrics"]  # kept across the resume
    assert run["metrics"]["epochs_this_session"] == 1

    # Resuming a finished run trains nothing and says so in the log.
    code, out = run_script("train_logo.py", "--smoke", "--allow-cpu", "--resume",
                           *logo_overrides(ws), "logo.smoke.epochs=2")  # fmt: skip
    assert code == 0 and "Nothing left to train" in out
    run = json.loads((ws / "log.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert run["metrics"]["epochs_this_session"] == 0 and "already finished" in run["notes"]

    code, out = run_script("build_devset.py", *data_overrides(ws))
    assert code == 0, out
    code, out = run_script("build_gallery.py", *logo_overrides(ws, best.as_posix()))
    assert code == 0, out
    assert "coca_cola" in out

    code, out = run_script(
        "eval_logo.py", "--manifest", ws / "dev" / "manifest.csv", "--out-dir", ws / "eval",
        *logo_overrides(ws, best.as_posix()),
    )  # fmt: skip
    assert code == 0, out
    run = json.loads((ws / "log.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert run["stage"] == "logo_dev_eval"
    assert 0 <= run["metrics"]["known_top1"] <= 1
    assert "auroc_known_vs_unknown" in run["metrics"]

    # The stream works in-process and returns a valid LogoResult.
    cfg = load_config("logo.yaml", overrides=logo_overrides(ws, best.as_posix()))
    stream = build_logo_stream(cfg)
    from plastisight.imageio import load_rgb

    img = load_rgb(next((ws / "dev" / "images").rglob("*.jpg")))
    res = stream.run(img)
    assert res.brand_scores and res.retrieved_ids
    assert res.margin == pytest.approx(
        res.brand_scores[0].score - (res.brand_scores[1].score if len(res.brand_scores) > 1 else 0)
    )

    # A gallery built with other weights is refused.
    other = build_embedder(load_config("logo.yaml", overrides=logo_overrides(ws)))
    g = cfg["logo"]["gallery"]
    with pytest.raises(GalleryMismatchError):
        Gallery.load(g["index"], g["meta"], fingerprint=other.fingerprint)


def test_pretrained_baseline_gallery_matches_its_own_logos(ws):
    # Gallery and queries built in different processes must use the same network: a reference
    # logo queried against the gallery finds itself with similarity ~1.
    over = logo_overrides(ws) + [
        f"logo.gallery.index={ws.as_posix()}/models/base.faiss",
        f"logo.gallery.meta={ws.as_posix()}/models/base.json",
        "logo.proposals.mode=whole",
    ]
    code, out = run_script("build_gallery.py", *over)
    assert code == 0, out
    stream = build_logo_stream(load_config("logo.yaml", overrides=over))
    from plastisight.imageio import load_rgb

    ref = next((ws / "gallery" / "coca_cola").glob("*.jpg"))
    res = stream.run(load_rgb(ref))
    assert res.brand_scores[0].brand == "coca_cola"
    assert res.brand_scores[0].score > 0.99


def test_unsafe_split_stops_training(ws, tmp_path):
    crops = read_crops_csv(ws / "crops" / "crops.csv")
    leaked = next(c for c in crops if c.brand_name == "pepsi jazz")
    leaked.brand_split = "train"
    bad = tmp_path / "crops.csv"
    write_crops_csv(crops, bad)
    over = [o for o in logo_overrides(ws) if not o.startswith("logo.train.crops_csv")]
    over.append(f"logo.train.crops_csv={bad.as_posix()}")
    code, out = run_script("check_logo_split.py", *over)
    assert code == 1 and "pepsi jazz" in out and "NOT SAFE" in out
    code, out = run_script("train_logo.py", "--smoke", "--allow-cpu", *over)
    assert code == 1 and "Stopping" in out
    with bad.open(encoding="utf-8") as f:
        assert any(r["brand_split"] == "train" for r in csv.DictReader(f))
