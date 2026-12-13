# Data card

Which datasets PlastiSight uses, how each one is prepared, and what it may be used for.
Nothing in `data/` is committed to git. Logo images are never redistributed.

## Summary

| Dataset | Used for | Prepared by | Output (local only) |
|---|---|---|---|
| TACO (Proença & Simões, 2020) | Training the item detector (Step 4) | `scripts/prepare_taco.py` | `data/taco_yolo/` |
| LogoDet-3K (Wang et al., 2022) | Training and testing the logo embedding (Step 6) | `scripts/prepare_logodet.py` | `data/logodet_crops/` |
| Dev set (built from LogoDet-3K) | **Testing code only** | `scripts/build_devset.py` | `data/dev/`, `data/gallery/` |
| BrandWaste (Arbeláez-Estrada et al., 2025) | Optional development testing | not yet | |
| Field data (own photos) | Fusion fitting, tuning, calibration, final evaluation | own manifest + `scripts/make_splits.py` | `data/field/` |

## Run order

```powershell
python scripts/prepare_taco.py --preview 10                # 1. TACO: clone, download, convert
python scripts/prepare_logodet.py --check-only             # 2. LogoDet-3K: check the folder
python scripts/prepare_logodet.py                          #    crop logos + brand split
python scripts/build_devset.py                             # 3. dev set + gallery + splits
python scripts/check_leakage.py data/dev/manifest_split.csv --image-root data/dev
pytest                                                     # 4. includes the leakage test
```

## TACO

- **Source:** https://github.com/pedropro/TACO. `prepare_taco.py` clones it to `data/taco/repo` and
  runs TACO's own `download.py`, which fetches the 1,500 official images (it resumes if stopped).
  Only the official `annotations.json` is used, not the unofficial annotations.
- **Conversion:** all 60 litter categories are merged into one class, `item`. COCO boxes
  `[x, y, w, h]` become YOLO `cx cy w h` in 0-1. Boxes are clipped to the image, and boxes under
  1 px are dropped.
- **Orientation:** TACO's boxes refer to the image after its EXIF rotation is applied. Each image is
  saved upright with EXIF removed, and its size is checked against the annotation. Mismatches are
  skipped and counted (`orientation_mismatch`).
- **Size:** images whose longer side is over 2,048 px are downscaled. YOLO labels are relative, so
  they don't change.
- **Split:** seeded random 85/15 train/val by image (`data.taco.val_fraction`). This split is only
  for the detector. TACO is never used for brand evaluation.
- **Check by hand:** look at `data/taco_yolo/preview/`. The red boxes should sit on the litter.
- **Licence:** annotations are CC BY 4.0. The images come from Flickr under their owners' licences.
  Do not redistribute them.

## LogoDet-3K

- **Source:** download it yourself from https://github.com/Wangjing1551/LogoDet-3K-Dataset and unzip
  it to `data/LogoDet-3K/` so the layout is `Category/Brand/n.jpg` + `n.xml`. Check the licence
  terms there. Use it for research only and do not redistribute.
- **Crops:** every VOC box is cropped with 5% padding into
  `data/logodet_crops/crops/<brand_id>/`. Boxes under 16 px are skipped. `crops.csv` lists every
  crop with its source image, box and brand split.
- **Brand-level split:** whole brands go to train (≈80%), val (≈10%, for choosing the
  best epoch) or test (≈10%, held out). The split is stratified by category and seeded. Recall@K on
  the test brands measures retrieval of brands the model has never seen.
- **Reserved brands:** LogoDet-3K brands listed under `logodet_names` in `configs/brands.yaml` are
  always put in test, so the logo model never trains on brands we search for.

## Dev set (testing only)

- Built from LogoDet-3K images of the brands in `brands.yaml`, plus images of other brands labelled
  `unknown`. `source = dev`, and each image is its own item.
- For each brand, 5 images are cropped into the reference gallery (`data/gallery/<brand>/`) and 12
  **different** images become query photos. No image is both.
- These are clean product photos, not damaged waste. **No result on this set may be reported as
  an evaluation result.**

## Field data (later)

Write a manifest CSV (see `docs/data_contracts.md`), then:

```powershell
python scripts/validate_manifest.py data/field/manifest.csv --image-root data/field --brands configs/brands.yaml
python scripts/make_splits.py data/field/manifest.csv data/field/manifest_split.csv
```

Splits are item-level and stratified by brand and damage level, using provisional fractions of
40/15/20/25 for train/val/calib/test. Once a manifest has splits, `make_splits.py` refuses to
re-split it unless you pass `--resplit`.

## Which partition may be used for what

Code gets labelled rows only through `plastisight.data.leakage.rows_for(rows, purpose)`:

| Purpose | Partition | Used for |
|---|---|---|
| `fit` | train | fitting the fusion weight model |
| `tune` | val | fusion temperature, B3 fixed weight, B4 threshold |
| `calibrate` | calib | the conformal threshold only |
| `evaluate` | test | final reported results only |

`tests/unit/test_leakage.py` checks that these never overlap. Every time pytest runs, it also checks
every `data/**/manifest_split.csv` and `data/manifests/*.csv` on your machine for items, photos or
identical image files that appear in more than one partition.
