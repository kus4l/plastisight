# Evaluation harness and baselines (Step 7)

One harness measures every configuration the same way: the baselines now, and the fusion module
(Step 8) and conformal gate (Step 9) later. The baselines are frozen before fusion is built, so
fusion is compared against numbers that were fixed in advance.

## Baselines

| | Name | How it decides | Chosen on val |
|---|---|---|---|
| B1 | OCR only | fixed fusion with text weight w = 1 | unknown score, temperature |
| B2 | logo only | fixed fusion with w = 0 | unknown score, temperature |
| B3 | fixed global fusion weight | fused = w·text + (1−w)·logo, one w for every image | w, unknown score, temperature |
| B4 | B3 + softmax threshold | accept when the top probability ≥ t, otherwise defer | as B3, plus t |
| F | learned fusion (Step 8) | per-image weight from reliability signals (docs/fusion.md) | fitted on train; L2 strength and temperature on val |

**Common score vector (D050).** Both streams are put on the same list of classes: the brands in
`configs/brands.yaml` plus `unknown`. A brand a stream did not score gets 0. Scores are clipped to
[0, 1]. `unknown` gets a constant score, chosen on val. When no brand scores above it, `unknown`
wins. A softmax with temperature T turns the scores into probabilities. Settings are chosen by the
lowest negative log-likelihood (NLL) on val. NLL is a proper scoring rule, so it rewards both
accuracy and honest confidence.

**B4 threshold (D054).** t is the lowest threshold whose error rate among accepted val images is at
most `eval.alpha` (0.05, the same α as the Step 9 gate). The lowest such t is chosen because it
accepts the most images. If no threshold is safe on val, B4 defers everything.

## Which data is used for what

- Settings are chosen **only on val**, through `rows_for(rows, "tune")`.
- The measured partition is **test** (`eval.split: test`, through `rows_for(rows, "evaluate")`).
  `--split val` is allowed during development. Those results are labelled optimistic.
- **calib** and **train** are refused: calib belongs to the conformal gate alone.
- The manifest must pass the leakage check before anything runs.
- A test changes the evaluated images completely and checks that no tuned setting changes
  (`test_tuning_never_looks_at_the_evaluated_records`).

## Metrics (D051)

| Metric | Meaning | Better |
|---|---|---|
| top-1 / top-3 | true class is the most likely / among the three most likely | higher |
| macro-F1 | mean F1 over the classes that occur in the true labels | higher |
| per-class F1 | precision, recall, F1 and support per class (in results.json) | higher |
| ECE | expected calibration error, 15 equal-width bins of top probability | lower |
| Brier | mean squared error of the probability vector | lower |
| AURC | mean error rate over all coverage levels, accepting the most confident first | lower |
| coverage / risk (B4) | share of images accepted / error rate among them | — / lower |

Every metric is also broken down **by damage level** (0–3, or "not given" for public data). The
time per stage (detector, text, logo, fusion) is reported as the median and 90th percentile.

**Confidence intervals** come from an item-level bootstrap: whole items are resampled, as in the
splits, 1,000 times, giving a 95 % percentile interval.

**Three seeds (D053).** Each configuration runs once per seed (`eval.seeds`). The seeds drive the
bootstrap and, from Step 8, the learned fusion model. The B1–B4 grid search has no randomness, so
its numbers are identical across seeds. The spread across seeds is still reported, as
`seed_sd = 0`. The detector and logo model are not retrained per seed (see open decisions).

## Speed: stream cache (D052)

OCR and sliding windows are the slow part, and the baselines differ only in how the two score
lists are combined. So each image's stream outputs are saved once to
`runs/eval_cache/streams_<hash>.jsonl`. The hash covers the manifest and every detector, text and
logo setting, including the model fingerprints, so any change starts a new cache. An interrupted
run continues where it stopped. Only the detector's most confident box is used, because a labelled
photo shows one item.

## Running it on the PC

```
:: once: split the dev set (engineering use only)
python scripts\make_splits.py data\dev\manifest.csv data\dev\manifest_split.csv

:: all four baselines on the dev test part (the first run computes the streams, a few minutes)
python scripts\evaluate.py

:: print a saved result again
python scripts\evaluate.py --report runs\eval\dev_test

:: ablations reuse the same harness, e.g. without the item detector or with ImageNet logo features
python scripts\evaluate.py eval.use_detector=false --label dev_test_no_detector
python scripts\evaluate.py eval.also_whole_image=true --label dev_test_crop_and_whole
python scripts\evaluate.py logo.model.weights=null logo.gallery.index=models/logo/gallery_pretrained.faiss logo.gallery.meta=models/logo/gallery_pretrained.json --label dev_test_imagenet_logo
```

The last command needs a gallery built with the same setting first:
`python scripts\build_gallery.py logo.model.weights=null logo.gallery.index=models/logo/gallery_pretrained.faiss logo.gallery.meta=models/logo/gallery_pretrained.json`.

Outputs in `runs\eval\<label>\`:
- `results.json`: all metrics, per-class F1, damage breakdown, tuned settings and per-image
  predictions;
- `reliability.png`: reliability diagrams;
- `risk_coverage.png`: risk–coverage curves.

Each baseline is logged as one run (stage `eval_baseline`) in `runs\experiments.jsonl`.

**The dev set has 60 images, so the val part is about 9 images and the test part about 15.** That
is enough to check that the harness works, but far too few for any conclusion. Dev-set numbers are
never reported.

## Trying a few new photos (before there are enough to split)

`scripts/trial_photos.py` runs every photo in a folder through the detector and both streams, in
three crop modes: `crop`, `whole` and `both` (D055). It prints one line per photo with each
stream's top brand and score. It chooses no settings and reports no scores: with a handful of
photos it is a check for wrong labels, missing brands or reference logos, crops that lose the
logo, and streams that find nothing (D056).

```
:: 1. put the photos in data\field_trial\photos\ (any names), then make a manifest template
python scripts\trial_photos.py --make-manifest data\field_trial

:: 2. open data\field_trial\manifest.csv in Excel and fill in, for every row:
::      brand         a name from configs\brands.yaml, or unknown
::      damage_level  0 intact, 1 light, 2 moderate, 3 severe
::      item_id       the same value for photos of the same physical item
::      packaging_type  optional, e.g. bottle, wrapper, sachet
::    Save as CSV (UTF-8).

:: 3. run it
python scripts\trial_photos.py data\field_trial\manifest.csv
```

A new brand first needs an entry in `configs\brands.yaml` (name, display_name, aliases for the
OCR, parent_company). For the logo stream, it also needs a few reference logo images in
`data\gallery\<name>\`, followed by `python scripts\build_gallery.py`. The trial warns when a
labelled brand has no reference logos. It also warns when a brands.yaml brand has the same name as
a LogoDet-3K brand the logo model was trained or tuned on, because its logo results are then
optimistic.
