# Logo stream (Step 6)

The logo stream compares the item crop with a local gallery of reference logos and scores each
brand by its best match. Code: `src/plastisight/logo/`. Settings: `configs/logo.yaml`.

```
item crop ──► whole crop + sliding windows ──► embedding model ──► FAISS search in the gallery
          ──► best cosine similarity per brand ──► LogoResult
```

## Interface

```python
from plastisight.config import load_config
from plastisight.logo.stream import build_logo_stream

stream = build_logo_stream(load_config("logo.yaml"))   # model + gallery are loaded once
result = stream.run(crop)                    # or stream.run_detection(detection)
result.brand_scores    # [BrandScore(brand="coca_cola", score=0.83), ...] cosine, best first
result.margin          # top-1 minus top-2 similarity
result.retrieved_ids   # which reference logo matched each brand (evidence trail)
```

- **A brand with no reference logos** (sprite, lays, pringles for now) never appears. Only the
  text stream can name it.
- **Switched off:** `logo.enabled=false` always returns an empty `LogoResult` (the text-only
  ablation).
- **The scores are raw cosine similarities**, not probabilities. Turning them into probabilities,
  and deciding what is "unknown", is the job of fusion (Step 8) and the gate (Step 9) (D044).

## How it finds the logo: sliding windows (D041)

The gallery holds tight logo crops, but the detector gives the whole item. So the crop is
embedded whole and through square windows at 75% and 50% of its shorter side, with 50% overlap
(at most 24 windows). Each brand keeps its best similarity over all windows.
`logo.proposals.mode=whole` turns the windows off (ablation).

## The model (D040)

- A **ConvNeXt-Tiny** backbone (`convnext_tiny.fb_in22k` from timm, ImageNet-22k pretrained, MIT
  licence), plus a linear layer to a 256-number embedding, scaled to length 1.
- Inputs are **letterboxed** to 224 × 224 (fitted and padded with grey), so wide logos keep their
  shape.
- **Fine-tuned with ArcFace** (pytorch-metric-learning) on the LogoDet-3K **train** brands. The
  training images are degraded like waste photos: blur, noise, JPEG, glare, holes, partial
  logos, rotation, perspective and greyscale.
- **The best epoch is chosen on the val brands** by open-set retrieval. The model has never seen
  these brands. For each val brand, 2 crops are the references and up to 10 other crops (from
  other photos) are the queries. Recall@1 is the share of queries whose nearest brand is right.
- **Test brands are never read** during training or model selection. That includes every
  brands.yaml brand (D042).
- `logo.model.weights=null` uses the pretrained backbone's own features (768 numbers), without
  the projection layer and without fine-tuning. This is the baseline for "does metric learning
  help?" (D046).

## The reserved brands check (D042)

Before training, `train_logo.py` checks that every LogoDet-3K folder of every brands.yaml brand
is in **test** only, and stops if not. You can run the check on its own with
`python scripts\check_logo_split.py`. It lists each folder, for example `'pepsi jazz'`,
`'pepsi lime'`, `'Coca-Cola'` and `'Nestle'`, with its crop count and split.

**Fixed in this step:** when two LogoDet-3K categories both have a folder with the same name, the
brand IDs get a category prefix (`food__nestle`). The old split code compared brand IDs with the
brands.yaml names, so such a folder would **not** have been held out. It now compares the
original folder names. Please re-run `prepare_logodet.py` once (below).

## Run on the PC (Command Prompt)

```
cd D:\fyp\plastisight
.venv\Scripts\activate
git pull

:: 1. Redo the brand split with the fix, then check it (crops are reused, only the split is redone)
python scripts\prepare_logodet.py
python scripts\check_logo_split.py

:: 2. Baseline with the pretrained backbone (no training): gallery, then dev-set evaluation
python scripts\build_gallery.py logo.model.weights=null
python scripts\eval_logo.py logo.model.weights=null
python scripts\eval_logo.py logo.model.weights=null logo.proposals.mode=whole

:: 3. Smoke test (a few minutes), then the full training (several hours, see below)
python scripts\train_logo.py --smoke
python scripts\train_logo.py

:: 4. Gallery with the fine-tuned model, then evaluate
python scripts\build_gallery.py
python scripts\eval_logo.py
python scripts\eval_logo.py logo.proposals.mode=whole
python scripts\eval_logo.py --summary
```

- **How long?** Every 100 steps the log prints crops per second and the minutes left in the epoch.
  An epoch is 60,000 crops, plus about half a minute of validation. At 100 crops/s that is about
  10 minutes per epoch, so up to 5 hours for 30 epochs, less if early stopping kicks in. You can
  stop with Ctrl+C at any time and `--resume` later.
- **Baseline first:** before epoch 1, the script measures val recall@1 of the pretrained backbone
  with no training (D047). Fine-tuning has to beat that number to be worth it.
- **Interrupted?** `python scripts\train_logo.py --resume` continues from the last finished epoch
  (`runs\logo\main\last.pt`). The settings must be the same as before.
- **Out of GPU memory?** Add `logo.train.batch_size=16`.
- **Slow D: drive:** each epoch reads about 60,000 small crops. Lower `logo.train.samples_per_epoch`
  if the data loader is the bottleneck. GPU use well under 100% in Task Manager is the sign.
- The first run downloads the ConvNeXt weights (about 110 MB) from Hugging Face.

## Reading the evaluation table

| Column | Meaning |
|---|---|
| right brand | known-brand dev images where the top logo brand is correct |
| right in top 3 | the correct brand is among the first three (always 1.00 while the gallery has only 3 brands) |
| score known / unknown | mean best similarity on known-brand / unknown-brand images |
| known vs unknown | AUROC: how well the best similarity separates known from unknown (1.0 = perfectly, 0.5 = chance) |
| median ms | time per image |

The logo stream always names *some* nearest brand, so "right brand" alone says nothing about
unknown images. The known-vs-unknown column shows whether the gate will be able to tell them
apart. Dev-set numbers are for engineering choices only and are never reported as results.

## Scripts

| Script | What it does |
|---|---|
| `check_logo_split.py` | checks the reserved brands are held out; exit code 1 if not |
| `train_logo.py` | metric-learning fine-tuning; `--smoke`, `--resume`, `--name`; logs the run |
| `build_gallery.py` | embeds `data\gallery\<brand>\` into `models\logo\gallery.faiss` |
| `eval_logo.py` | logo stream on the dev set; logs the run; `--summary` prints the table |
