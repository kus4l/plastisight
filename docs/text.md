# Text stream (Step 5)

The text stream reads the text on a crop and turns it into brand scores. Code:
`src/plastisight/text/`. Settings: `configs/text.yaml`. Brands and their spellings:
`configs/brands.yaml` (`aliases`).

```
crop ──► resize (shorter side ≥ 320 px) ──► [glare reduction, off by default] ──► OCR engine
     ──► tokens ──► normalize + fuzzy match against the brands.yaml aliases ──► TextResult
```

## Interface

```python
from plastisight.config import load_config
from plastisight.text import build_text_stream

stream = build_text_stream(load_config("text.yaml"))   # OCR model is loaded once
result = stream.run(crop)                    # or stream.run_detection(detection)
result.brand_scores      # [BrandScore(brand="coca_cola", score=0.95), ...], best first
result.matches           # which OCR text matched which alias, and how confidently it was read
result.reliability       # mean OCR confidence, best match score, margin, token count
```

- **No text found:** `TextResult.empty()` (no tokens, no brands). Not an error.
- **Text found, but no brand:** tokens are kept, `brand_scores` is empty. Fusion can tell this
  apart from "no text": the stream read something and it was not a known brand.
- **Stream switched off:** `text.enabled=false` (or `text.engine=none`) always returns
  `TextResult.empty()` and never loads an OCR library. This is the logo-only ablation.
- **New brands:** add them to `brands.yaml` with their spellings. No code changes.

## How matching works

| OCR problem | Example | What the matcher does |
|---|---|---|
| Digit read for a letter | `C0ca-Cola`, `SPR1TE` | Also tries the text with look-alike digits as letters (`0`→o, `1`→l or i, `5`→s …) |
| A wrong or missing letter | `NESTLF`, `ringles`, `PEPS` | Fuzzy similarity (rapidfuzz Indel ratio, 0–1) |
| A word split in two | `COCA` `COLA` | Joins up to 3 neighbouring OCR tokens |
| Words run together | `CocaCola`, `cocacolazero` | Compares without spaces; finds an alias inside a longer word (score × 0.95) |
| Case, accents, punctuation | `Nestlé`, `LAY'S` | Same `normalize_text` as `brands.yaml` |

A brand counts only if its score is at least `match.min_score` (0.80, provisional, D031).
Aliases shorter than 5 letters (`coke`, `lays`) must match exactly, because one edit on a short
word turns everyday words into brands (`always` vs `lays` scores 0.80).

The brand score is **text similarity only**. How sure the OCR engine was is kept separately
(`LexiconMatch.ocr_confidence`, `reliability.mean_ocr_confidence`), so fusion (Step 8) learns how
much to trust each, instead of a hand-made formula here (D034).

## Install (Windows PC, Command Prompt)

### EasyOCR, in the main environment

EasyOCR runs on PyTorch. Install it with the **constraints file**, which tells pip that torch and
torchvision must stay at 2.5.1 / 0.20.1. Your CUDA builds already satisfy that, so pip keeps them.
If anything would need a different torch, pip stops with an error instead of quietly installing a
CPU-only torch (D032).

```
cd D:\fyp\plastisight
.venv\Scripts\activate
git pull
pip install -e ".[dev,ml,ocr-easy]" -c constraints\torch-cu121.txt
python scripts\check_env.py
```

`check_env.py` must still show `2.5.1+cu121` and CUDA available, with no warning. The first OCR
run downloads the EasyOCR weights (about 100 MB) into `models\ocr\easyocr\` (gitignored).

### PaddleOCR, in its own environment

PaddleOCR 3.8 runs on PaddlePaddle and brings its own OpenCV (`opencv-contrib-python`). Putting it
next to Ultralytics and PyTorch risks two OpenCV builds overwriting each other, so it gets its own
virtual environment. Nothing in it can touch `.venv`. It uses the CPU build from PyPI. The GPU build
for Windows comes from Paddle's own package index and needs a different CUDA version, so it is
only worth setting up if PaddleOCR clearly wins.

```
cd D:\fyp\plastisight
py -3.11 -m venv .venv-paddle
.venv-paddle\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[ocr-paddle]"
deactivate
```

The first PaddleOCR run downloads its models into `%USERPROFILE%\.paddlex\`.

## Chosen engine: PP-OCR through RapidOCR (D037)

The comparison picked the PP-OCR models (PaddleOCR). The pipeline runs them through **RapidOCR**
(ONNX Runtime, CPU) in the main `.venv`, so OCR, the detector and the logo stream run in one
process without PaddlePaddle. Install:

```
.venv\Scripts\activate
pip install -e ".[dev,ml,ocr-rapid]" -c constraints\torch-cu121.txt
python scripts\check_env.py
```

The first run downloads the ONNX models (from ModelScope) into `models\ocr\rapidocr\`.
The default is the **small** PP-OCRv6 model with the detector input capped at 960 px and the
text-orientation step on (D039). On the dev set it matched PaddleOCR's accuracy at about 0.3 s
per image on the CPU. `text.rapidocr.model_type` can be `tiny`, `small` or `medium`.
`text.rotation_retry=true` also tries the crop at 90°, 180° and 270° when no brand is found. It is
off until it is measured on rotated field photos. `compare_ocr.py` names each run after the model, for example
`rapidocr_medium`.

### Speed settings

`python scripts\ocr_speed_grid.py` tries several RapidOCR settings on the dev set in one go and
prints one table, with median time and time per stage (det = finding text, orient = text-line
orientation, rec = reading). `--dml` also runs on the GPU through DirectML. That needs
`onnxruntime-directml` **instead of** `onnxruntime`:

```
pip uninstall -y onnxruntime
pip install -e ".[dev,ml,ocr-rapid-dml]" -c constraints\torch-cu121.txt
python scripts\ocr_speed_grid.py --dml --only medium_min736_dml medium_max960_dml smalldet_mediumrec_max960_dml
```

## Compare the engines

Uses the dev set (`data\dev\manifest.csv`: LogoDet-3K images of coca_cola, nestle, pepsi and
unknown brands). For a real manifest the script uses only `val` rows and refuses to run without them;
test rows are never read. Dev-set numbers are for choosing an engine only and are never reported
as results.

```
.venv\Scripts\activate
python scripts\read_text.py data\dev\images\coca_cola --limit 3
python scripts\compare_ocr.py --engine easyocr
python scripts\compare_ocr.py --engine easyocr text.preprocess.glare_reduction=true
deactivate

.venv-paddle\Scripts\activate
python scripts\compare_ocr.py --engine paddleocr
deactivate

.venv\Scripts\activate
python scripts\compare_ocr.py --summary
```

Each run is logged in `runs\experiments.jsonl` (stage `text_ocr_compare`) and writes the tokens
and brands for each image to `runs\ocr_compare\<engine>.json`. The summary columns:

| Column | Meaning |
|---|---|
| right brand | known-brand images where the top text brand is correct |
| right brand in list | known-brand images where the correct brand is among the text brands |
| wrong brand | known-brand images where the top text brand is a different brand (the worst error) |
| brand on unknown | unknown images where the stream names any brand |
| no text | images where OCR found no usable text |
| ms/image | time per image, after the first (warm-up) image |

Note that PaddleOCR runs on the CPU here, with oneDNN switched off to avoid a PaddlePaddle 3.3
crash (D036), and EasyOCR runs on the GPU, so the speed column favours EasyOCR.

**Glare reduction** inpaints only thick bright blobs. White letters are left alone, because by
colour alone they look exactly like glare (D035). `--use-detector` reads the detector's top crop instead of the whole photo.

## Scripts

| Script | What it does |
|---|---|
| `read_text.py <image or folder>` | prints the OCR tokens and brand matches; `--save` writes the image as OCR saw it to `runs\read_text\` |
| `compare_ocr.py --engine <name>` | runs the stream on a labelled set, logs the run, prints the comparison table |

## Open questions

- **Sinhala and Tamil text.** Sri Lankan packaging often prints the brand in Latin letters, but
  not always. EasyOCR has a Tamil model (`ta`) and, as far as I know, none for Sinhala. PaddleOCR's
  Sinhala support has not been checked yet. If field photos show brand names only in Sinhala, the
  text stream will miss them and the logo stream must carry those brands. A recent comparison of
  zero-shot OCR on Sinhala and Tamil is a starting point:
  [arXiv 2507.18264](https://arxiv.org/abs/2507.18264).
- **`min_score`** (0.80) is a placeholder until it is tuned on the val partition (D031).
- **Rotated litter.** The dev images are almost all upright. The orientation step and the rotation
  retry must be measured on field val photos (D039).
