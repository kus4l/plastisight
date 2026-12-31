# Design decisions

One entry per non-trivial choice. Format: date, decision, alternatives considered, reason.
Status is *accepted* unless marked otherwise. Entries are not deleted; a changed decision gets a
new entry that refers to the old one.

---

## D001 · 2026-12-13 · Train on the RTX 2060 PC under WSL2; Colab as backup; Mac for development

- **Status:** partly superseded by D011 (native Windows instead of WSL2).

- **Decision:** Main training machine is the Windows 10 PC (RTX 2060, 6 GB VRAM, 16 GB RAM, 100 GB+
  free) running Ubuntu in WSL2. Free Google Colab is a backup for runs that do not fit in 6 GB.
  The MacBook M3 (8 GB, 256 GB) is used for coding, tests and the dashboard.
- **Alternatives:** Train on Colab free (T4, 16 GB VRAM); train on the Mac with Apple's MPS backend;
  native Windows instead of WSL2.
- **Reason:** NVIDIA CUDA is the best-supported target for PyTorch, Ultralytics and FAISS. A local
  machine has no session time limits or disconnects, which makes runs easier to reproduce and log.
  The Mac's 8 GB is shared by CPU and GPU, its disk is small for these datasets, and MPS still lacks
  some operations. WSL2 is chosen over native Windows because PaddleOCR and FAISS install much more
  reliably on Linux, and the same commands then work on Colab.

## D002 · 2026-12-13 · Append-only JSONL experiment log instead of MLflow

- **Decision:** Every training and evaluation run appends one JSON line to
  `runs/experiments.jsonl` with config, config hash, git commit and dirty flag, seed, dataset
  version, metrics, hardware and library versions. The file is committed to git.
- **Alternatives:** MLflow tracking server; Weights & Biases; CSV.
- **Reason:** One plain-text file is easy to read, diff and hand in as evidence, needs no server or
  account, and is append-only by construction (the code only opens it in append mode). Metrics are
  checked to be finite numbers, so placeholders like "TBD" cannot be logged as results. MLflow can
  be added later as a viewer if needed.

## D003 · 2026-12-13 · pydantic v2 for data contracts and config validation

- **Decision:** Shared data contracts (manifest row, Detection, TextResult, LogoResult, FusedResult,
  GateDecision) will be pydantic models (Step 2).
- **Alternatives:** Python dataclasses; plain dicts.
- **Reason:** pydantic checks types and values when data is loaded, so a bad manifest row fails
  with a clear message pointing at the field. Dataclasses would need hand-written validation.
  FastAPI (Step 10) uses pydantic natively, so the same models serve the API.

## D004 · 2026-12-13 · Plain YAML with a small merge function, no Hydra

- **Decision:** `configs/base.yaml` plus one YAML per stage, merged in order, with `key.sub=value`
  command-line overrides (`src/plastisight/config.py`).
- **Alternatives:** Hydra / OmegaConf; argparse only.
- **Reason:** Our configs are small. About 60 lines of readable code do the job and are easy to
  explain; Hydra adds concepts (config groups, output directories, interpolation) we do not need.

## D005 · 2026-12-13 · Four partitions for field data: train / val / calib / test

- **Decision:** Field data is split by item into **train**, **val**, **calib** and **test**.
  Fusion is fitted on train, and fusion choices plus the B3 fixed weight and B4 threshold are
  chosen on val. The conformal threshold uses **calib only**. Test is used only for final reporting.
- **Alternatives:** Three partitions (train / calibration / test) as in the original brief.
- **Reason:** The data rules say fusion fitting and conformal calibration must not overlap, and
  baselines B3/B4 also need tuning data. A separate val partition keeps every tuning decision off
  both calib and test. The cost is fewer images per partition; partition sizes will be set in
  Step 3 once the dataset size is known.

## D006 · 2026-12-13 · Anchor-free YOLO; k-means anchors no longer apply

- **Decision:** Use a current Ultralytics YOLO model (nano or small), which is anchor-free.
- **Alternatives:** Older anchor-based YOLO (v3/v5) with k-means anchor estimation, as in the proposal.
- **Reason:** Anchor-free heads predict box size directly from each location, so there are no
  anchor boxes to tune. The proposal's k-means anchor step should be replaced in the write-up by a
  sentence explaining this.

## D007 · 2026-12-13 · faiss-cpu instead of faiss-gpu

- **Decision:** Use the CPU build of FAISS for the logo gallery index.
- **Alternatives:** faiss-gpu.
- **Reason:** The reference gallery is small (hundreds to a few thousand logos), so CPU search is
  fast enough. faiss-cpu installs from pip on Linux, macOS and Windows; the GPU build does not.

## D008 · 2026-12-13 · Server-rendered dashboard (Jinja2 + plain CSS/JS)

- **Decision:** The dashboard frontend will be FastAPI-rendered Jinja2 templates with plain CSS and
  a little vanilla JavaScript.
- **Alternatives:** React/Vue single-page app.
- **Reason:** No build tools or second language ecosystem, fewer moving parts, easy to explain in the
  viva, and enough for upload, result, review queue and export pages.

## D009 · 2026-12-13 · Light core install, heavy libraries as optional extras

- **Decision:** `pip install -e .` installs only numpy, pyyaml and pydantic. Training, OCR and web
  libraries are optional extras (`ml`, `ocr-easy`, `ocr-paddle`, `app`, `dev`).
- **Alternatives:** One big requirements file.
- **Reason:** Contracts, configs, splits and most tests run on any laptop in seconds. Each machine
  installs only what it needs. Exact installed versions are recorded in every experiment log entry.

## D010 · 2026-12-13 · Note on the Ultralytics licence

- **Decision:** Use Ultralytics for the detector and mention its licence in the report.
- **Alternatives:** torchvision detection models (Apache/BSD licences).
- **Reason:** Ultralytics is AGPL-3.0. That is fine for an academic project; if the dashboard were
  ever offered as a public service, its source would need to be shared under the same terms.

## D011 · 2026-12-13 · Native Windows 10 on the training PC instead of WSL2 (updates D001)

- **Decision:** The RTX 2060 PC runs the project directly on Windows 10 (PowerShell, Python 3.11
  from python.org, PyTorch CUDA wheels for Windows). WSL2 is no longer part of the plan, but stays
  a documented fallback. The rest of D001 is unchanged: the PC is the main training machine, Colab
  is the backup and the Mac is for development.
- **Alternatives:** WSL2 with Ubuntu (D001); dual-booting Linux.
- **Reason:** One operating system with no virtual layer is simpler to set up, explain and maintain,
  and PyTorch, Ultralytics, EasyOCR and faiss-cpu all ship Windows wheels. Costs we accept:
  (1) PaddleOCR is fussier to install on Windows, especially with GPU, which may favour EasyOCR in
  Step 5; (2) Windows starts data-loading worker processes more slowly, so `num_workers` defaults
  to 2 and every script has an `if __name__ == "__main__":` guard (checked by a test);
  (3) activation and path commands differ from Mac/Colab, which `docs/setup.md` covers.
  `.gitattributes` keeps LF line endings so files look the same on every machine.

## D012 · 2026-12-13 · Manifest as a CSV file

- **Decision:** Datasets are described by a CSV manifest, one row per photo, with the columns of
  `ManifestRow`. Validation is in `src/plastisight/data/manifest.py`.
- **Alternatives:** JSON Lines; a SQLite table; folder names as labels.
- **Reason:** A CSV can be opened and edited in Excel or Google Sheets during field annotation,
  diffs cleanly in git and needs no tools. Folder-name labels cannot hold damage level, location or
  split. The validator reads Excel's UTF-8 BOM, so files saved on Windows work.

## D013 · 2026-12-13 · Damage level as an ordinal 0-3 scale (provisional, open decision)

- **Decision:** `damage_level` is an integer 0-3 (intact, light, moderate, severe) and is
  required for `field` images. It is optional for public datasets, which have no such label.
- **Alternatives:** Text labels only; a 0-1 continuous score; several separate damage attributes
  (torn, faded, dirty, crushed).
- **Reason:** An ordinal scale can be sorted and plotted ("accuracy falls as damage rises"), is
  quick to annotate consistently, and maps directly to the per-damage breakdown in evaluation.
  Names are kept alongside the numbers so reports stay readable. **Open:** the student will confirm
  the scale and its descriptions before field annotation starts.

## D014 · 2026-12-13 · Coordinates rounded to 3 decimals when loaded

- **Decision:** `lat` and `lon` are rounded to 3 decimal places (about 110 m) as soon as a manifest
  row is created, and must be given together or not at all.
- **Alternatives:** Keep full GPS precision and round only on display; 2 decimals (about 1.1 km).
- **Reason:** Privacy by default. Exact locations never enter the pipeline or the database. 3
  decimals is still precise enough to map litter hotspots at site level.

## D015 · 2026-12-13 · Validated, ranked brand-score lists in stream outputs

- **Decision:** `TextResult` and `LogoResult` store brand scores as a list sorted best-first, with
  one entry per brand. The model checks the order, the value range and (for logos) that the
  stored margin equals top-1 minus top-2. `GateDecision` checks that the decision matches the set
  size.
- **Alternatives:** Unsorted dicts; leave consistency to each module.
- **Reason:** Fusion, the gate and the dashboard all need the top candidates and the margin.
  Enforcing these rules in the contract means a bug in one stage is caught where it happens, and
  makes it impossible to record an `accept` with an ambiguous prediction set.

## D016 · 2026-12-13 · TACO converted to one class with EXIF-checked images

- **Decision:** All TACO categories become one class, `item`. Each image is saved upright (EXIF
  rotation applied, EXIF removed) after checking its size against the annotation. Images over
  2,048 px are downscaled. The train/val split is a seeded 85/15 split by image.
- **Alternatives:** Keep the 60 TACO classes; let the training library handle EXIF at load time;
  keep the original image sizes.
- **Reason:** The detector only has to find "a waste item"; the brand is decided later, and one
  class has more examples per class. TACO's own loader rotates images by EXIF before using the
  boxes, so applying the rotation once and checking the size makes the alignment explicit and
  testable, instead of relying on each library's EXIF behaviour. Downscaling saves disk space and
  loading time without losing detail at the ≤1,024 px training size. TACO images are different
  scenes, so an image-level split is fine for the detector. Brand evaluation never uses TACO.

## D017 · 2026-12-13 · Item-level stratified splits with provisional fractions 40/15/20/25

- **Decision:** `make_splits.py` assigns whole items to train/val/calib/test (40/15/20/25),
  stratified by brand and damage level. Groups that are too small fall back to brand only, then to a
  shared "rare" pool. Rounding is balanced across groups so the totals match the fractions. A
  manifest that already has splits is not re-split without `--resplit`.
- **Alternatives:** Split by photo; scikit-learn `StratifiedGroupKFold`; no stratification; 60/10/10/20.
- **Reason:** Splitting by item stops near-identical photos of one item from appearing in
  both fitting and testing. Stratifying keeps the per-brand and per-damage results comparable across
  partitions. A small custom function is easier to explain and test than chaining scikit-learn
  splitters for four partitions. The calibration share is relatively large because conformal
  thresholds become more stable with more calibration items. **Open:** final fractions depend on
  how many field items are collected.

## D018 · 2026-12-13 · LogoDet-3K brand-level split with a validation-brand set and reserved brands

- **Decision:** LogoDet-3K brands are split into train (≈80%), val (≈10%) and test (≈10%),
  stratified by category. Brands named in `brands.yaml` (`logodet_names`) are always test.
- **Alternatives:** Two groups only (train/held-out, as in the brief); a random image-level split.
- **Reason:** An image-level split would put the same brands in training and testing, so it could
  not measure retrieval of unseen brands. The extra val brands let us choose the best epoch without
  touching the held-out brands, which would otherwise leak into model selection. Reserving the
  `brands.yaml` brands copies the real situation: the Sri Lankan brands will not be in LogoDet-3K
  training either.

## D019 · 2026-12-13 · Purpose-based data access and automated leakage checks

- **Decision:** Pipeline code selects labelled rows only through `rows_for(rows, purpose)`, where
  the purposes are fit→train, tune→val, calibrate→calib and evaluate→test. `check_leakage`
  flags any item, image ID, image path or byte-identical image file found in more than one
  partition. pytest also checks every local split manifest.
- **Alternatives:** Rely on care and code review; check only item IDs.
- **Reason:** Making the allowed use part of the code means the test partition cannot be used for
  fitting, tuning or calibration by accident, and fusion data can never overlap calibration data.
  Checking file contents catches the same photo copied under two names, which an ID check misses.
  Perceptual near-duplicate detection could be added later if needed.

## D020 · 2026-12-13 · Temporary dev set from LogoDet-3K with separate gallery and query images

- **Decision:** For each `brands.yaml` brand, 5 LogoDet-3K images supply reference logos for the
  gallery and 12 other images become dev queries. 24 images of other brands are labelled `unknown`.
  Every image is its own item, with `source = dev`.
- **Alternatives:** BrandWaste images; synthetic composites of logos on waste photos.
- **Reason:** LogoDet-3K is already needed for Step 6, so this adds no new download. Using
  different images for the gallery and the queries avoids a trivially perfect match. The `unknown`
  images exercise the "no known brand" and defer paths. BrandWaste can be added later through
  a manifest with no code change.

## D021 · 2026-12-13 · Defaults kept for two open questions

- **Decision:** (1) The damage scale stays 0-3 (D013) until the student confirms it before field
  annotation. (2) A conformal prediction set containing only `unknown` will be **accepted** as
  "no known brand" (to be implemented in Step 9).
- **Alternatives:** (2) Always defer `unknown` to a reviewer.
- **Reason:** No preference was given, so the proposed defaults stand. A set with only `unknown`
  is still a confident answer at the chosen α. This will be revisited in Step 9 if reviewers should
  see such items.

## D022 · 2026-12-24 · YOLO11s (COCO-pretrained) as the default detector; YOLO26s as an option

- **Decision:** Fine-tune `yolo11s.pt` with Ultralytics 8.4. `yolo26s.pt` (Ultralytics' newest
  family, also anchor-free and NMS-free) can be selected with `detector.train.model=yolo26s.pt`.
- **Alternatives:** YOLO11n (smaller), YOLO11m (larger), YOLO26s, RT-DETR, Faster R-CNN.
- **Reason:** "Small" is the largest size that trains comfortably at a high resolution on a 6 GB
  GPU. The nano model is faster but less accurate on small or crumpled items, and the medium model
  would force a much smaller image size. YOLO11 has been out longer, has more published
  comparisons to cite, and its Ultralytics API is stable. YOLO26 is newer, with less independent
  evaluation so far. Both run through the same code, so they can be compared later if time allows.
  Transformer detectors and two-stage detectors are slower and need more memory.

## D023 · 2026-12-24 · Train at 1024 px with AutoBatch and mixed precision

- **Decision:** `imgsz: 1024` for training and inference, `batch: -1` (AutoBatch, about 60% of GPU
  memory), `amp: true`, up to 100 epochs, early stopping after 20 epochs without improvement,
  cosine learning rate.
- **Alternatives:** 640 px (Ultralytics default); a fixed batch size.
- **Reason:** The brief asks for the highest image size the hardware allows. Litter in TACO is often
  small in large phone photos, so a higher resolution keeps detail. 1024 is a multiple of the
  model stride (32). AutoBatch picks the largest batch that fits instead of guessing, and the
  chosen batch is logged. Mixed precision roughly halves memory on the RTX 2060 (Turing has
  FP16 tensor cores). If memory still runs out, `docs/detector.md` lists the fallbacks.

## D024 · 2026-12-24 · Degradation augmentation split between Ultralytics and albumentations

- **Decision:** Ultralytics' own `degrees/perspective/shear` handle the geometric changes.
  albumentations handles brightness/contrast, motion and defocus blur, noise, JPEG artefacts,
  partial occlusion and a custom `GlareHighlight`. These are passed through Ultralytics'
  `augmentations=` argument, so they apply to training only. albumentations is pinned to 2.0.x.
- **Alternatives:** Do everything in albumentations; write a custom Ultralytics dataset class;
  `A.RandomSunFlare` for glare.
- **Reason:** Ultralytics already moves the boxes correctly with its geometric transforms, so
  doing them twice would distort images more than intended. The `augmentations=` argument is the
  library's supported hook, which avoids subclassing internal classes that change between
  versions. Sun flare imitates lens flare. The custom glare imitates the soft white reflections on
  shiny plastic, is about 40 lines and has its own test. 2.0.x is the last MIT-licensed
  albumentations release line.

## D025 · 2026-12-24 · Detector output rules and the whole-image ablation backend

- **Status:** the 1% minimum box area was lowered to 0.2% by D029.

- **Decision:** `detect()` returns detections sorted by confidence. Boxes under 1% of the image are
  dropped, at most 5 are kept, and crops are padded by 5%. If no box is left, the whole image is
  returned with `confidence=0, is_fallback=True`. A `whole_image` backend (no localization) is
  available behind the same interface.
- **Alternatives:** Return an empty list (each later stage would then have to handle it); keep
  only the top box.
- **Reason:** The later stages always get at least one crop, which keeps the pipeline simple. The
  0 confidence tells fusion that localization failed. Padding keeps logo and text edges that a
  tight box would cut off. The `whole_image` backend makes "is localization worth it?" a one-line
  config change.

## D026 · 2026-12-24 · Detector mAP is measured on TACO val, which also drives early stopping

- **Decision:** Report mAP@0.5 and mAP@0.5:0.95 on the TACO val split (as in the brief). The same
  split chooses the best epoch.
- **Alternatives:** A three-way TACO split (train/val/test) so the reported number is on images not
  used for model selection.
- **Reason:** The detector is a supporting stage, not the main contribution, and TACO has only 1,500
  images. Note in the report that the val mAP may be slightly optimistic because it also picked the
  epoch. **Open:** switch to a 70/15/15 TACO split if an unbiased detector number is wanted.

## D027 · 2026-12-24 · Check that brands.yaml brands are found in LogoDet-3K

- **Decision:** `prepare_logodet.py` now lists, for every `brands.yaml` brand, the LogoDet-3K
  folders that match its `logodet_names`. For brands with no match, it suggests similar folder
  names (by substring and close spelling).
- **Alternatives:** Match brand names fuzzily and reserve them automatically.
- **Reason:** A brand that exists under a different folder name would silently stay in the logo
  training split, and later the "unseen brand" test would not really be unseen. Automatic fuzzy
  reserving could wrongly hold out an unrelated brand (for example, "Pepsodent" for "pepsi"), so a
  person confirms the names in `brands.yaml`.

## D028 · 2026-12-24 · Guard against a silent CPU-only PyTorch on the GPU machine

- **Decision:** Setup installs `torch==2.5.1` and `torchvision==0.20.1` together from the PyTorch
  CUDA 12.1 index before the project extras. `check_env.py` warns, and `train_detector.py`
  refuses to start (unless `--allow-cpu`), when `nvidia-smi` sees a GPU but PyTorch cannot use it.
  Tests that run scripts decode their output as UTF-8.
- **Alternatives:** Pin torch in `pyproject.toml`; trust the setup steps.
- **Reason:** Installing Ultralytics without torchvision made pip replace the CUDA build with a
  CPU-only build, with no error. Training would then run on the CPU and still log a "valid" run,
  with CPU hardware and hours of wasted time. torch is not pinned in `pyproject.toml` because the
  right build differs between the Windows PC (CUDA 12.1), the Mac (MPS) and Colab (preinstalled).

## D029 · 2026-12-25 · Minimum box area lowered from 1% to 0.2% of the photo; confidence stays 0.25

- **Decision:** `detector.min_box_fraction: 0.002` (was 0.01). `detector.conf` stays 0.25.
- **Evidence:** logged run `f673aa0781ba` (`scripts/diagnose_detector.py`, all 225 TACO val images,
  detector run `52fcc6c9f801`). At the old setting, 32% of photos fell back to the whole image:
  11% because no box reached 0.25 confidence, and 21% because every confident box was under 1% of
  the photo. In TACO val, 65% of annotated items and the largest item in 36% of photos are under 1%.

  | conf | min area | fallback | top box hits an item | top box hits the largest item | top box wrong |
  |---|---|---|---|---|---|
  | 0.25 | 1% (old) | 0.32 | 0.53 | 0.44 | 0.15 |
  | 0.25 | 0.2% (new) | 0.16 | 0.71 | 0.56 | 0.13 |
  | 0.15 | 0.2% | 0.10 | 0.73 | 0.58 | 0.17 |
  | 0.25 | 0% | 0.11 | 0.77 | 0.59 | 0.12 |

  "Top box wrong" = 1 − fallback − hit: a crop that misses every real item (IoU < 0.5).
- **Alternatives:** Lower conf to 0.15; remove the area filter (0%).
- **Reason:** The size filter caused two thirds of the fallbacks. 0.2% halves the fallback rate,
  raises the hit rate by 18 points and slightly lowers the wrong-crop rate. Lowering conf gains
  only 2 more points of hit rate but raises the wrong-crop rate to 17%. A wrong crop is worse than a
  fallback, because the whole photo still contains the item. 0% scores a little higher on TACO, but
  0.2% is kept as a floor: on a typical 12 MP phone photo it is still a ~150 px square, which is
  about the smallest region in which OCR and logo matching can work. Very small specks would only
  give the streams noise. These settings were chosen on TACO val (the same split that picked the
  best epoch), never on field data. Field photos show one item close up, so the fallback rate there
  should be lower and needs to be measured again on the field data.

## D030 · 2026-12-25 · Pretrained OCR behind one interface; EasyOCR and PaddleOCR compared before choosing

- **Decision:** The text stream uses a pretrained OCR engine with no fine-tuning, behind
  `OcrEngine.read(image) -> list[OcrToken]`. Two adapters exist: EasyOCR 1.7.2 (PyTorch) and
  PaddleOCR 3.8 (PaddlePaddle 3.3, CPU build). The engine is chosen from a logged run of
  `scripts/compare_ocr.py`, not decided in advance. `configs/text.yaml` defaults to `easyocr`
  until that run exists. PaddleOCR lives in a separate virtual environment, `.venv-paddle`.
- **Alternatives:** Fine-tune a recognizer on packaging text; Tesseract; one shared environment
  for both engines.
- **Reason:** There is no labelled packaging-text data for fine-tuning, and the brief says
  pretrained OCR. Tesseract is weak on curved, photographed scene text. PaddleOCR 3.8 installs
  `opencv-contrib-python` and its own CUDA libraries. Next to Ultralytics' OpenCV and the CUDA 12.1
  PyTorch, that risks the kind of silent replacement seen in D028. A separate environment costs
  one extra setup step and removes that risk.

## D031 · 2026-12-25 · Lexicon matching rules; min_score 0.80 is provisional

- **Decision:** OCR text is normalized with the same `normalize_text` as `brands.yaml`. Candidates
  are single tokens and runs of up to 3 neighbouring tokens, each also with look-alike digits read
  as letters (`0`→o, `1`→l or i, …). Similarity is the rapidfuzz Indel ratio, with and without
  spaces. An alias found inside a longer word scores the partial ratio × 0.95. Aliases shorter than
  5 letters must match exactly. A brand counts if its score is ≥ `min_score` = 0.80. Each brand
  keeps its best match.
- **Alternatives:** Plain Levenshtein distance with a fixed number of edits; `token_set_ratio`;
  matching per token only.
- **Reason:** These rules cover the failure cases in the brief (`C0ca-Cola`, `NESTLF`, partial
  words) and the ones seen on packaging (split and run-together words), which are all tested. The
  short-alias rule exists because one edit on a 4-letter word already gives 0.80 (`always` vs
  `lays`). 0.80 is a hand-picked starting value. It will be tuned on the val partition only (never
  calib or test) once field data exists, and the result will be recorded here.

## D032 · 2026-12-25 · A pip constraints file protects the CUDA PyTorch build

- **Decision:** `constraints/torch-cu121.txt` pins `torch==2.5.1` and `torchvision==0.20.1`. Every
  pip install on the Windows PC adds `-c constraints\torch-cu121.txt`.
- **Alternatives:** Pin torch in `pyproject.toml`; install EasyOCR with `--no-deps`.
- **Reason:** EasyOCR depends on torch and torchvision, as Ultralytics does. A constraint does not
  install anything. It only forbids other versions, and the installed `+cu121` builds satisfy
  `==2.5.1`, so pip keeps them. If a package ever needed another torch, pip stops with an error
  instead of replacing the CUDA build. A pin in `pyproject.toml` would break the Mac and Colab
  (D028). `--no-deps` would skip EasyOCR's other dependencies.

## D033 · 2026-12-25 · OCR preprocessing: upscale small crops; glare reduction off by default

- **Decision:** Crops are resized so the shorter side is at least 320 px and the longer side at
  most 1600 px. Token boxes are mapped back to crop coordinates. Glare reduction (inpaint very
  bright, colourless pixels, then CLAHE) is available behind `text.preprocess.glare_reduction`
  and is **off** by default.
- **Alternatives:** No resizing; glare reduction always on.
- **Reason:** About two thirds of TACO items are under 1% of the photo (D029), so many crops are
  small, and OCR models read text much better when letters are a few dozen pixels tall. Glare
  reduction can recover text under a highlight but can also smear thin letters. It is measured both
  ways (`compare_ocr.py` with the flag on and off; ablation in Step 7) before it is ever turned on.

## D034 · 2026-12-25 · Text brand score = text similarity; OCR confidence kept separate

- **Decision:** `BrandScore.score` from the text stream is the fuzzy similarity only. The OCR
  engine's confidence travels separately: a new field `LexiconMatch.ocr_confidence` (lowest
  confidence of the tokens that formed the match) and `TextReliability.mean_ocr_confidence`.
- **Alternatives:** Multiply similarity by OCR confidence here.
- **Reason:** Fusion (Step 8) fits per-instance weights from reliability signals on train/val
  data. Mixing the two with a hand-picked formula here would hide one signal from it and add an
  untuned parameter. The contract change was additive. Only one test constructed `LexiconMatch`
  and it was updated.

## D035 · 2026-12-25 · Glare mask keeps only thick blobs, so white lettering is never inpainted

- **Decision:** A pixel counts as glare only if it is very bright, nearly colourless **and** part
  of a blob that survives a morphological opening with a disc 8% of the crop's shorter side wide
  (`text.preprocess.glare.min_blob_fraction: 0.08`). Glare reduction stays off by default.
- **Evidence:** In the student's dev-set runs, glare reduction dropped "right brand" from 0.50
  (run `e3003967022a`) to 0.06 (run `cbc0d8eaf1ee`), and "no text" rose from 0.03 to 0.48. This
  was a flaw in the method, not a real effect of reducing glare. White print on a red Coca-Cola
  label is exactly as bright and colourless as a highlight, so the first version inpainted the
  letters away. Rendered white "Coca-Cola" on red: EasyOCR read it with glare reduction off and
  found nothing with the old mask. With the new mask nothing is inpainted on lettering at three
  font sizes, while a solid highlight blob is still found (unit test).
- **Alternatives:** Only CLAHE, with no inpainting; a learned highlight-removal model.
- **Reason:** Shape is the simplest cue that separates the two. Letter strokes are thin and
  highlights are solid. The cost: highlights narrower than 8% of the crop are left alone, and a very
  tight crop of huge bold letters could still be masked. The flag stays off until a new comparison
  run shows it helps.

## D036 · 2026-12-25 · PaddleOCR runs with oneDNN off on the CPU

- **Decision:** `PaddleOCR(..., enable_mkldnn=False)` (`text.paddleocr.enable_mkldnn: false`).
  PaddlePaddle stays at 3.3.x.
- **Evidence:** On the student's PC, PaddleOCR 3.8.0 with PaddlePaddle 3.3.1 (CPU) loaded its
  models and then crashed on the first image with `NotImplementedError: ConvertPirAttribute2
  RuntimeAttribute not support [pir::ArrayAttribute<pir::DoubleAttribute>]` in
  `onednn_instruction.cc`. This is a known PaddlePaddle 3.3.0/3.3.1 bug in oneDNN CPU inference
  ([Paddle issue 77340](https://github.com/PaddlePaddle/Paddle/issues/77340),
  [PaddleOCR issue 17539](https://github.com/PaddlePaddle/PaddleOCR/issues/17539)). The fix is
  merged upstream but was not in a PyPI release when checked.
- **Alternatives:** Downgrade to `paddlepaddle==3.2.2`, which users report works. Setting the
  `FLAGS_use_mkldnn=0` environment variable is reported not to help.
- **Reason:** Turning oneDNN off needs no reinstall and keeps the newest models. Users report it is
  3-6× slower on the CPU, so PaddleOCR's speed in the comparison understates what it can do. If
  PaddleOCR wins on accuracy, 3.2.2 with oneDNN on (or the GPU build) is the next thing to try.

## D037 · 2026-12-25 · PP-OCR chosen; run through RapidOCR (ONNX Runtime) in the main environment

- **Decision:** The text stream uses the PP-OCR models (PP-OCRv6), as chosen by the student after
  the comparison. In the pipeline they run through RapidOCR 3.10 on ONNX Runtime (CPU)
  (`text.engine: rapidocr`), inside the main `.venv`. PaddleOCR in `.venv-paddle` stays as the
  reference implementation. This choice holds only if a logged RapidOCR run on the same dev set
  matches PaddleOCR's accuracy. If it does not, the fallback is an OCR worker process running in
  `.venv-paddle`, called from the main pipeline.
- **Evidence:** Dev-set comparison (engineering use only, not results): "right brand" was 0.94 for
  PaddleOCR (run `34f3b256cf28`), 0.50 for EasyOCR (run `e3003967022a`) and 0.56 for EasyOCR with
  the fixed glare reduction (run `80e9fbc59d04`). PaddleOCR named no wrong brand. It took 5247 ms per
  image on the CPU with oneDNN off (D036). EasyOCR took 87 ms on the GPU.
- **Alternatives:** (a) Keep PaddleOCR and run it as a worker process from `.venv-paddle`.
  (b) Install PaddlePaddle in the main environment. (c) PaddlePaddle 3.2.2 with oneDNN on.
- **Reason:** The detector and logo stream need PyTorch and the final pipeline must run all
  stages together. RapidOCR runs the same PP-OCR weights converted to ONNX and needs neither
  PaddlePaddle nor PyTorch. Its dependencies (onnxruntime, opencv-python-headless, shapely,
  pyclipper, omegaconf) do not touch torch, and the torch constraints file guards the install
  anyway. ONNX Runtime has no oneDNN crash and is expected to be much faster on the CPU, but that is
  measured, not assumed. Option (b) risks the OpenCV and CUDA clashes that D030 avoided. Option (a)
  works but adds a second process to start and keep in sync. Option (c) may not support PP-OCRv6
  models, and it does not fix the split environments.

## D038 · 2026-12-25 · How RapidOCR speed is tuned (settings decided by a logged grid run)

- **Decision:** `scripts/ocr_speed_grid.py` runs a fixed set of RapidOCR settings on the same
  dev-set images, logging each one: model size (tiny, small, medium, or a small detector with a
  medium recognizer), a cap on the detector input (`det_limit_type: max`, 960 or 736 px) instead of
  the default that only enlarges, and the text-orientation step on or off. With `--dml` it also
  runs on the RTX 2060 through ONNX Runtime DirectML (`onnxruntime-directml`, extra
  `ocr-rapid-dml`). The default in `configs/text.yaml` becomes the fastest setting that keeps
  PaddleOCR's dev-set accuracy (no wrong brands, "right brand" within one image of 0.94). If none
  gets near one second per image, the `small` model is used (0.86 right, 0 wrong, 839 ms in
  run `14b087e41574`) so Step 5 does not stall.
- **Evidence so far:** RapidOCR medium matched PaddleOCR's accuracy (0.94, run `9df306529861`) but
  took 12.9 s per image. The default `det_limit_type: min, 736` never shrinks large photos, so the
  detector may run on images up to 1600 px. Per-stage times (detection, orientation, recognition)
  are now logged, so the grid run shows where the time goes.
- **Alternatives:** onnxruntime-gpu (CUDA). Its current release needs CUDA 13, and older releases
  would have to share CUDA/cuDNN libraries with the PyTorch cu121 build.
- **Reason:** DirectML needs no CUDA libraries at all, so it cannot disturb the PyTorch build
  (D028, D032). Choosing settings on the dev set is an engineering choice, not tuning on test data.
  These numbers are never reported as results.

## D039 · 2026-12-25 · Default OCR: RapidOCR PP-OCRv6 small, detector input capped at 960 px, orientation step on

- **Decision:** `text.engine: rapidocr`, `model_type: small`, `det_limit_type: max`,
  `det_limit_side_len: 960`, `use_cls: true`. A rotation retry (if no brand is found, also try
  the crop at 90°, 180° and 270°) exists behind `text.rotation_retry` and is **off**.
- **Evidence** (dev set, 36 branded + 24 unknown images; engineering use only, never results),
  from the student's speed-grid run:

  | setting | run | right brand | wrong brand | median ms | det / orient / rec ms |
  |---|---|---|---|---|---|
  | PaddleOCR (reference) | `34f3b256cf28` | 0.94 | 0.00 | – (mean 5247) | – |
  | medium, max 960 | `6d526d58735d` | 0.94 | 0.00 | 4807 | 2267 / 5 / 2507 |
  | small, max 960 | `7182d3e0fc26` | 0.94 | 0.00 | 313 | 220 / 5 / 84 |
  | small, max 960, no orientation | `8b203fa1e361` | 1.00 | 0.00 | 298 | 221 / – / 80 |
  | small det + medium rec, max 960 | `395152fa845b` | 1.00 | 0.00 | 2838 | 217 / 5 / 2616 |

  Capping the detector input cut the small model from 839 ms (run `14b087e41574`) to 313 ms and
  raised its right-brand rate from 0.86 to 0.94. No setting named a wrong brand or a brand on an
  unknown image.
- **Alternatives:** The fastest setting, with the orientation step off (1.00, 298 ms); medium
  models; the rotation retry on.
- **Reason:** Small at 960 px matches PaddleOCR's accuracy at about 1/15 of the time. The 1.00
  results are the best of several settings tried on the same 36 images, so they are optimistic.
  The gap between 1.00 and 0.94 is 2 images, which is within noise. The orientation step costs
  about 5 ms. It is the only thing that turns upside-down text lines, and litter in field photos
  lies at any angle while these dev images are nearly all upright. So it stays on, even though
  this set cannot show its value. The rotation retry covers sideways items. It roughly quadruples
  OCR time on photos where no brand is found, and it gives the matcher three more chances to make
  a false match. It stays off until it is measured on rotated field photos. **Open item:** run
  `compare_ocr.py` with `text.rotation_retry=true` and with `text.rapidocr.use_cls=false` on the
  field val partition, and revisit this decision.

## D040 · 2026-12-25 · Logo embedding: ConvNeXt-Tiny + ArcFace, selected on val brands

- **Decision:** `convnext_tiny.fb_in22k` (timm, ImageNet-22k pretrained) plus a linear projection
  to 256-d, L2-normalized. Inputs are letterboxed to 224 px. It is fine-tuned with ArcFace
  (margin 28.6°, scale 64) on LogoDet-3K train brands: batches of 8 brands × 4 crops, 60,000 crops
  per epoch, AdamW (backbone 1e-4, head and loss 1e-3), 1 warm-up epoch, cosine decay, AMP, at
  most 30 epochs, and early stopping after 6 epochs without improvement. The best epoch is the one
  with the highest val-brand recall@1. Training crops get waste-like degradations.
- **Alternatives:** ResNet-50 (a common logo-retrieval baseline, weaker transfer); a ViT or DINOv3
  backbone (strong features, but the licence and memory are less convenient); ProxyAnchor or
  Multi-Similarity loss (available through `logo.train.loss`).
- **Reason:** ConvNeXt-Tiny is a modern CNN that fits the RTX 2060 (6 GB) for training at 224 px
  with AMP. It runs fast at inference, which matters because every crop gives up to 25 windows.
  ArcFace learns from class labels alone, and 2,400 train brands give it plenty of classes. Choosing
  the epoch on brands that were never trained on measures what the pipeline needs: matching brands
  the model has not seen (our brands are reserved to test). The pretrained backbone without
  fine-tuning (`logo.model.weights=null`) is kept as the baseline.

## D041 · 2026-12-25 · Sliding windows to find the logo inside the item crop (student's choice)

- **Decision:** Each item crop is embedded whole and through square windows at 0.75 and 0.5 of its
  shorter side, with 50% overlap, capped at 24 windows. Each brand's score is its best cosine
  similarity over all windows and reference logos. `logo.proposals.mode: whole` is the ablation.
- **Alternatives:** Train a class-agnostic logo detector on the LogoDet-3K boxes and embed only the
  detected logos (usually more accurate, but several more hours of GPU training); embed the
  whole crop only.
- **Reason:** The student chose windows first. The gallery holds tight logo crops while the
  detector gives whole items, and windows bridge that gap with no extra training. The dev-set
  comparison of windows with whole crops (`eval_logo.py`) shows whether a logo detector is worth
  adding later.

## D042 · 2026-12-25 · Reserved brands are matched by LogoDet-3K folder name; training refuses an unsafe split

- **Decision:** `prepare_logodet.py` decides which brands are reserved by comparing each crop's
  original folder name with the brands.yaml `logodet_names`, not its brand ID. `train_logo.py` (and
  `check_logo_split.py`) refuse to run unless every reserved folder is in test only, every crop has
  a split and no brand sits in two splits. Only `train` and `val` crops can be selected for
  training code (`crops_of` raises on `test`).
- **Reason:** A bug was found while building this step, before any logo training. When two
  categories share a folder name, the brand IDs get a category prefix (`food__nestle`). The old code
  compared IDs with names, so such a folder would have stayed in train and leaked a target brand into
  logo training. A test with a duplicated "Nestle" folder covers it. The check runs before every
  training run, so a stale `crops.csv` cannot slip through.

## D043 · 2026-12-25 · Local FAISS gallery tied to the model that built it

- **Decision:** Reference logos from `data/gallery/<brand>/` are embedded into an exact
  inner-product FAISS index (`models/logo/gallery.faiss` + `gallery.json`). The metadata records the
  model fingerprint (backbone, size and a hash of the weights file). The stream refuses a gallery
  built with a different model.
- **Reason:** The gallery has a few hundred logos, so exact search is instant and approximate
  indexes add nothing. After retraining, an old gallery would give silently wrong similarities. The
  fingerprint turns that into a clear error. Gallery and weights stay local (rule 8).

## D044 · 2026-12-25 · Logo scores stay raw cosine similarities; evaluate separability, not a threshold

- **Decision:** `LogoResult.brand_scores` hold the raw best cosine per brand. No "unknown"
  threshold is applied in the logo stream. The dev-set evaluation reports right brand, right brand
  in the top 3, the mean top similarity on known and unknown images, and the AUROC of the top
  similarity for known vs unknown.
- **Reason:** Thresholds and calibration belong to fusion, which is fitted on train/val, and the
  conformal gate, which uses calib. A threshold here would be a second, untuned decision rule. AUROC
  shows whether the signal can separate known from unknown at all, whatever threshold is later
  chosen.

## D045 · 2026-12-25 · Logo training: smoke test and resumable checkpoints

- **Decision:** `train_logo.py --smoke` trains 2 epochs on 40 train brands and 20 val brands
  (a few minutes) and logs the run as stage `logo_smoke`. Every epoch writes `last.pt` (model,
  loss, optimizer, scheduler, AMP scaler, early-stopping state, random states). `--resume`
  continues from the next epoch, and refuses if the settings or brands differ.
- **Reason:** The PC trains for hours from a slow drive. A failure in the data loader or out of
  GPU memory should show up in minutes, not after the first full epoch, and an interruption should
  cost at most one epoch.

## D046 · 2026-12-25 · The pretrained baseline uses the backbone features directly

- **Decision:** With `logo.model.weights: null`, the embedding is the backbone's pooled feature
  vector (768-d for ConvNeXt-Tiny), L2-normalized, with no projection layer. Model construction
  uses a fixed seed, so any freshly initialized layer is identical in every process.
- **Evidence:** The first baseline runs (`11ddbc8d0840` windows, `8ccbbd401d1a` whole crop) gave
  top similarities of about 0.1 and a known-vs-unknown AUROC of 0.51 and 0.42, which is chance
  level. The cause was a bug: the untrained 256-d projection was initialized at random, and
  differently in `build_gallery.py` and `eval_logo.py`. Gallery and queries were therefore
  embedded by two different networks. Those two runs are invalid as a baseline and must not be
  used. A regression test now checks that a gallery logo queried against the gallery finds itself
  with similarity above 0.99, across processes.
- **Reason:** A random projection carries no learned information and only adds noise. The
  fine-tuned model is unaffected, because its projection is trained and saved with the weights.

## D047 · 2026-12-25 · Fine-tuning must beat the pretrained backbone on the val brands

- **Decision:** Before the first epoch, `train_logo.py` measures val-brand recall@1 and @5 with the
  pretrained backbone's own features (no training). These are logged with the run as
  `baseline_val_recall_at_1/5`. The fine-tuned model is used only if it beats the baseline.
  Otherwise `logo.model.weights: null` stays the default.
- **Evidence:** On the dev set the pretrained backbone already reached 0.97 right brand with
  windows (run `2a7605aec274`) and with whole crops (run `9d2f36ebeff0`), with a known-vs-unknown
  AUROC of 0.87 and 0.85. But that set is only 3 brands (chance level 0.33) of clean product photos,
  so it cannot show whether fine-tuning helps. Retrieval among 299 unseen val brands can.
- **Reason:** It is the fair comparison for the report, on brands neither model was trained on, and
  it stops us shipping a fine-tuned model that is worse than doing nothing. The dev-set result also
  shows that windows gave no gain over whole crops on clean photos and cost about 13× the time
  (143 vs 11 ms). The choice between them waits for field photos, where the logo is a smaller part
  of the item.

## D048 · 2026-12-26 · Use the fine-tuned logo model

- **Decision:** `logo.model.weights: models/logo/best.pt`, the epoch-24 weights of training run
  `011799edd7dd`, is the default. Sliding windows stay the default until the fine-tuned model has
  been compared with whole crops on the dev set and, later, on field val photos.
- **Evidence:**
  - Val brands (299 brands never trained on, 2,901 queries; run `011799edd7dd`): recall@1 0.827
    fine-tuned against 0.420 for the pretrained backbone. Best epoch 24 of 30.
  - Dev set (engineering use only; run `082a8b0ebc12`, windows): right brand 1.00, against 0.97
    pretrained. Mean top similarity 0.654 on known-brand images and 0.218 on unknown ones, against
    0.712 and 0.463 pretrained. Known-vs-unknown AUROC 0.99, against 0.87 pretrained (run
    `2a7605aec274`).
- **Reason:** Fine-tuning roughly doubles open-set recall on unseen brands (D047's test). It also
  pushes unknown logos much further from every gallery brand, which is what fusion and the gate need.
- **Note:** The PC lost power after training had finished. `--resume` found all 30 epochs done
  and logged the result. If an earlier log entry for the same run exists, both describe the same
  training. The log is append-only, so neither is deleted. Resuming a finished run is now marked
  in the log (`epochs_this_session: 0`).

## D049 · 2026-12-26 · Keep sliding windows with the fine-tuned logo model

- **Decision:** `logo.proposals.mode: windows` stays the default.
- **Evidence (dev set, engineering use only, fine-tuned model):** right brand was 1.00 in both modes.
  Known-vs-unknown AUROC was 0.99 with windows and 0.85 with whole crops (`finetuned_whole`). Mean
  top similarity was 0.654 / 0.218 (known / unknown) with windows and 0.459 / 0.147 with whole crops.
  Median time was 154 ms with windows and 11 ms with whole crops.
- **Reason:** With the pretrained backbone, windows made no difference (D047). With the fine-tuned
  model they clearly separate known from unknown logos, which the gate depends on. The extra
  ~140 ms per item is affordable for an audit pipeline. This is checked again on field val photos.

## D050 · 2026-12-26 · Common score vector and fixed-weight fusion, built with the baselines

- **Decision:** `src/plastisight/fusion/scores.py` maps both streams onto one vector: the brands in
  brands.yaml plus `unknown`. A missing brand gets 0, and scores are clipped to [0, 1]. `unknown`
  gets a constant score chosen on val. Probabilities come from softmax(scores / T). B1, B2 and B3
  are the same fixed-weight fusion with w = 1, w = 0 and a w chosen on val.
- **Alternatives:** Separate ad-hoc rules per baseline, e.g. B1 = top text score with its own
  threshold. Or wait for Step 8 and build the baselines on the learned fusion.
- **Reason:** The baselines must be frozen before fusion (the brief). Sharing one score mapping
  means B1–B3 and the Step 8 model differ only in how w is chosen, which is the comparison
  ablation A3 makes. A constant unknown score is the simplest way to say "no brand is convincing".
  The logo stream always names a nearest brand, so without it an unknown item could never be
  predicted as unknown.

## D051 · 2026-12-26 · Metric definitions

- **Decision:**
  - Macro-F1 averages over the classes present in the true labels.
  - ECE uses 15 equal-width bins of the top probability.
  - Brier is the multi-class squared error, summed over classes and averaged over images.
  - AURC is the mean error over all coverage levels.
  - Settings are chosen by the lowest val NLL.
- **Alternatives:** Macro-F1 over every catalogue brand. Choosing settings by val accuracy.
- **Reason:** A brand with no images (e.g. sprite, which is in the OCR lexicon only) would otherwise
  count as an F1 of 0 and drag the average down for a reason unrelated to the model. Accuracy is
  flat over large ranges of the temperature and cannot choose it. NLL is a proper scoring rule, so
  it rewards both accuracy and calibration.

## D052 · 2026-12-26 · Cache stream outputs and use the top detection

- **Decision:** The detector, text and logo outputs per image are saved to
  `runs/eval_cache/streams_<hash>.jsonl`. The hash covers the manifest, all stage settings and the
  model fingerprints. Each photo uses the detector's most confident box, or the whole image when
  nothing is found.
- **Alternatives:** Re-run the streams for every baseline and seed. Use every detected box.
- **Reason:** The streams take most of the time and are deterministic. The baselines only combine
  their scores. A labelled photo shows one item, so the extra boxes have no label to compare with.

## D053 · 2026-12-26 · What the three seeds vary

- **Decision:** Each configuration is run with `eval.seeds: [0, 1, 2]`. The seed drives the
  bootstrap and any learned part (the Step 8 fusion model). The B1–B4 grid search is deterministic,
  so their numbers are the same for every seed, which is reported as `seed_sd = 0`.
- **Alternatives:** Retrain the detector and logo model with three seeds each.
- **Reason:** Retraining would take more than a day of GPU time on the RTX 2060 (the logo model
  alone took about 5 hours per run). This is an open decision for the student. Seed variance of the
  trained models can be added for the final runs if time allows.

## D054 · 2026-12-26 · B4 threshold and the partitions the harness may use

- **Decision:** B4 accepts an image when its top probability is ≥ t. t is the lowest threshold
  whose error rate among accepted val images is ≤ `eval.alpha` (0.05, the gate's α). Settings are
  chosen on val only. The measured partition is test, or val for development (labelled
  optimistic). calib and train are refused. The dev set is split with `make_splits.py` so the
  harness can run on it, for engineering checks only.
- **Alternatives:** Choose t for a fixed coverage. Choose t on calib.
- **Reason:** A target error rate is the same promise the conformal gate makes, so ablation A4 can
  compare the two like for like, at matched coverage. calib is reserved for the conformal threshold
  (data rule 5).

## D055 · 2026-12-26 · Optionally read the whole photo as well as the detector crop

- **Decision:** With `eval.also_whole_image: true`, each stream reads both the detector's top crop
  and the whole photo, and keeps each brand's higher score. It is off by default and will be
  decided on field val photos, with the same evaluation run three ways: crop only, whole photo only
  (`eval.use_detector=false`), and both.
- **Evidence (dev set, engineering use only):** Crop only (runs `3c69126d95f5` to `3bd3ae7aae60`):
  B1–B4 top-1 between 0.53 and 0.60 on 15 test images. Whole photo (runs `60ae0701a544` to
  `4517e2f8d8f8`): B1, B3 and B4 had 1.00 and B2 had 0.80. With the crop, all 7 B2 errors were known
  brands called unknown, and the logo or text score was much lower on the crop. The one brand image
  where the detector found nothing (whole photo used) was right. Crop and whole photo together
  (runs `347742880d22` to `d10287b152a4`) gave the same top-1 as the whole photo alone, at a median
  of about 680 ms per image against 420 ms.
- **Alternatives:**
  - Always crop.
  - Never crop.
  - Use the whole photo only when the crop gives no brand.
  - Use the whole photo only when the box confidence is low.
- **Reason:** The dev images are LogoDet product photos, not waste on the ground. The detector was
  trained on TACO litter scenes and boxes part of the product, often cutting off the logo. Field
  photos show one item held or placed by the user, which is closer to the dev images than to TACO.
  But clutter remains possible, and there the whole photo could pick up another item's brand.
  Taking the per-brand maximum loses nothing when the crop is good and recovers a bad crop. Its
  risks are about twice the stream time and that clutter case, which is what the field
  comparison has to measure.

## D056 · 2026-12-31 · A trial tool for the first field photos

- **Decision:** `scripts/trial_photos.py` takes a folder of new, unsplit photos and makes a
  manifest template for them. It then shows, per photo and per crop mode, each stream's top brand
  and score, plus plain counts. No settings are chosen and no metric is reported.
- **Alternatives:** Split the few photos and run `evaluate.py`. Wait until the full collection.
- **Reason:** With 16 photos, the val part would be about 2 images, so any tuned setting or score
  would be meaningless. But problems are cheapest to find now: labels, brand list, reference logos,
  the way the photos are taken, and crops. The photos keep no split, so they can join the full
  collection later and be split with it as usual.

## D057 · 2026-12-31 · Per-instance weight: a logistic model fitted by the fused likelihood

- **Decision:** w = sigmoid(theta · features + b) on seven standardized reliability signals (text
  match score, OCR confidence, text margin, log token count, logo top similarity, logo margin, and
  agreement between the streams). theta, b, the unknown score u and the temperature T are fitted
  together on train by minimizing the NLL of the fused softmax plus an L2 penalty on theta.
- **Alternatives:**
  - A tiny MLP instead of a logistic model.
  - A classifier trained to predict "which stream is right", used as w.
  - Stacking: logistic regression on both score vectors, with no explicit w.
- **Reason:**
  - The brief asks for a small model that predicts w, with fused = w·text + (1−w)·logo, so w stays
    visible and explainable on the dashboard.
  - Fitting w through the fused likelihood needs no invented "right weight" label. Such a label is
    undefined when both streams are right, both are wrong, or the item is unknown.
  - A logistic model has 8 weights, which suits small field datasets. An MLP would overfit them and
    its weights could not be read in the viva.
  - The L2 penalty (strength chosen on val) shrinks the model towards a fixed weight, i.e. B3, when
    the data cannot support more.

## D058 · 2026-12-31 · Temperature re-chosen on val, and the fixed-weight switch for A3

- **Decision:** After the fit on train, T is re-chosen on val (temperature scaling, 40 values from
  0.005 to 2). The L2 strength is the one with the lowest val NLL after that. `fusion.mode: fixed`
  replaces the learned weight with the B3 fixed weight, chosen on val. The evaluation harness runs
  the learned fusion as configuration `F`, so A3 is the comparison of F with B3.
- **Alternatives:** Keep the T fitted on train. Choose T on calib.
- **Reason:** A model's own training images look easier than new ones, so the T fitted on train is
  too small (over-confident), as the first dev-set runs showed (D054). D005 already reserves val
  for the fusion temperature, and calib belongs only to the conformal threshold.
