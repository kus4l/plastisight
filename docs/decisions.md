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
