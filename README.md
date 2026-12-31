# PlastiSight

An uncertainty-aware hybrid OCR and logo recognition pipeline for brand identification in plastic
waste images. BSc Computer Science final year project.

From one smartphone photo of a waste item, PlastiSight:

1. **Localizes** the item and crops it from the background (YOLO, single class `item`).
2. Runs two independent streams on the crop:
   - **Text stream:** scene-text OCR, then fuzzy matching against a brand lexicon.
   - **Logo stream:** a metric-learned logo embedding, then nearest-neighbour retrieval against a
     local reference logo gallery.
3. **Fuses** the streams with per-instance confidence weighting.
4. Applies a **split conformal prediction gate**: a single-brand prediction set is accepted; an
   empty or multi-brand set is deferred to a human reviewer.
5. Shows results in a **web audit dashboard** with an evidence trail and a review queue.

## Status

| Step | Content | Status |
|---|---|---|
| 1 | Repo skeleton, configs, seeding, experiment log, docs | done |
| 2 | Shared data contracts, manifest validator | done |
| 3 | Reference and pre-training data (TACO, LogoDet-3K, dev set, splits, leakage test) | done |
| 4 | Item detector | done (TACO training run logged) |
| 5 | Text stream (OCR) | done (PP-OCRv6 small via RapidOCR, D039) |
| 6 | Logo stream | done (fine-tuned ConvNeXt-Tiny, D048) |
| 7 | Baselines and evaluation harness | done (dev-set runs logged; crop mode decided on field val, D055) |
| 8 | Fusion module | built; not yet run on the dev set |
| 9 | Conformal uncertainty gate | not started |
| 10 | Audit dashboard | not started |

No results are reported yet. Every number that appears in this repository must come from a run
recorded in `runs/experiments.jsonl`.

## Quick start

See [docs/setup.md](docs/setup.md) for full setup on the Windows PC, the MacBook and Colab.

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
python scripts/check_env.py
```

macOS / Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
python scripts/check_env.py
```

## Repository layout

```
configs/            YAML settings (all run settings live here)
src/plastisight/    the package
  contracts.py      shared data objects (see docs/data_contracts.md)
  config.py         YAML loading, merging, overrides
  seeds.py          fixed random seeds
  device.py         picks cuda / mps / cpu
  runlog.py         append-only JSONL experiment log
  data/ detector/ text/ logo/ fusion/ gate/ eval/ app/   one folder per stage
scripts/            command-line entry points
tests/unit/ tests/integration/
notebooks/          demos of logged results
docs/               decisions.md, AI_USE_LOG.md, setup.md, data_card.md, data_contracts.md, detector.md, text.md, logo.md, evaluation.md, fusion.md
constraints/        pip constraints that keep the CUDA PyTorch build in place
data/ models/ runs/ local only, gitignored (except runs/experiments.jsonl)
```

## Data and trademarks

Datasets, model weights and logo images are never committed. The reference logo gallery stays on
the local machine. See `.gitignore` and `tests/unit/test_repo_hygiene.py`.
