# Data contracts

All stages talk to each other only through the objects defined in
`src/plastisight/contracts.py`. They are pydantic models, so invalid values are rejected the moment
an object is created.

```
manifest row ──► detector ──► Detection ──┬─► text stream ──► TextResult ──┐
                                          └─► logo stream ──► LogoResult ──┴─► fusion
                                                 ──► FusedResult ──► gate ──► GateDecision
```

## Manifest (CSV, one row per photo)

Any dataset enters the pipeline through a manifest. Your field photos will need only a new
manifest, not new code. Check one with:

```
python scripts/validate_manifest.py path/to/manifest.csv --image-root path/to/images
```

| Column | Required | Type / allowed values | Notes |
|---|---|---|---|
| `item_id` | yes | text | One physical item. All its photos share this ID. |
| `image_id` | yes | text, unique | One photo. |
| `image_path` | yes | relative path | Relative to the dataset folder. `\` is converted to `/`. Absolute paths and `..` are rejected. |
| `brand` | yes | brand name or `unknown` | Must be in `brands.yaml` when checked with `--brands`. |
| `parent_company` | no | text | |
| `packaging_type` | no | text | e.g. bottle, wrapper, sachet |
| `damage_level` | field: yes, others: no | 0 intact · 1 light · 2 moderate · 3 severe | See the damage scale below. |
| `capture_time` | no | ISO 8601, e.g. `2026-12-01T09:30:00` | |
| `lat`, `lon` | no, but both or neither | degrees | Rounded to 3 decimals (about 110 m) when loaded. |
| `site` | no | text | |
| `contributor_id` | no | text | Pseudonymous ID, never a name. |
| `split` | no (default `unassigned`) | `train` · `val` · `calib` · `test` · `unassigned` | Item-level (decision D005). |
| `annotator_id` | no | text | |
| `second_annotator_label` | no | brand name | For inter-annotator agreement. |
| `source` | yes | `taco` · `logodet` · `brandwaste` · `field` · `dev` | `dev` is for testing code only, never for evaluation claims. |

Empty cells mean "not given". Files saved from Excel on Windows (UTF-8 with BOM) are accepted.

### Dataset-level rules

The validator also checks across rows:

- `image_id` is unique.
- All photos of one item are in the **same split**. This is data rule 5. The full leakage test
  comes in Step 3.
- All photos of one item have the **same brand**.
- Optional: every brand is in `brands.yaml`, and every image file exists.

All problems are listed together, with CSV line numbers.

### dataset_version

`dataset_version(manifest)` returns `<file name>-<12-character hash>` of the manifest contents.
It is what goes into the experiment log, so each result is tied to the exact rows used. Windows
and Mac line endings give the same hash.

### Damage scale (decision D013, provisional)

| Level | Name | Meaning |
|---|---|---|
| 0 | intact | Label and logo fully readable |
| 1 | light | Creased or dirty, but text and logo mostly visible |
| 2 | moderate | Torn, faded or crushed; part of the text or logo missing |
| 3 | severe | Most of the label missing, burnt or shredded |

## Pipeline objects

| Object | Produced by | Key fields | Rules enforced |
|---|---|---|---|
| `Detection` | detector | `box` (x1, y1, x2, y2 px), `confidence`, `crop` (H×W×3 uint8), `is_fallback` | Box has positive size; confidence in [0, 1]; crop is not saved to JSON. |
| `TextResult` | text stream | `tokens` (OCR text + confidence), `matches` (lexicon hits: brand, alias, OCR text, similarity, `ocr_confidence`), `brand_scores`, `reliability` (mean OCR confidence, best match score, margin, token count) | Scores in [0, 1], sorted best-first, one per brand; `TextResult.empty()` when no text is found. Brand scores are text similarity only; OCR confidence is kept separately (D034). |
| `LogoResult` | logo stream | `brand_scores` (cosine similarity), `margin`, `retrieved_ids` | Similarities in [-1, 1], sorted; margin must equal top-1 minus top-2. Use `LogoResult.from_scores` so it is computed for you. |
| `FusedResult` | fusion | `probs` (includes `unknown`), `text_weight` w, `text_scores`, `logo_scores` | Probabilities in [0, 1] and summing to 1. |
| `GateDecision` | gate | `prediction_set`, `decision`, `alpha`, `message` | One brand means `accept`; empty or several brands means `defer`. Any other combination is rejected. |
