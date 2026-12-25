# Item detector (Step 4)

The detector finds the waste item in a photo and crops it out, so the text and logo streams read
the item and not the background. Code: `src/plastisight/detector/`. Settings:
`configs/detector.yaml`.

## Interface

```python
from plastisight.config import load_config
from plastisight.detector import build_detector
from plastisight.imageio import load_rgb

detector = build_detector(load_config("detector.yaml"))  # model is loaded once
detections = detector.detect(load_rgb("photo.jpg"))  # list[Detection], best first
```

- Each `Detection` has `box` (x1, y1, x2, y2 in pixels), `confidence`, `crop` (RGB) and
  `is_fallback`.
- If nothing is found, you get **one** detection covering the whole photo, with
  `is_fallback=True` and `confidence=0`. That is not an error.
- Boxes smaller than 0.2% of the photo are ignored (D029), at most 5 items are kept, and every crop gets 5%
  extra context.
- Setting `detector.backend=whole_image` skips localization entirely. This is the ablation for
  "is the detector worth it?".

## Train on the PC (Command Prompt)

```
.venv\Scripts\activate
python scripts\check_env.py          # must say device cuda, with no WARNING line
pip install -e ".[dev,ml]"
python scripts\preview_augment.py --n 8
python scripts\train_detector.py
```

- If `check_env.py` shows a WARNING about CUDA, follow "Fix: CUDA not available" in
  `docs/setup.md` first. `train_detector.py` refuses to start on the CPU when an NVIDIA GPU is
  present, unless you pass `--allow-cpu`.
- The first training run downloads the COCO-pretrained `yolo11s.pt` (about 20 MB).
- `batch: -1` lets Ultralytics pick the largest batch that fits in about 60% of the RTX 2060's memory.
- Training stops early if val mAP doesn't improve for 20 epochs.
- At the end, the script evaluates the best checkpoint on TACO val and copies it to
  `models\detector\best.pt`. It also appends the run to `runs\experiments.jsonl`, including the
  config, git commit, seed, dataset version, metrics, hardware and library versions.
- Plots (loss curves, precision-recall curve) are saved in `runs\detector\<run name>\`.

**If you run out of GPU memory** ("CUDA out of memory"), try these in order:
`python scripts\train_detector.py detector.train.batch=4`, then add `detector.train.imgsz=896`.

**Smoke test first (about a minute):**
`python scripts\train_detector.py --notes "smoke test" detector.train.epochs=1 detector.train.fraction=0.1`

## Check the result

```
python scripts\eval_detector.py
python scripts\detect_samples.py data\taco_yolo\images\val --limit 15
```

`eval_detector.py` re-measures mAP and logs an `eval` run. `detect_samples.py` writes the photos
with boxes, plus each crop, to `runs\detect_samples\`, and prints the time per image. Boxes are red,
and the whole-image fallback is orange.

## Why did it use the whole image?

```
python scripts\diagnose_detector.py
```

This runs every TACO val image once, keeps all the raw boxes, then replays the detector's filters
for several settings of `conf` (minimum confidence) and `min_box_fraction` (minimum box area).
For each setting it reports:

- **fallback rate**, split into *below conf* (no box was confident enough) and *too small* (boxes
  were confident enough, but all were smaller than the area limit);
- **hit rate**: the top box overlaps any real item (IoU ≥ 0.5);
- **main-item hit rate**: the top box overlaps the **largest** real item. PlastiSight photos show
  one main item, so this is the number closest to how the pipeline is used.

It also prints how small TACO's items are. The run is logged as `stage: detector_diagnosis`.
Choosing `conf` and `min_box_fraction` from this uses TACO val only, never field data.

## Augmentation (training only)

| Degradation | How | Config key |
|---|---|---|
| Rotation, perspective, shear | Ultralytics RandomPerspective (moves boxes too) | `train.degrees`, `train.perspective`, `train.shear` |
| Brightness / contrast | `A.RandomBrightnessContrast` | `augment.brightness_contrast` |
| Motion blur, defocus blur | `A.MotionBlur`, `A.Defocus` | `augment.motion_blur`, `augment.defocus` |
| Sensor noise | `A.GaussNoise` | `augment.noise` |
| JPEG artefacts | `A.ImageCompression` | `augment.jpeg` |
| Glare highlights | `GlareHighlight` (ours, `augment.py`) | `augment.glare` |
| Partial occlusion | `A.CoarseDropout` with grey patches | `augment.occlusion` |

Ultralytics adds its usual mosaic, flips and colour jitter on top. Validation and inference never
see any of these changes.

## Anchors (proposal note)

The proposal mentions k-means anchors. YOLO11 and YOLO26 are **anchor-free**: each grid cell
predicts the box edges directly, so there are no anchor boxes to fit. In the write-up, replace the
k-means step with one sentence saying that an anchor-free detector predicts box size directly,
which removes anchor tuning (decision D006).
