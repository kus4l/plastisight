# configs/

| File | Purpose | Added in |
|---|---|---|
| `base.yaml` | Seed, device, paths shared by all runs | Step 1 |
| `brands.yaml` | Brand names, OCR aliases, parent company, reference logo paths | Step 3 |
| `data.yaml` | Dataset locations and split settings | Step 3 |
| `detector.yaml` | YOLO model size, image size, augmentation | Step 4 |
| `text.yaml` | OCR engine, matching thresholds, glare flag | Step 5 |
| `logo.yaml` | Backbone, loss, embedding size, gallery | Step 6 |
| `eval.yaml` | Seeds, bootstrap settings, baselines | Step 7 |
| `fusion.yaml` | Per-instance vs fixed weight, temperature | Step 8 |
| `gate.yaml` | α, nonconformity score | Step 9 |

Load with `plastisight.config.load_config("detector.yaml", overrides=["seed=7"])`.
