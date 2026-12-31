# Fusion module (Step 8)

The fusion module combines the two streams into one probability for every brand and `unknown`.
It uses the same score vector as the baselines (D050). The difference is how the text weight w is
chosen:

```
w        = sigmoid(theta · standardized(features) + b)        one weight per image
fused_c  = w · text_c + (1 − w) · logo_c                       for every brand c
p        = softmax([fused_1 … fused_K, u] / T)                 u = unknown score, T = temperature
```

| `fusion.mode` | w | Used for |
|---|---|---|
| `learned` (default) | predicted per image from the reliability signals | the pipeline |
| `fixed` | one value for all images, chosen on val (= B3) | ablation A3 |

## Reliability signals (features)

All of them come from the stream outputs, never from the label:

| Feature | Meaning |
|---|---|
| `text_best_match` | best fuzzy-match score of a brand alias (0 when no text) |
| `text_ocr_confidence` | mean OCR confidence of the tokens read |
| `text_margin` | text top-1 minus top-2 brand score |
| `text_log_tokens` | log(1 + number of tokens read) |
| `logo_top` | best cosine similarity to a reference logo |
| `logo_margin` | logo top-1 minus top-2 brand score |
| `agree` | 1 when both streams name the same top brand |

Features are standardized with the train mean and standard deviation. A positive coefficient means
"more weight on text when this signal is high".

## Fitting (D057, D058)

1. **Train partition:** theta, b, u and T are fitted together. The fit minimizes the negative
   log-likelihood (NLL) of the true class plus an L2 penalty on theta (L-BFGS, exact gradient
   checked against finite differences in the tests). There is no "correct weight" label to learn
   from. The model learns whichever weight best explains the true brands.
2. **Val partition:** two settings are chosen there.
   - The L2 strength, from `fusion.l2_grid`: larger values pull the model towards a fixed weight,
     which protects small training sets.
   - The temperature T, by temperature scaling: a model is over-confident on the images it was
     fitted on.

   Lowest val NLL wins in both cases.
3. **Calib and test are never read.** Calib is for the conformal threshold (Step 9), test for final
   results.

The seed sets the random starting point of the fit, so the three evaluation seeds show how stable
the fit is (D053).

## Running it

```
:: fit and save models\fusion\fusion.json (reuses the evaluation's stream cache)
python scripts\fit_fusion.py

:: compare against the baselines; F is the learned fusion, F vs B3 is ablation A3
python scripts\evaluate.py
python scripts\evaluate.py --baselines B3,F fusion.mode=fixed --label dev_test_a3_check
```

`fit_fusion.py` prints:
- the val NLL for each L2 strength;
- the chosen L2 strength, temperature and unknown score;
- the range of text weights on the val images;
- each feature's coefficient.

On the dev set the train part has only 24 images and val only 9, so the fit mainly checks that
the code runs end to end. Coefficients and comparisons with B3 only mean something on field data.

## Tests

`tests/unit/test_fusion.py` fits the model on synthetic data where each stream is reliable or not,
independently, per image. It then checks the four conflict cases from the brief:

- text strong and logo weak: trusts text;
- logo strong and text weak (or no text): trusts the logo;
- both weak: `unknown`;
- the two disagreeing: lower confidence than when they agree, and the second brand keeps real
  probability, so a prediction set can hold both.

The tests also check that:
- the learned weight beats the best fixed weight on held-out synthetic data;
- the fit never depends on the evaluated images;
- `fusion.mode: fixed` gives exactly B3.
