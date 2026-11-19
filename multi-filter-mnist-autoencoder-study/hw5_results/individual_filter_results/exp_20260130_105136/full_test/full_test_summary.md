# Course model on FIND_EDGES: model_find_edges_20260130_105136.pt

All 10,000 MNIST test images. Course autoencoder (scripts/GA5A.py, 17,215,633 parameters).

## Model and baselines (MSE per pixel, averaged over images)

| Filter | Model MSE | Model MAE | Identity | Affine input | Mean image | Model / identity | Model / affine input |
|---|---|---|---|---|---|---|---|
| FIND_EDGES | 0.029489 | 0.068290 | 0.018066 | 0.016601 | 0.073880 | 1.63 | 1.78 |

## Normalized error

| Filter | Target global variance | Target mean per-pixel variance | Model / global variance | Model / per-pixel variance | Model / mean image |
|---|---|---|---|---|---|
| FIND_EDGES | 0.093706 | 0.073839 | 0.315 | 0.399 | 0.399 |

## Order, lowest first

- Model MSE: FIND_EDGES 0.029
- Model / global variance: FIND_EDGES 0.315
- Model / per-pixel variance: FIND_EDGES 0.399
- Model / mean image: FIND_EDGES 0.399
- Model / affine input: FIND_EDGES 1.776

- Model MSE above the identity baseline: FIND_EDGES.
- Model MSE above the affine-input baseline: FIND_EDGES.

## Per-image spread

| Filter | Per-image SD | Min | Median | Max | SE of a 100-image mean |
|---|---|---|---|---|---|
| FIND_EDGES | 0.014578 | 0.001666 | 0.027365 | 0.122375 | 0.001451 |

Columns of `full_test_summary.csv`: `affine_a` and `affine_b` are the fitted scale and offset; `share_zero` and `share_one` are the shares of target pixels exactly 0 and 1; `se_of_100_image_mean` is the standard error of the mean of 100 test images drawn without replacement (population SD over the square root of 100, times the finite-population factor).
