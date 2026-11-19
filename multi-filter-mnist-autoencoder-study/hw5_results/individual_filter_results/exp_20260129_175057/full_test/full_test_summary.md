# Course model on FIND_EDGES: model_find_edges_20260129_175057.pt

All 10,000 MNIST test images. Course autoencoder (scripts/GA5A.py, 17,215,633 parameters).

## Model and baselines (MSE per pixel, averaged over images)

| Filter | Model MSE | Model MAE | Identity | Affine input | Mean image | Model / identity | Model / affine input |
|---|---|---|---|---|---|---|---|
| FIND_EDGES | 0.028412 | 0.067863 | 0.018066 | 0.016601 | 0.073880 | 1.57 | 1.71 |

## Normalized error

| Filter | Target global variance | Target mean per-pixel variance | Model / global variance | Model / per-pixel variance | Model / mean image |
|---|---|---|---|---|---|
| FIND_EDGES | 0.093706 | 0.073839 | 0.303 | 0.385 | 0.385 |

## Order, lowest first

- Model MSE: FIND_EDGES 0.028
- Model / global variance: FIND_EDGES 0.303
- Model / per-pixel variance: FIND_EDGES 0.385
- Model / mean image: FIND_EDGES 0.385
- Model / affine input: FIND_EDGES 1.711

- Model MSE above the identity baseline: FIND_EDGES.
- Model MSE above the affine-input baseline: FIND_EDGES.

## Per-image spread

| Filter | Per-image SD | Min | Median | Max | SE of a 100-image mean |
|---|---|---|---|---|---|
| FIND_EDGES | 0.013250 | 0.001776 | 0.026649 | 0.090630 | 0.001318 |

Columns of `full_test_summary.csv`: `affine_a` and `affine_b` are the fitted scale and offset; `share_zero` and `share_one` are the shares of target pixels exactly 0 and 1; `se_of_100_image_mean` is the standard error of the mean of 100 test images drawn without replacement (population SD over the square root of 100, times the finite-population factor).
