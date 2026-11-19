# Five-epoch comparison 20260130_171202: all test images

All 10,000 MNIST test images. Notebook autoencoder (scripts/notebook_model.py, 2,135,569 parameters), one model per filter.

## Model and baselines (MSE per pixel, averaged over images)

| Filter | Model MSE | Model MAE | Identity | Affine input | Mean image | Model / identity | Model / affine input |
|---|---|---|---|---|---|---|---|
| BLUR | 0.001312 | 0.020803 | 0.046721 | 0.019200 | 0.017506 | 0.03 | 0.07 |
| SMOOTH | 0.003411 | 0.026341 | 0.005535 | 0.003311 | 0.045133 | 0.62 | 1.03 |
| EMBOSS | 0.009360 | 0.051389 | 0.189401 | 0.048315 | 0.024193 | 0.05 | 0.19 |
| SHARPEN | 0.013140 | 0.037952 | 0.001932 | 0.001760 | 0.077057 | 6.80 | 7.47 |
| EDGE_ENHANCE | 0.017061 | 0.041909 | 0.005539 | 0.005261 | 0.082876 | 3.08 | 3.24 |
| FIND_EDGES | 0.024555 | 0.058323 | 0.018066 | 0.016601 | 0.073880 | 1.36 | 1.48 |
| CONTOUR | 0.031739 | 0.078642 | 0.582385 | 0.177038 | 0.085815 | 0.05 | 0.18 |

## Normalized error

| Filter | Target global variance | Target mean per-pixel variance | Model / global variance | Model / per-pixel variance | Model / mean image |
|---|---|---|---|---|---|
| BLUR | 0.040092 | 0.017479 | 0.033 | 0.075 | 0.075 |
| SMOOTH | 0.072642 | 0.045083 | 0.047 | 0.076 | 0.076 |
| EMBOSS | 0.055493 | 0.024184 | 0.169 | 0.387 | 0.387 |
| SHARPEN | 0.106407 | 0.076991 | 0.123 | 0.171 | 0.171 |
| EDGE_ENHANCE | 0.112213 | 0.082809 | 0.152 | 0.206 | 0.206 |
| FIND_EDGES | 0.093706 | 0.073839 | 0.262 | 0.333 | 0.332 |
| CONTOUR | 0.184439 | 0.085778 | 0.172 | 0.370 | 0.370 |

## Order, lowest first

- Model MSE: BLUR 0.001 < SMOOTH 0.003 < EMBOSS 0.009 < SHARPEN 0.013 < EDGE_ENHANCE 0.017 < FIND_EDGES 0.025 < CONTOUR 0.032
- Model / global variance: BLUR 0.033 < SMOOTH 0.047 < SHARPEN 0.123 < EDGE_ENHANCE 0.152 < EMBOSS 0.169 < CONTOUR 0.172 < FIND_EDGES 0.262
- Model / per-pixel variance: BLUR 0.075 < SMOOTH 0.076 < SHARPEN 0.171 < EDGE_ENHANCE 0.206 < FIND_EDGES 0.333 < CONTOUR 0.370 < EMBOSS 0.387
- Model / mean image: BLUR 0.075 < SMOOTH 0.076 < SHARPEN 0.171 < EDGE_ENHANCE 0.206 < FIND_EDGES 0.332 < CONTOUR 0.370 < EMBOSS 0.387
- Model / affine input: BLUR 0.068 < CONTOUR 0.179 < EMBOSS 0.194 < SMOOTH 1.030 < FIND_EDGES 1.479 < EDGE_ENHANCE 3.243 < SHARPEN 7.466

- Model MSE above the identity baseline: SHARPEN, EDGE_ENHANCE, FIND_EDGES.
- Model MSE above the affine-input baseline: SMOOTH, SHARPEN, EDGE_ENHANCE, FIND_EDGES.

## Per-image spread

| Filter | Per-image SD | Min | Median | Max | SE of a 100-image mean |
|---|---|---|---|---|---|
| BLUR | 0.000715 | 0.000170 | 0.001196 | 0.007524 | 0.000071 |
| SMOOTH | 0.002468 | 0.000185 | 0.002873 | 0.026191 | 0.000246 |
| EMBOSS | 0.003765 | 0.001461 | 0.009024 | 0.029489 | 0.000375 |
| SHARPEN | 0.007400 | 0.000828 | 0.012002 | 0.071380 | 0.000736 |
| EDGE_ENHANCE | 0.008573 | 0.000545 | 0.016095 | 0.083593 | 0.000853 |
| FIND_EDGES | 0.011857 | 0.000568 | 0.022913 | 0.075286 | 0.001180 |
| CONTOUR | 0.014200 | 0.002288 | 0.031011 | 0.112109 | 0.001413 |

Columns of `full_test_summary.csv`: `affine_a` and `affine_b` are the fitted scale and offset; `share_zero` and `share_one` are the shares of target pixels exactly 0 and 1; `se_of_100_image_mean` is the standard error of the mean of 100 test images drawn without replacement (population SD over the square root of 100, times the finite-population factor).
