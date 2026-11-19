# Results summary

Computed by `hw7_scripts/results_summary.py` from `all_results.json` (run `20260208_185411`, device NVIDIA A100-SXM4-80GB).

Setup recorded in the file: 10 runs; run k reloads the 50-epoch checkpoint and trains k more epochs with a new optimizer at learning rate 0.0001; batch size 16; 4 images per sampler per model.

## Training loss by run

Each value is the mean of the batch losses during one epoch, recorded while training on the training images, with one random timestep and noise draw per image.

| Run | Epoch 51 | Epoch 52 | Epoch 53 | Epoch 54 | Epoch 55 | Epoch 56 | Epoch 57 | Epoch 58 | Epoch 59 | Epoch 60 | Run mean | Last |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.017403 |  |  |  |  |  |  |  |  |  | 0.017403 | 0.017403 |
| 2 | 0.014078 | 0.015975 |  |  |  |  |  |  |  |  | 0.015026 | 0.015975 |
| 3 | 0.015498 | 0.014201 | 0.013990 |  |  |  |  |  |  |  | 0.014563 | 0.013990 |
| 4 | 0.015593 | 0.014102 | 0.013690 | 0.015023 |  |  |  |  |  |  | 0.014602 | 0.015023 |
| 5 | 0.015931 | 0.014282 | 0.014167 | 0.013913 | 0.013900 |  |  |  |  |  | 0.014439 | 0.013900 |
| 6 | 0.015955 | 0.014181 | 0.015533 | 0.015440 | 0.013855 | 0.015747 |  |  |  |  | 0.015118 | 0.015747 |
| 7 | 0.016750 | 0.013629 | 0.013902 | 0.014439 | 0.014517 | 0.014406 | 0.013914 |  |  |  | 0.014508 | 0.013914 |
| 8 | 0.016513 | 0.014357 | 0.013715 | 0.016297 | 0.015914 | 0.014761 | 0.013253 | 0.014129 |  |  | 0.014867 | 0.014129 |
| 9 | 0.015970 | 0.015351 | 0.015694 | 0.016898 | 0.016470 | 0.014117 | 0.014209 | 0.014926 | 0.014064 |  | 0.015300 | 0.014064 |
| 10 | 0.016617 | 0.014396 | 0.015344 | 0.016540 | 0.015990 | 0.013890 | 0.014043 | 0.016470 | 0.015489 | 0.015264 | 0.015404 | 0.015264 |

All 55 epochs: minimum 0.013253, maximum 0.017403, mean 0.014994, SD 0.001057.

## First epoch of each run

The 10 first epochs all start from the same weights with the same settings: mean 0.016031, SD 0.000900 (5.6% of the mean), range 0.014078 to 0.017403.

The 45 later epochs (second and after): mean 0.014764, SD 0.000953, range 0.013253 to 0.016898.

First epoch minus the mean of the rest of its run, for the 9 runs with two or more epochs: -0.001898, +0.001403, +0.001321, +0.001866, +0.001004, +0.002615, +0.001880, +0.000754, +0.001347.

- Higher in 8 of 9 runs; mean difference +0.001144 (95% interval +0.000172 to +0.002116), +8.0% of the rest of the run on average.
- Tests with one value per run: sign test p = 0.039; one-sample t on the differences t = 2.71, p = 0.027; Wilcoxon signed-rank p = 0.098.
- The per-batch losses are not in the file, so the loss within an epoch cannot be shown.

## Epochs after the first

Runs whose loss rose at least once from one epoch to the next: 7 of 9 runs with two or more epochs (runs 2, 4, 6, 7, 8, 9, 10).

One least-squares slope per run over its later epochs (8 runs with two or more later epochs), in loss per epoch: -0.000212, +0.000461, -0.000140, +0.000145, +0.000086, -0.000112, -0.000277, +0.000030.

- Mean slope -0.000002 per epoch (95% interval -0.000201 to +0.000196; t-test p = 0.979); positive in 4 of 8 runs (sign test p = 1.000).
- For reference, a single regression over all 45 later epochs, which treats them as independent: slope +0.0000195 per epoch (SE 0.0000649, p = 0.766, 95% interval -0.000111 to +0.000150).
- Last-epoch loss against run length: Spearman -0.345, p = 0.328.

## Image statistics against total epochs

Each value is the mean over one model's images from one sampler. Statistics of the gray image (0.299 R + 0.587 G + 0.114 B): brightness is its mean, brightness SD its standard deviation, dynamic range its maximum minus minimum, and edge density the mean absolute difference between horizontally and vertically neighboring pixels, averaged over the two directions.

| Sampler | Statistic | First model | Last model | Mean | SD over models | Spearman ρ with epochs | p |
|---|---|---|---|---|---|---|---|
| GA7E | brightness | 0.5907 | 0.3895 | 0.5025 | 0.1196 | +0.127 | 0.726 |
| GA7E | brightness SD | 0.2706 | 0.3456 | 0.2768 | 0.0384 | +0.067 | 0.855 |
| GA7E | dynamic range | 0.8202 | 0.9419 | 0.8651 | 0.0375 | +0.442 | 0.200 |
| GA7E | edge density | 0.0567 | 0.0581 | 0.0552 | 0.0053 | -0.236 | 0.511 |
| GA7G | brightness | 0.6871 | 0.4296 | 0.5170 | 0.1065 | +0.030 | 0.934 |
| GA7G | brightness SD | 0.2032 | 0.3274 | 0.2735 | 0.0417 | +0.042 | 0.907 |
| GA7G | dynamic range | 0.7682 | 0.9045 | 0.8692 | 0.0516 | +0.188 | 0.603 |
| GA7G | edge density | 0.0452 | 0.0554 | 0.0561 | 0.0070 | -0.115 | 0.751 |
| GA7H | brightness | 0.5638 | 0.4644 | 0.5331 | 0.1144 | +0.236 | 0.511 |
| GA7H | brightness SD | 0.2504 | 0.3061 | 0.2628 | 0.0396 | -0.127 | 0.726 |
| GA7H | dynamic range | 0.8425 | 0.8472 | 0.8557 | 0.0242 | +0.006 | 0.987 |
| GA7H | edge density | 0.0525 | 0.0537 | 0.0530 | 0.0083 | -0.479 | 0.162 |

Series with p < 0.05: 0 of 12 (no correction for the number of series).

Differences between the three samplers, Friedman test with the models as blocks:

| Statistic | Mean GA7E | Mean GA7G | Mean GA7H | χ² | p |
|---|---|---|---|---|---|
| brightness | 0.5025 | 0.5170 | 0.5331 | 0.20 | 0.905 |
| brightness SD | 0.2768 | 0.2735 | 0.2628 | 2.60 | 0.273 |
| dynamic range | 0.8651 | 0.8692 | 0.8557 | 0.60 | 0.741 |
| edge density | 0.0552 | 0.0561 | 0.0530 | 2.40 | 0.301 |

## Timing

| Extra epochs | train (s) | ga7e (s) | ga7g (s) | ga7h (s) | total (s) |
|---|---|---|---|---|---|
| 1 | 13.09 | 22.99 | 24.35 | 30.08 | 92.06 |
| 2 | 22.48 | 22.78 | 24.48 | 30.17 | 101.29 |
| 3 | 33.87 | 23.35 | 24.64 | 30.37 | 113.59 |
| 4 | 45.26 | 23.24 | 24.77 | 30.32 | 124.90 |
| 5 | 56.69 | 23.07 | 24.63 | 30.55 | 136.32 |
| 6 | 68.07 | 23.24 | 24.72 | 30.59 | 147.95 |
| 7 | 79.76 | 23.63 | 24.89 | 30.87 | 160.51 |
| 8 | 91.37 | 23.62 | 25.05 | 30.84 | 172.23 |
| 9 | 102.93 | 23.68 | 25.58 | 30.10 | 183.63 |
| 10 | 114.93 | 23.37 | 25.07 | 30.70 | 195.42 |
| Mean | 62.85 | 23.30 | 24.82 | 30.46 | 142.79 |

Training time against extra epochs: 11.41 s per epoch plus 0.11 s.
Whole run: 1428.1 s.
