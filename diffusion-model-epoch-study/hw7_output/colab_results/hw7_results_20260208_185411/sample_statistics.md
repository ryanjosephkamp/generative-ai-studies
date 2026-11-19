# Sample statistics

Computed by `hw7_scripts/sample_statistics.py` from the final figures of the 10 models in `hw7_results_20260208_185411`: 120 images, 12 per model (four per sampler).

Recovery: every 64 x 64 image is read from block centers; the largest difference between a block's center and a point a quarter-block away is 0 (0 means every block is uniform).

## Check against all_results.json

Recovered minus stored, over the ten models (the stored values are means over each set of four images):

| Sampler | Statistic | Mean difference | Largest absolute difference |
|---|---|---|---|
| GA7E | mean brightness | -5.6e-18 | 1.1e-16 |
| GA7E | std brightness | +8.3e-18 | 5.6e-17 |
| GA7E | dynamic range | +0.0e+00 | 0.0e+00 |
| GA7E | edge density | +6.9e-19 | 6.9e-18 |
| GA7G | mean brightness | -5.6e-18 | 1.1e-16 |
| GA7G | std brightness | +0.0e+00 | 0.0e+00 |
| GA7G | dynamic range | +0.0e+00 | 0.0e+00 |
| GA7G | edge density | -1.4e-18 | 6.9e-18 |
| GA7H | mean brightness | -5.6e-18 | 5.6e-17 |
| GA7H | std brightness | -5.6e-18 | 5.6e-17 |
| GA7H | dynamic range | +0.0e+00 | 0.0e+00 |
| GA7H | edge density | +6.9e-19 | 6.9e-18 |

## Differences between models (12 images each)

One-way ANOVA and Kruskal-Wallis across the ten models; the share of variance between models; Spearman correlation of the model means with epoch; and an F test for samplers in the model-by-script layout, against the variation within each model and script.

| Statistic | ANOVA F | p | Kruskal-Wallis p | Between-model share | Spearman ρ with epoch | p | Samplers F | p | SD over all images |
|---|---|---|---|---|---|---|---|---|---|
| blue minus red | 8.94 | 5.0e-10 | 6.6e-08 | 0.40 | +0.20 | 0.58 | 1.67 | 0.19 | 0.2459 |
| mean brightness | 5.41 | 4.0e-06 | 7.9e-05 | 0.27 | +0.25 | 0.49 | 0.42 | 0.66 | 0.1697 |
| std brightness | 2.56 | 1.0e-02 | 6.7e-03 | 0.12 | +0.02 | 0.96 | 0.43 | 0.65 | 0.0723 |
| dynamic range | 1.68 | 1.0e-01 | 3.6e-02 | 0.05 | +0.32 | 0.37 | 0.29 | 0.75 | 0.0809 |
| edge density | 2.39 | 1.7e-02 | 5.2e-02 | 0.10 | -0.25 | 0.49 | 0.57 | 0.57 | 0.0133 |

## Color by model

| Epoch | Mean R | Mean G | Mean B | Brightness | Blue − red | Images bluer than red |
|---|---|---|---|---|---|---|
| 51 | 0.546 | 0.641 | 0.650 | 0.614 | +0.104 | 8 of 12 |
| 52 | 0.485 | 0.375 | 0.348 | 0.404 | -0.137 | 5 of 12 |
| 53 | 0.474 | 0.516 | 0.351 | 0.485 | -0.123 | 4 of 12 |
| 54 | 0.500 | 0.479 | 0.547 | 0.493 | +0.047 | 10 of 12 |
| 55 | 0.580 | 0.373 | 0.279 | 0.424 | -0.301 | 1 of 12 |
| 56 | 0.577 | 0.415 | 0.447 | 0.467 | -0.130 | 3 of 12 |
| 57 | 0.655 | 0.515 | 0.352 | 0.538 | -0.303 | 0 of 12 |
| 58 | 0.606 | 0.737 | 0.750 | 0.699 | +0.144 | 8 of 12 |
| 59 | 0.529 | 0.664 | 0.660 | 0.623 | +0.131 | 11 of 12 |
| 60 | 0.456 | 0.406 | 0.467 | 0.428 | +0.011 | 8 of 12 |
