# Evaluation noise of the reported loss

Computed by `hw7_scripts/eval_noise.py` with the 50-epoch checkpoint frozen; stand-in images (the run's 120 final samples, each used 8 or 9 times).

| Seed | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Reported-style loss | 0.019938 | 0.020570 | 0.017109 | 0.019940 | 0.020298 | 0.018627 |

- Across seeds: mean 0.01941, SD 0.00131 (6.8% of the mean), range 0.01711 to 0.02057.
- 95% interval for that relative SD (chi-square, 6 values): 4.2% to 16.6%.
- Per-image loss over all 6,000 draws: mean 0.01937, SD 0.03438, median 0.00679, maximum 0.4845. If the 1,000 draws of one evaluation were independent, its SD would be SD / sqrt(1000) = 0.00109 (5.6% of the mean); this is a formula, not a second measurement.

Per-image loss by timestep:

| Timesteps | Draws | Mean loss | SD |
|---|---|---|---|
| 0 to 9 | 56 | 0.2306 | 0.0840 |
| 10 to 24 | 93 | 0.1425 | 0.0342 |
| 25 to 49 | 144 | 0.0893 | 0.0241 |
| 50 to 99 | 335 | 0.0603 | 0.0151 |
| 100 to 199 | 613 | 0.0367 | 0.0100 |
| 200 to 299 | 607 | 0.0234 | 0.0059 |
| 300 to 499 | 1230 | 0.0117 | 0.0044 |
| 500 to 699 | 1175 | 0.0036 | 0.0018 |
| 700 to 999 | 1747 | 0.0009 | 0.0003 |

Share of the per-image variance between 10-step timestep bins: 90%. If ten timesteps were drawn at random, with replacement, from each 10-step bin instead of 1,000 from the whole range, an equally weighted mean of the 1,000 draws would have an SD of about 0.00034. Draws needed for an SD of 0.0001: about 118,219 from the whole range or 11,849 drawn in equal numbers from each 10-step bin.

For comparison, the run's ten first epochs (training images, same starting weights): mean 0.01603, SD 0.00090 (5.6% of the mean).
