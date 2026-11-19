# GA17C rerun: measurements

Mean |difference| is on the 0 to 255 scale over pixels and channels, at the images' own size; SSIM is on grayscale at 256 x 256. "Plain" is the plain-prompt image of the same seed and source. "Ref" is the (1.0, 0.0) image of the same arm and seed for 4B, and the 0.8 image for 4C.

## Exp 4B

### logged, bracket, a van gogh painting seed 123

| | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 7.80 | 6.89 | 6.89 | 6.91 | 5.81 | 6.78 | 6.86 | 6.16 |
| SSIM with ref | 1.000 | 0.915 | 0.926 | 0.929 | 0.925 | 0.944 | 0.928 | 0.928 | 0.937 |
| Mean abs. diff. from plain | 37.27 | 38.53 | 37.98 | 38.19 | 38.31 | 38.03 | 38.12 | 38.35 | 37.75 |
| SSIM with plain | 0.512 | 0.489 | 0.499 | 0.499 | 0.498 | 0.503 | 0.499 | 0.497 | 0.506 |
| CLIP similarity to the style prompt | 0.2134 | 0.2174 | 0.2151 | 0.2180 | 0.2153 | 0.2182 | 0.2163 | 0.2193 | 0.2178 |
| CLIP similarity to the content prompt | 0.3431 | 0.3423 | 0.3412 | 0.3420 | 0.3429 | 0.3412 | 0.3431 | 0.3431 | 0.3424 |

Spearman, style weight vs. difference from plain: 0.05; Spearman, style weight vs. CLIP style similarity: 0.617.

### logged, bracket, a van gogh painting seed 42

| | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 4.62 | 4.76 | 5.15 | 4.48 | 4.13 | 4.26 | 4.45 | 4.95 |
| SSIM with ref | 1.000 | 0.973 | 0.966 | 0.959 | 0.969 | 0.975 | 0.973 | 0.970 | 0.956 |
| Mean abs. diff. from plain | 38.24 | 37.86 | 37.49 | 37.65 | 37.84 | 38.16 | 37.88 | 38.05 | 37.87 |
| SSIM with plain | 0.538 | 0.539 | 0.542 | 0.545 | 0.542 | 0.541 | 0.542 | 0.542 | 0.548 |
| CLIP similarity to the style prompt | 0.2331 | 0.2357 | 0.2371 | 0.2361 | 0.2385 | 0.2352 | 0.2379 | 0.2395 | 0.2353 |
| CLIP similarity to the content prompt | 0.3465 | 0.3449 | 0.3388 | 0.3406 | 0.3384 | 0.3456 | 0.3400 | 0.3390 | 0.3474 |

Spearman, style weight vs. difference from plain: 0.15; Spearman, style weight vs. CLIP style similarity: 0.367.

### rerun, and, a van gogh painting seed 123

| | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 9.06 | 15.23 | 23.89 | 27.91 | 38.84 | 42.19 | 42.82 | 42.43 |
| SSIM with ref | 1.000 | 0.896 | 0.805 | 0.663 | 0.608 | 0.502 | 0.437 | 0.430 | 0.428 |
| Mean abs. diff. from plain | 19.72 | 21.12 | 24.85 | 29.85 | 34.24 | 42.69 | 45.64 | 46.28 | 45.91 |
| SSIM with plain | 0.723 | 0.714 | 0.644 | 0.558 | 0.540 | 0.482 | 0.425 | 0.411 | 0.407 |
| CLIP similarity to the style prompt | 0.1132 | 0.1162 | 0.1252 | 0.1201 | 0.2040 | 0.1405 | 0.2487 | 0.2874 | 0.2788 |
| CLIP similarity to the content prompt | 0.3483 | 0.3436 | 0.3402 | 0.3254 | 0.3178 | 0.1806 | 0.0965 | 0.1060 | 0.1222 |

Spearman, style weight vs. difference from plain: 0.983; Spearman, style weight vs. CLIP style similarity: 0.95.

### rerun, and, a van gogh painting seed 42

| | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 15.61 | 21.91 | 31.58 | 41.07 | 42.54 | 41.67 | 39.41 | 38.46 |
| SSIM with ref | 1.000 | 0.738 | 0.664 | 0.533 | 0.426 | 0.530 | 0.518 | 0.512 | 0.502 |
| Mean abs. diff. from plain | 23.79 | 27.23 | 28.91 | 35.01 | 42.02 | 42.97 | 43.43 | 42.51 | 42.72 |
| SSIM with plain | 0.636 | 0.584 | 0.572 | 0.504 | 0.483 | 0.461 | 0.479 | 0.505 | 0.505 |
| CLIP similarity to the style prompt | 0.1167 | 0.1155 | 0.1519 | 0.1636 | 0.1297 | 0.1863 | 0.1989 | 0.1809 | 0.2080 |
| CLIP similarity to the content prompt | 0.3630 | 0.3594 | 0.3464 | 0.3202 | 0.1969 | 0.1020 | 0.0935 | 0.1072 | 0.0663 |

Spearman, style weight vs. difference from plain: 0.867; Spearman, style weight vs. CLIP style similarity: 0.883.

### rerun, blend, a van gogh painting seed 123

| | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 10.18 | 17.81 | 25.93 | 31.52 | 38.50 | 46.77 | 45.53 | 45.40 |
| SSIM with ref | 1.000 | 0.889 | 0.752 | 0.640 | 0.561 | 0.517 | 0.411 | 0.404 | 0.401 |
| Mean abs. diff. from plain | 0.00 | 10.18 | 17.81 | 25.93 | 31.52 | 38.50 | 46.77 | 45.53 | 45.40 |
| SSIM with plain | 1.000 | 0.889 | 0.752 | 0.640 | 0.561 | 0.517 | 0.411 | 0.404 | 0.401 |
| CLIP similarity to the style prompt | 0.1068 | 0.1082 | 0.1060 | 0.1244 | 0.1679 | 0.2131 | 0.2643 | 0.2768 | 0.2819 |
| CLIP similarity to the content prompt | 0.3495 | 0.3564 | 0.3572 | 0.3366 | 0.2830 | 0.2344 | 0.1464 | 0.1293 | 0.1165 |

Spearman, style weight vs. difference from plain: 0.933; Spearman, style weight vs. CLIP style similarity: 0.95.

### rerun, blend, a van gogh painting seed 42

| | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 11.40 | 18.47 | 26.86 | 33.54 | 38.67 | 39.56 | 42.49 | 43.55 |
| SSIM with ref | 1.000 | 0.848 | 0.731 | 0.582 | 0.527 | 0.496 | 0.490 | 0.483 | 0.479 |
| Mean abs. diff. from plain | 0.00 | 11.40 | 18.47 | 26.86 | 33.54 | 38.67 | 39.56 | 42.49 | 43.55 |
| SSIM with plain | 1.000 | 0.848 | 0.731 | 0.582 | 0.527 | 0.496 | 0.490 | 0.483 | 0.479 |
| CLIP similarity to the style prompt | 0.0909 | 0.1103 | 0.1042 | 0.1424 | 0.1480 | 0.1812 | 0.2194 | 0.2638 | 0.2648 |
| CLIP similarity to the content prompt | 0.3797 | 0.3786 | 0.3800 | 0.3699 | 0.2995 | 0.2010 | 0.0824 | 0.0844 | 0.0696 |

Spearman, style weight vs. difference from plain: 1.0; Spearman, style weight vs. CLIP style similarity: 0.983.

## Exp 4C

### logged, bracket, a pencil sketch seed 123

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 5.44 | 10.12 |
| SSIM with ref | 1.000 | 0.966 | 0.873 |
| Mean abs. diff. from plain | 38.52 | 38.68 | 39.27 |
| SSIM with plain | 0.553 | 0.556 | 0.551 |
| CLIP similarity to the style prompt | 0.1651 | 0.1705 | 0.1749 |
| CLIP similarity to the content prompt | 0.3457 | 0.3440 | 0.3414 |

Spearman, style weight vs. difference from plain: 1.0; Spearman, style weight vs. CLIP style similarity: 1.0.

### logged, bracket, a pencil sketch seed 42

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 3.60 | 3.41 |
| SSIM with ref | 1.000 | 0.977 | 0.981 |
| Mean abs. diff. from plain | 34.89 | 34.97 | 34.85 |
| SSIM with plain | 0.530 | 0.526 | 0.527 |
| CLIP similarity to the style prompt | 0.1851 | 0.1876 | 0.1869 |
| CLIP similarity to the content prompt | 0.3645 | 0.3610 | 0.3618 |

Spearman, style weight vs. difference from plain: -0.5; Spearman, style weight vs. CLIP style similarity: 0.5.

### logged, bracket, a van gogh painting seed 123

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 4.32 | 3.46 |
| SSIM with ref | 1.000 | 0.969 | 0.983 |
| Mean abs. diff. from plain | 37.98 | 38.03 | 37.75 |
| SSIM with plain | 0.499 | 0.503 | 0.506 |
| CLIP similarity to the style prompt | 0.2151 | 0.2182 | 0.2178 |
| CLIP similarity to the content prompt | 0.3412 | 0.3412 | 0.3424 |

Spearman, style weight vs. difference from plain: -0.5; Spearman, style weight vs. CLIP style similarity: 0.5.

### logged, bracket, a van gogh painting seed 42

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 3.96 | 4.00 |
| SSIM with ref | 1.000 | 0.973 | 0.975 |
| Mean abs. diff. from plain | 37.49 | 38.16 | 37.87 |
| SSIM with plain | 0.542 | 0.541 | 0.548 |
| CLIP similarity to the style prompt | 0.2371 | 0.2352 | 0.2353 |
| CLIP similarity to the content prompt | 0.3388 | 0.3456 | 0.3474 |

Spearman, style weight vs. difference from plain: 0.5; Spearman, style weight vs. CLIP style similarity: -0.5.

### logged, bracket, a watercolor painting seed 123

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 3.20 | 2.95 |
| SSIM with ref | 1.000 | 0.987 | 0.987 |
| Mean abs. diff. from plain | 31.14 | 30.78 | 31.08 |
| SSIM with plain | 0.627 | 0.627 | 0.626 |
| CLIP similarity to the style prompt | 0.2185 | 0.2181 | 0.2152 |
| CLIP similarity to the content prompt | 0.3414 | 0.3411 | 0.3433 |

Spearman, style weight vs. difference from plain: -0.5; Spearman, style weight vs. CLIP style similarity: -1.0.

### logged, bracket, a watercolor painting seed 42

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 4.24 | 5.24 |
| SSIM with ref | 1.000 | 0.977 | 0.961 |
| Mean abs. diff. from plain | 24.83 | 24.55 | 25.11 |
| SSIM with plain | 0.622 | 0.625 | 0.624 |
| CLIP similarity to the style prompt | 0.2150 | 0.2005 | 0.2164 |
| CLIP similarity to the content prompt | 0.3525 | 0.3483 | 0.3507 |

Spearman, style weight vs. difference from plain: 0.5; Spearman, style weight vs. CLIP style similarity: 0.5.

### rerun, and, a pencil sketch seed 123

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 40.77 | 46.12 |
| SSIM with ref | 1.000 | 0.491 | 0.481 |
| Mean abs. diff. from plain | 22.07 | 46.29 | 48.30 |
| SSIM with plain | 0.691 | 0.443 | 0.439 |
| CLIP similarity to the style prompt | 0.1167 | 0.1789 | 0.2032 |
| CLIP similarity to the content prompt | 0.3416 | 0.2505 | 0.1763 |

Spearman, style weight vs. difference from plain: 1.0; Spearman, style weight vs. CLIP style similarity: 1.0.

### rerun, and, a pencil sketch seed 42

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 32.67 | 33.52 |
| SSIM with ref | 1.000 | 0.568 | 0.560 |
| Mean abs. diff. from plain | 29.41 | 40.85 | 38.77 |
| SSIM with plain | 0.542 | 0.472 | 0.484 |
| CLIP similarity to the style prompt | 0.1285 | 0.1887 | 0.1783 |
| CLIP similarity to the content prompt | 0.3366 | 0.1892 | 0.1257 |

Spearman, style weight vs. difference from plain: 0.5; Spearman, style weight vs. CLIP style similarity: 0.5.

### rerun, and, a van gogh painting seed 123

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 35.01 | 38.60 |
| SSIM with ref | 1.000 | 0.500 | 0.443 |
| Mean abs. diff. from plain | 24.85 | 42.69 | 45.91 |
| SSIM with plain | 0.644 | 0.482 | 0.407 |
| CLIP similarity to the style prompt | 0.1252 | 0.1405 | 0.2788 |
| CLIP similarity to the content prompt | 0.3402 | 0.1806 | 0.1222 |

Spearman, style weight vs. difference from plain: 1.0; Spearman, style weight vs. CLIP style similarity: 1.0.

### rerun, and, a van gogh painting seed 42

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 33.50 | 29.15 |
| SSIM with ref | 1.000 | 0.622 | 0.590 |
| Mean abs. diff. from plain | 28.91 | 42.97 | 42.72 |
| SSIM with plain | 0.572 | 0.461 | 0.505 |
| CLIP similarity to the style prompt | 0.1519 | 0.1863 | 0.2080 |
| CLIP similarity to the content prompt | 0.3464 | 0.1020 | 0.0663 |

Spearman, style weight vs. difference from plain: 0.5; Spearman, style weight vs. CLIP style similarity: 1.0.

### rerun, and, a watercolor painting seed 123

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 30.34 | 41.41 |
| SSIM with ref | 1.000 | 0.611 | 0.528 |
| Mean abs. diff. from plain | 21.81 | 36.39 | 42.85 |
| SSIM with plain | 0.673 | 0.519 | 0.471 |
| CLIP similarity to the style prompt | 0.1142 | 0.1870 | 0.2445 |
| CLIP similarity to the content prompt | 0.3330 | 0.2263 | 0.0658 |

Spearman, style weight vs. difference from plain: 1.0; Spearman, style weight vs. CLIP style similarity: 1.0.

### rerun, and, a watercolor painting seed 42

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 39.85 | 42.91 |
| SSIM with ref | 1.000 | 0.531 | 0.469 |
| Mean abs. diff. from plain | 25.56 | 42.87 | 43.93 |
| SSIM with plain | 0.609 | 0.483 | 0.430 |
| CLIP similarity to the style prompt | 0.1218 | 0.1718 | 0.2286 |
| CLIP similarity to the content prompt | 0.3550 | 0.1076 | 0.0487 |

Spearman, style weight vs. difference from plain: 1.0; Spearman, style weight vs. CLIP style similarity: 1.0.

### rerun, blend, a pencil sketch seed 123

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 45.85 | 53.69 |
| SSIM with ref | 1.000 | 0.441 | 0.377 |
| Mean abs. diff. from plain | 15.54 | 48.48 | 54.19 |
| SSIM with plain | 0.779 | 0.432 | 0.365 |
| CLIP similarity to the style prompt | 0.1202 | 0.1708 | 0.2776 |
| CLIP similarity to the content prompt | 0.3523 | 0.2017 | 0.0893 |

Spearman, style weight vs. difference from plain: 1.0; Spearman, style weight vs. CLIP style similarity: 1.0.

### rerun, blend, a pencil sketch seed 42

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 35.89 | 36.65 |
| SSIM with ref | 1.000 | 0.511 | 0.509 |
| Mean abs. diff. from plain | 18.62 | 41.43 | 39.70 |
| SSIM with plain | 0.706 | 0.449 | 0.472 |
| CLIP similarity to the style prompt | 0.1323 | 0.1897 | 0.2182 |
| CLIP similarity to the content prompt | 0.3599 | 0.2050 | 0.1276 |

Spearman, style weight vs. difference from plain: 0.5; Spearman, style weight vs. CLIP style similarity: 1.0.

### rerun, blend, a van gogh painting seed 123

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 30.70 | 40.01 |
| SSIM with ref | 1.000 | 0.547 | 0.445 |
| Mean abs. diff. from plain | 17.81 | 38.50 | 45.40 |
| SSIM with plain | 0.752 | 0.517 | 0.401 |
| CLIP similarity to the style prompt | 0.1060 | 0.2131 | 0.2819 |
| CLIP similarity to the content prompt | 0.3572 | 0.2344 | 0.1165 |

Spearman, style weight vs. difference from plain: 1.0; Spearman, style weight vs. CLIP style similarity: 1.0.

### rerun, blend, a van gogh painting seed 42

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 35.69 | 38.60 |
| SSIM with ref | 1.000 | 0.461 | 0.473 |
| Mean abs. diff. from plain | 18.47 | 38.67 | 43.55 |
| SSIM with plain | 0.731 | 0.496 | 0.479 |
| CLIP similarity to the style prompt | 0.1042 | 0.1812 | 0.2648 |
| CLIP similarity to the content prompt | 0.3800 | 0.2010 | 0.0696 |

Spearman, style weight vs. difference from plain: 1.0; Spearman, style weight vs. CLIP style similarity: 1.0.

### rerun, blend, a watercolor painting seed 123

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 24.39 | 45.41 |
| SSIM with ref | 1.000 | 0.651 | 0.499 |
| Mean abs. diff. from plain | 14.70 | 28.65 | 45.74 |
| SSIM with plain | 0.796 | 0.576 | 0.460 |
| CLIP similarity to the style prompt | 0.1010 | 0.1816 | 0.2462 |
| CLIP similarity to the content prompt | 0.3514 | 0.2537 | 0.0673 |

Spearman, style weight vs. difference from plain: 1.0; Spearman, style weight vs. CLIP style similarity: 1.0.

### rerun, blend, a watercolor painting seed 42

| | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| Mean abs. diff. from ref | 0.00 | 39.48 | 47.18 |
| SSIM with ref | 1.000 | 0.478 | 0.455 |
| Mean abs. diff. from plain | 19.33 | 40.67 | 45.50 |
| SSIM with plain | 0.709 | 0.479 | 0.403 |
| CLIP similarity to the style prompt | 0.1034 | 0.1351 | 0.2369 |
| CLIP similarity to the content prompt | 0.3801 | 0.1902 | 0.0355 |

Spearman, style weight vs. difference from plain: 1.0; Spearman, style weight vs. CLIP style similarity: 1.0.

## Check images against the logged images

| Check | Logged image | Mean abs. diff. | SSIM | Identical pixels |
|---|---|---|---|---|
| ga17c_check_bracket_w0.8_seed123 | exp4_ga17c_compel/ga17c_4b_w0.8_seed123.png | 0.83 | 0.998 | False |
| ga17c_check_bracket_w0.8_seed42 | exp4_ga17c_compel/ga17c_4b_w0.8_seed42.png | 0.39 | 0.999 | False |
| ga17c_check_plain_seed123 | exp4_ga17c_compel/ga17c_4a_baseline_seed123.png | 0.72 | 0.998 | False |
| ga17c_check_plain_seed42 | exp4_ga17c_compel/ga17c_4a_baseline_seed42.png | 0.47 | 0.999 | False |

## Pairs with the same prompt string and seed

| Image | Image | Same conditioning | Identical pixels | Mean abs. diff. |
|---|---|---|---|---|
| ga17c_4b_blend_w1.0_seed123 | ga17c_check_plain_seed123 | True | True | 0.00 |
| ga17c_4b_blend_w1.0_seed42 | ga17c_check_plain_seed42 | True | True | 0.00 |
| ga17c_4c_blend_vangogh_0.8_seed42 | ga17c_4b_blend_w0.8_seed42 | True | True | 0.00 |
| ga17c_4c_blend_vangogh_0.8_seed123 | ga17c_4b_blend_w0.8_seed123 | True | True | 0.00 |
| ga17c_4c_blend_vangogh_0.5_seed42 | ga17c_4b_blend_w0.5_seed42 | True | True | 0.00 |
| ga17c_4c_blend_vangogh_0.5_seed123 | ga17c_4b_blend_w0.5_seed123 | True | True | 0.00 |
| ga17c_4c_blend_vangogh_0.2_seed42 | ga17c_4b_blend_w0.2_seed42 | True | True | 0.00 |
| ga17c_4c_blend_vangogh_0.2_seed123 | ga17c_4b_blend_w0.2_seed123 | True | True | 0.00 |
| ga17c_4c_and_vangogh_0.8_seed42 | ga17c_4b_and_w0.8_seed42 | True | True | 0.00 |
| ga17c_4c_and_vangogh_0.8_seed123 | ga17c_4b_and_w0.8_seed123 | True | True | 0.00 |
| ga17c_4c_and_vangogh_0.5_seed42 | ga17c_4b_and_w0.5_seed42 | True | True | 0.00 |
| ga17c_4c_and_vangogh_0.5_seed123 | ga17c_4b_and_w0.5_seed123 | True | True | 0.00 |
| ga17c_4c_and_vangogh_0.2_seed42 | ga17c_4b_and_w0.2_seed42 | True | True | 0.00 |
| ga17c_4c_and_vangogh_0.2_seed123 | ga17c_4b_and_w0.2_seed123 | True | True | 0.00 |

