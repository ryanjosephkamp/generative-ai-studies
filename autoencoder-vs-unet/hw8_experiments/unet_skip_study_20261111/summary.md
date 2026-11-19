Saved models (reference unit):

| Model | Parameters | Input | MSE | PSNR, mean of per-image (dB) | PSNR of mean MSE (dB) | SSIM, notebook | SSIM, standard |
|---|---|---|---|---|---|---|---|
| AutoEncoder | 16,978,051 | clean | 0.028227 ± 0.015592 | 16.26 | 15.49 | 0.7869 | 0.5436 |
| AutoEncoder | 16,978,051 | 30% noise | 0.045418 ± 0.019991 | 13.83 | 13.43 | 0.6444 | 0.3818 |
| VAE | 16,986,245 | clean | 0.028389 ± 0.015397 | 16.24 | 15.47 | 0.7820 | 0.5426 |
| VAE | 16,986,245 | 30% noise | 0.057627 ± 0.018574 | 12.63 | 12.39 | 0.5523 | 0.2680 |
| UNet_NoSkip_saved | 309,057 | clean | 0.001874 ± 0.000809 | 27.70 | 27.27 | 0.9871 | 0.9446 |
| UNet_NoSkip_saved | 309,057 | 30% noise | 0.002194 ± 0.000854 | 26.93 | 26.59 | 0.9848 | 0.9411 |

Trained variants, per seed, with the mean and range (min to max) over seeds:

| Variant | Seed | Clean MSE | 30% noise MSE | Clean PSNR of mean MSE (dB) | Clean SSIM, standard | Final training loss |
|---|---|---|---|---|---|---|
| unet_skip | 42 | 0.000893 | 0.001619 | 30.49 | 0.9545 | 0.012270 |
| unet_skip | 43 | 0.000881 | 0.001550 | 30.55 | 0.9254 | 0.012086 |
| unet_skip | 44 | 0.000955 | 0.001658 | 30.20 | 0.9215 | 0.012308 |
| unet_skip | mean | 0.000910 | 0.001609 | 30.41 | 0.9338 | 0.012221 |
| unet_skip | range | 0.000881 to 0.000955 | 0.001550 to 0.001658 | 30.20 to 30.55 | 0.9215 to 0.9545 | 0.012086 to 0.012308 |
| unet_noskip | 42 | 0.001841 | 0.002165 | 27.35 | 0.9383 | 0.012607 |
| unet_noskip | 43 | 0.001704 | 0.002032 | 27.68 | 0.9437 | 0.012413 |
| unet_noskip | 44 | 0.001918 | 0.002266 | 27.17 | 0.9322 | 0.012630 |
| unet_noskip | mean | 0.001821 | 0.002154 | 27.40 | 0.9381 | 0.012550 |
| unet_noskip | range | 0.001704 to 0.001918 | 0.002032 to 0.002266 | 27.17 to 27.68 | 0.9322 to 0.9437 | 0.012413 to 0.012630 |
| unet_noskip_latent2 | 42 | 0.032776 | 0.032472 | 14.84 | 0.4312 | 0.037205 |
| unet_noskip_latent2 | 43 | 0.032728 | 0.032362 | 14.85 | 0.4241 | 0.036943 |
| unet_noskip_latent2 | 44 | 0.032171 | 0.031891 | 14.93 | 0.4404 | 0.036839 |
| unet_noskip_latent2 | mean | 0.032558 | 0.032241 | 14.87 | 0.4319 | 0.036996 |
| unet_noskip_latent2 | range | 0.032171 to 0.032776 | 0.031891 to 0.032472 | 14.84 to 14.93 | 0.4241 to 0.4404 | 0.036839 to 0.037205 |
| unet_noskip_latent16 | 42 | 0.005899 | 0.005932 | 22.29 | 0.8517 | 0.015182 |
| unet_noskip_latent16 | 43 | 0.005810 | 0.005849 | 22.36 | 0.8695 | 0.014950 |
| unet_noskip_latent16 | 44 | 0.005976 | 0.006034 | 22.24 | 0.8144 | 0.015155 |
| unet_noskip_latent16 | mean | 0.005895 | 0.005938 | 22.30 | 0.8452 | 0.015095 |
| unet_noskip_latent16 | range | 0.005810 to 0.005976 | 0.005849 to 0.006034 | 22.24 to 22.36 | 0.8144 to 0.8695 | 0.014950 to 0.015182 |

Copy tests (MSE between output and its own noise-free input; trained variants are the mean over seeds, with the range below):

| Model | digits (in distribution) | rotated 90 degrees | flipped left-right | inverted (1 - x) | shifted 6 px down-right | random rectangles |
|---|---|---|---|---|---|---|
| AutoEncoder | 0.02876 | 0.06630 | 0.05459 | 0.74743 | 0.08427 | 0.09937 |
| VAE | 0.02863 | 0.06620 | 0.05169 | 0.69693 | 0.10338 | 0.10603 |
| UNet_NoSkip_saved | 0.00181 | 0.00262 | 0.00226 | 0.36739 | 0.00884 | 0.01342 |
| unet_skip, mean | 0.00087 | 0.00104 | 0.00097 | 0.26398 | 0.00371 | 0.00699 |
| unet_skip, range | 0.00084 to 0.00092 | 0.00102 to 0.00110 | 0.00094 to 0.00103 | 0.22379 to 0.31517 | 0.00331 to 0.00416 | 0.00654 to 0.00765 |
| unet_noskip, mean | 0.00177 | 0.00253 | 0.00222 | 0.48097 | 0.00892 | 0.01394 |
| unet_noskip, range | 0.00166 to 0.00187 | 0.00243 to 0.00264 | 0.00213 to 0.00232 | 0.45148 to 0.51401 | 0.00860 to 0.00918 | 0.01345 to 0.01440 |
| unet_noskip_latent2, mean | 0.03215 | 0.06883 | 0.05018 | 0.74621 | 0.08689 | 0.09480 |
| unet_noskip_latent2, range | 0.03189 to 0.03247 | 0.06776 to 0.07092 | 0.04953 to 0.05138 | 0.73985 to 0.75373 | 0.08483 to 0.08916 | 0.09344 to 0.09622 |
| unet_noskip_latent16, mean | 0.00593 | 0.02375 | 0.01638 | 0.80331 | 0.05487 | 0.05372 |
| unet_noskip_latent16, range | 0.00583 to 0.00603 | 0.02313 to 0.02423 | 0.01607 to 0.01669 | 0.75366 to 0.83770 | 0.05395 to 0.05619 | 0.05288 to 0.05531 |
