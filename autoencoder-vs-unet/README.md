# Autoencoder, VAE, and a UNet without skip connections on MNIST

The study removes the skip connections from a small UNet and compares it on MNIST digits with a standard autoencoder and a variational autoencoder (VAE). On the same clean test digits, the skip-free UNet scored far better (test MSE 0.001874 against 0.0282 for the autoencoder and 0.0284 for the VAE decoded from its mean), but removing the skips did not turn it into an autoencoder: its narrowest layer holds 4,096 values, four times the 1,024 input pixels, while the two autoencoders pass each image through 2 numbers. Follow-up runs with three training seeds each show that the skip connections halve the UNet's clean-input error, and that a 2-value bottleneck brings the skip-free UNet's error close to the autoencoder's.
Coursework for CS 6078 Generative AI, University of Cincinnati, spring 2026; follow-up runs November 2026.

## Question

A UNet passes features from its encoder straight to its decoder through skip connections. With those removed, every feature has to pass through the narrowest layer, as in an autoencoder. The study trains a skip-free UNet, an autoencoder, and a VAE on the same data, for the same number of epochs, with the same batch size and learning rate, and compares how closely their outputs match the original digits. The follow-up runs add the UNet with its skip connections and the skip-free UNet with a 2-value or a 16-value bottleneck.

## Setup

- Data: MNIST from the Hugging Face Hub, 60,000 training and 10,000 test images, resized to 32 × 32 and scaled to [0, 1].
- Autoencoder: four convolutional blocks (128 to 1024 channels) encode each image into a 2-dimensional latent vector, and transposed convolutions decode it. MSE loss, 16,978,051 parameters.
- VAE: the same layout with mean and log-variance outputs, trained on the squared error summed over pixels plus the KL divergence, 16,986,245 parameters.
- UNet without skip connections: three convolution layers down (32, 64, and 64 channels, with two max-pooling steps) and three up, 309,057 parameters; its narrowest layer is 64 × 8 × 8 = 4,096 values. It is trained as a denoiser: inputs are blended with uniform noise at a random strength from 0 to 1, and the target is the clean digit. The original evaluation gave it test inputs with 30% noise.
- Original run: 20 epochs per model, batch size 64, learning rate 1e-4 (AdamW for the autoencoders, Adam for the UNet), seed 42, one run each, on one NVIDIA A100 in Google Colab (`hw8_scripts/hw8_implementation/kamp_hw8_colab.ipynb`).
- Follow-up runs (`unet_skip_study.py`, November 11, 2026, one NVIDIA A10): the course's UNet with its additive skip connections (309,057 parameters), the skip-free UNet trained again, and the skip-free UNet with a linear bottleneck of 2 values (329,539 parameters) or 16 values (444,241), each trained with seeds 42, 43, and 44 under the original UNet settings. All of them, and the three saved models, are scored on the same clean and 30%-noise test images.
- Metrics on all 10,000 test images: MSE, PSNR (the mean of per-image values), and SSIM. The original SSIM uses one window over the whole image; the follow-up runs also report standard SSIM (11 × 11 Gaussian window).

## Results

- As originally run, test MSE was 0.0022 for the UNet (30%-noise input), 0.0282 for the autoencoder, and 0.0292 for the VAE (clean input, decoded from a sampled latent). PSNR was 26.9, 16.3, and 16.1 dB, and single-window SSIM 0.985, 0.787, and 0.775. These PSNR values are means of per-image values, not the PSNR of the mean MSE that the paper in `paper/` reports (on clean input, 27.27 dB for the saved UNet, 15.49 for the autoencoder, and 15.47 for the VAE decoded from its mean).
- On the same clean input, the saved skip-free UNet scores 0.001874, 15.1 times lower than the autoencoder, so the original noisy evaluation did not favor it. Decoded from its mean latent, the VAE scores 0.0284, within 0.6% of the autoencoder.
- The skip-free UNet copies the tested inputs that have a dark background. In copy tests on the first 2,000 test images, which score each output against its own input, the saved model reproduces rotated and flipped digits with MSE 0.00262 and 0.00226 (0.00181 for ordinary digits), against the autoencoder's 0.06630 and 0.05459. Inverted digits, with a white background, defeat every model.
- The skip connections halve the error on clean input: 0.000910 with skips against 0.001821 without (means over three seeds; the ranges, 0.000881 to 0.000955 and 0.001704 to 0.001918, do not overlap). On 30%-noise input, they lower it by a quarter (0.001609 against 0.002154). The saved skip-free UNet's 0.001874 falls inside the retrained skip-free range.
- With the denoising objective unchanged, the narrowest layer's width can account for the gap between this UNet and the autoencoder. With a 2-value bottleneck, the skip-free UNet scores 0.0326 (0.0322 to 0.0328), near the autoencoder's 0.0282, and its seed-mean copy-test MSEs on the transformed inputs come within 8.1% of the autoencoder's (rotated digits: 0.06883 against 0.06630). With 16 values, it scores 0.0059. No UNet was trained without the denoising objective, and the 2-value UNet still differs from the autoencoder in encoder and decoder architecture and size, output activation, optimizer, and batch normalization.
- All three original training losses were still falling at epoch 20 (the UNet's went from 0.0127 to 0.0125 over the last epoch), and the follow-up runs' seed-mean training losses fell by 4.3% to 7.5% over the last ten epochs, so longer training could change the numbers.

![The first eight MNIST test digits in the top row; below them the UNet with skips, the skip-free UNet, the skip-free UNet with a 16-value and a 2-value bottleneck, and the autoencoder (the UNets at training seed 42)](hw8_experiments/unet_skip_study_20261111/figures/reconstructions_unet_variants.png)

By eye, for these first eight test digits at seed 42: with a 2-value bottleneck, the skip-free UNet blurs the digits and turns both 4s into 9s, as the autoencoder does; with 16 values or without a bottleneck, it keeps each digit's shape.

The submitted report describes the UNet's bottleneck as 4:1 compression; as counted above, it holds four times as many values as the input.

## Run it

`unet_skip_study.py` and `unet_study_figures.py` need the three saved models in `hw8_experiments/hw8_results_20260210_202355/models/`. The repository holds only the skip-free UNet's (`UNet_NoSkip.pt`). The autoencoder and VAE weights, 68 MB each, are attached to this repository's [release](https://github.com/ryanjosephkamp/generative-ai-studies/releases); download both into that folder and check their SHA-256:

| File | Size (bytes) | SHA-256 |
|---|---|---|
| `AutoEncoder.pt` | 67,951,339 | `f76abdd9f29f3372112b1e4ff3a960177ff4fefea4f51f25610b2b6e91837d6d` |
| `VAE.pt` | 67,981,677 | `70171cf66eeff135b383aff1b726f11b213b26debeb3894176a224274aa193f9` |

The follow-up run recorded the same hashes in `hw8_experiments/unet_skip_study_20261111/units/reference/result.json`. Without the two files, both scripts stop at the start. Only the smoke run, the first `unet_skip_study.py` command below, works without them: it runs the pipeline on a few synthetic images on a CPU and skips scoring the saved models.

```bash
pip install -r requirements.txt
cd hw8_scripts/hw8_implementation
python unet_skip_study.py --out SMOKE_DIR --device cpu --smoke
python unet_skip_study.py --out RESULTS_DIR --device cuda   # about 18 minutes on an NVIDIA A10
python unet_study_figures.py --results RESULTS_DIR
```

`unet_skip_study.py` downloads the MNIST files from the Hugging Face Hub at a pinned revision and checks their hashes. Run again with the same `--out` folder, it resumes where it stopped. Give each new run its own folder: a rerun of a finished folder skips every unit but rewrites the summaries, `env.json`, and `DONE.json`, whose recorded time then covers only that start. The follow-up run's outputs are in `hw8_experiments/unet_skip_study_20261111/`: summaries, per-seed results and training logs, trained weights, and figures.

The original run used `kamp_hw8_colab.ipynb` (20 epochs, seed 42) in Google Colab. Its training logs, results table, two of its figures, and the skip-free UNet's weights are in `hw8_experiments/hw8_results_20260210_202355/`.

The course site shows the chapter's four figures in its own type and colors, in light and dark versions, from `figures/site/`. `figures/site/make_site_figures.py` recomposes the three digit grids from their exact tiles and checks each written file two ways: every tile against the original figure, pixel for pixel, and the original figure drawn again, pixel for pixel, from the site version's tiles by `unet_study_figures.py`'s own `image_rows`. The latent-space scatter is kept as drawn, since its codes were not saved. `figures/site/manifest.json` records each figure's source, data, and check. It also needs fontTools and brotli.

## Credits

The models follow chapters 3 and 4 of *Hands-On Generative AI with Transformers and Diffusion Models* by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker (O'Reilly). Copyright 2025 Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, 978-1-098-14924-6.

## License

The code and the two released weight files are under the MIT License.

The 12 UNets trained in the November 11, 2026 follow-up runs (`hw8_experiments/unet_skip_study_20261111/units/*/model.pt`) are under the MIT License as well.

## Known issues

Known issues for this study are listed in the repository's [`KNOWN-ISSUES.md`](../KNOWN-ISSUES.md#iii-autoencoder-vae-and-a-unet-without-skip-connections-on-mnist).
