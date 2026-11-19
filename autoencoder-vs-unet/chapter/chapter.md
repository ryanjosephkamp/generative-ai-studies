# *Skip the skips*: what really separates a small UNet from an autoencoder

*Coursework for CS 6078 Generative AI, Spring 2026; Revised November 2026.*

An autoencoder squeezes an image through a narrow code and rebuilds it. A UNet is a network that takes an image in and puts an image out, usually with shortcuts, called skip connections, from early layers to late ones. The assignment was to remove the skip connections from a small UNet and describe how it then differs from an autoencoder. Without its skips, the UNet rebuilt clean MNIST digits with 15.1 times lower error than the autoencoder. This chapter asks why, and finds that one layer's width can account for the gap.

## The three models

Two models squeeze each 32×32 digit through 2 numbers: a convolutional autoencoder and a variational autoencoder (VAE). The UNet is a small network, 54.9 times smaller than the autoencoder by parameter count, trained to remove noise. With its skips removed, its narrowest layer is 64 maps of 8×8, which is 4,096 values. The image has 1,024 pixels, so this layer is **four times wider than the image**. It's an expansion, not a compression, and the original write-up's "4:1 compression" was wrong.

<!-- [[figure (pop-out): reconstructions_saved_models.png from hw8_experiments/unet_skip_study_20261111/figures/. Original digits, the autoencoder, the VAE from its mean, the skip-free UNet on clean input, the 30%-noise input, and the UNet on that input. Suggested: tap to enlarge.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/reconstructions_saved_models.dark.webp"><img src="../figures/site/reconstructions_saved_models.light.webp" alt="Grid of white handwritten digits on black, six labeled rows by eight columns: 7, 2, 1, 0, 4, 1, 4, 9. The autoencoder and VAE rows are soft and blurry, their 4s look like 9s, and the VAE&#x27;s 2 looks like a 5; both skip-free UNet rows are sharp and close to the originals, even from the speckled noisy row." loading="lazy"></picture>

*Plate 1.* Original test digits, the autoencoder, the VAE from its mean, the saved skip-free UNet on clean input, the 30%-noise input, and the UNet on that input.

<!-- /github -->

## The same inputs for every model

As originally reported, the UNet scored 0.002193 on images with 30% noise, against 0.0282 and 0.0292 for the autoencoder and VAE on clean images. Those are different inputs, so every saved model was scored again on the same inputs, over all 10,000 test images.

**On clean digits, the UNet's error is 15.1 times lower than the autoencoder's.** The test mean squared error (MSE) is 0.001874 for the UNet, 0.028227 for the autoencoder, and 0.028389 for the VAE decoded from its mean. The UNet does slightly better on clean input than on a fixed 30%-noise input (0.002194), so the original noisy evaluation did not favor it. Scoring the autoencoders on 30%-noise input is not a matched task, since they were never trained to denoise: their error rises by 61% and 103%. Only clean input gives every model the kind of input it was trained on.

**The autoencoder loses some digit identity, and the UNet keeps it.** A nearest-neighbor classifier fitted on raw training digits labels 97.4% of real test digits correctly, 82.0% of the autoencoder's outputs, 83.9% of the VAE's (decoded from its mean; 82.8% with a sampled latent), and 97.1% of the UNet's, all on clean input. Of the autoencoder's outputs for true 4s, 64% read as 9s. The classifier was not fitted on blurred digits, so blur alone may account for part of the drop; the 4-to-9 confusion looks too large for that, though no blur-only control was run. These classifier numbers come from a re-evaluation that is not in the repository and were not computed for the retrained models.

## The middle layer copies

<!-- [[table (pop-out, sortable): Table III of the paper, the copy tests: each model's output against its own input for ordinary digits, rotated digits, flipped digits, shifted digits, random rectangles, and inverted digits. Suggested: highlight the autoencoder and the skip-free UNet columns.]] -->
<!-- github -->

**Table III.** Copy tests: MSE between each model's output and its own input, with no noise, for the first 2,000 test digits (as they are and transformed) and 2,000 images of random rectangles. The UNet variants are means over three seeds.

<table><thead><tr><th>Input</th><th>Autoencoder</th><th>VAE</th><th>Saved UNet</th><th>With skips</th><th>Skip-free</th><th>16-value</th><th>2-value</th></tr></thead><tbody><tr><td>Test digits</td><td>0.02876</td><td>0.02863</td><td>0.00181</td><td>0.00087</td><td>0.00177</td><td>0.00593</td><td>0.03215</td></tr><tr><td>Rotated 90°</td><td>0.06630</td><td>0.06620</td><td>0.00262</td><td>0.00104</td><td>0.00253</td><td>0.02375</td><td>0.06883</td></tr><tr><td>Flipped left–right</td><td>0.05459</td><td>0.05169</td><td>0.00226</td><td>0.00097</td><td>0.00222</td><td>0.01638</td><td>0.05018</td></tr><tr><td>Shifted 6 pixels</td><td>0.08427</td><td>0.10338</td><td>0.00884</td><td>0.00371</td><td>0.00892</td><td>0.05487</td><td>0.08689</td></tr><tr><td>Random rectangles</td><td>0.09937</td><td>0.10603</td><td>0.01342</td><td>0.00699</td><td>0.01394</td><td>0.05372</td><td>0.09480</td></tr><tr><td>Inverted (1−<i>x</i>)</td><td>0.7474</td><td>0.6969</td><td>0.3674</td><td>0.2640</td><td>0.4810</td><td>0.8033</td><td>0.7462</td></tr></tbody></table>

<!-- /github -->

Feed the skip-free UNet a rotated, flipped, or shifted digit, or a few random rectangles, and it copies it. The saved UNet reproduces rotated and flipped digits almost as well as ordinary ones (error 0.00262 and 0.00226 against 0.00181). It reproduces shifted digits and random rectangles with errors of 0.00884 and 0.01342, under half of the autoencoder's error on ordinary digits (0.02876). The autoencoder's errors on those four inputs are 0.05459 to 0.09937, well above its 0.02876 on ordinary digits. Only inverted digits, black strokes on white, defeat the UNet (0.3674), as they defeat every model here. At least 94% of the input's pixel variance can be recovered by a linear map from the UNet's middle values, against 4.5% from the autoencoder's two code values (the autoencoder's own decoder recovers far more from them; both numbers come from a re-evaluation that is not in the repository). So removing the skips left a path wider than the image. The skip-free UNet is an overcomplete denoising network that copies dark-background inputs, not an autoencoder in the compression sense.

## Skip connections and bottleneck size

To test what matters, four UNet variants were trained, three seeds each: with skips, without, and without skips but squeezed through 16 values or through 2 values. Within a seed, the variants see the same batches and noise and start from the same convolution weights. With three runs per variant, the spread over seeds is a range, not a confidence interval.

<!-- [[figure (pop-out): reconstructions_unet_variants.png. The first eight test digits through the autoencoder and the four UNet variants at seed 42. By eye, the 2-value UNet turns both 4s into 9s, as the autoencoder does.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/reconstructions_unet_variants.dark.webp"><img src="../figures/site/reconstructions_unet_variants.light.webp" alt="Grid of white handwritten digits on black, six labeled rows by eight columns. The top four rows are sharp and nearly identical to one another; the bottom two are soft, smeared, and closely alike, with the final 9 reduced to a dim blur in both." loading="lazy"></picture>

*Plate 2.* The first eight test digits (top row) through the four UNet variants (seed 42) and the autoencoder. By eye, the 2-value UNet turns both 4s into 9s, as the autoencoder does.

*Plate 3, live:* [Each seed with and without its skips](https://ryanjosephkamp.github.io/generative-ai-studies/autoencoder-vs-unet/#plate-3), a live plate on the book's site.

<!-- /github -->

**The skips halve the clean error.** With skips, the clean test MSE is 0.000910; without them, it's 0.001821. At every matched seed, the skip-free model is worse by a factor of 1.93 to 2.06, and the seed ranges do not overlap. On 30%-noise input, the skips lower the error by 25%. Caveats: PSNR and the single-window SSIM agree, but by the standard SSIM, the skip-free UNet scores higher at 2 of the three seeds, so the claim is that the skips halve the MSE, not that they are better by every measure. Why they help was not measured. Preserved fine detail is a plausible reading. The saved UNet from the original run lands inside the retrained skip-free range, so its clean error replicates.

**Narrowing the middle layer to 2 values stops the copying.** Within the skip-free UNet, going from 4,096 values to 16 raises the clean MSE from 0.001821 to 0.005895, a factor of 3.24, and going to 2 values raises it a further 5.52 times, to 0.032558. The squeeze adds two linear layers, and no 4,096-value model with them was trained, so only the step from 16 values to 2 changes the width alone. The copy errors on the dark-background inputs move the same way, and by eye, the 2-value UNet turns both 4s among the first eight test digits into 9s, as the autoencoder does. The 2-value UNet lands near the autoencoder: its clean error is 15% higher. Near is not equal. It decodes through 166,785 parameters after the 2-value layer, against 5,952,001 in the autoencoder's decoder, trains to denoise, and uses Adam without batch normalization. The controlled evidence is the comparison inside the UNet family.

<!-- [[figure (pop-out): generator_unet_variants.png. Eight samples per model from the course's five-step generator, started from the same noise (one seed). Describe by eye only. The 2-value model gives blurred average digits that look alike, the 16-value model the most readable digits, and the models with and without skips tangles of strokes with some digit-like shapes. No metric was computed.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/generator_unet_variants.dark.webp"><img src="../figures/site/generator_unet_variants.light.webp" alt="Grid of generated digit-like images, five labeled rows by eight columns. The top three rows are thin, tangled scribbles, many not clearly digits, alike column by column; the 16-value row has smooth strokes that read as digits such as 4, 5, 6, 8, and 2; the 2-value row has blurry, rounded 8- or 9-like shapes, with 1-like strokes in two columns." loading="lazy"></picture>

*Plate 4.* Samples from the course's five-step generator, started from the same uniform noise, for the saved skip-free UNet and the four variants (seed 42). Described by eye only; no metric was computed.

<!-- /github -->

<!-- [[demo: a slider for the bottleneck width that snaps to the three widths the study ran (2, 16, and 4,096 values) and shows the clean test MSE and the copy-test errors for that width, plus the autoencoder as a reference. At 4,096 values show the retrained skip-free UNet's seed means. Show only the measured values from summary.csv. Do not interpolate between the widths, and label any other width "not run".]] -->
<!-- github -->

*Plate 5, live:* [The narrowest layer, drawn to scale](https://ryanjosephkamp.github.io/generative-ai-studies/autoencoder-vs-unet/#plate-5), a live plate on the book's site.

<!-- /github -->

## The VAE and its latent space

Decoded from its mean, the VAE's clean error is 0.6% above the autoencoder's, one run each, so whether that's a real cost is not known. The originally reported 3.5% came 84% from sampling the latent at test time. Over training, the VAE's Kullback–Leibler term rose from 4.15 to 5.43 per image as its summed reconstruction term fell from 46.6 to 29.6. Its codes are more compact than the autoencoder's, spanning −4.2 to 3.1 and −3.7 to 3.5 on the two dimensions against −6.2 to 9.6 and −8.7 to 8.1, but not much better separated: 10-nearest-neighbor accuracy is 83.9% against 82.7%, and by eye, 4 and 9 overlap in both. These latent numbers come from a re-evaluation that is not in the repository.

<!-- [[figure (pop-out): latent_space_comparison.png from hw8_experiments/hw8_results_20260210_202355/figures/. The 2-value codes of the test images for the autoencoder and the VAE (means), colored by digit.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/latent_space_comparison.dark.webp"><img src="../figures/site/latent_space_comparison.light.webp" alt="Two scatter plots of Dimension 2 against Dimension 1, small dots in ten colors with a Digit legend. The left panel&#x27;s axes span a much wider range, with dense, overlapping blobs and long sparse tails; on the right, several clusters stretch into horizontal bands and the orange 1s sit apart at the right edge. Purple 4s and cyan 9s overlap in both." loading="lazy"></picture>

*Plate 6.* The 2-value codes of the test images for the autoencoder and the VAE (means), colored by digit.

<!-- /github -->

## What to take from it

- The skips halve this UNet's clean-input error on MNIST and cut its 30%-noise error by 25%.
- Without them, the UNet still has a middle layer four times the size of the image and copies the tested dark-background inputs, and its error on the same clean digits is 15.1 times lower than the 2-value autoencoder's.
- With a 2-value linear bottleneck, the same UNet lands near the autoencoder, and its seed-mean copy errors on transformed inputs come within 8.1% of the autoencoder's. With the denoising objective unchanged, the width of the narrowest layer can account for the gap; no UNet was trained without denoising.
- The VAE decoded from its mean reconstructs clean digits about as well as the autoencoder.

Limits: three seeds for the UNet variants and one run each for the autoencoder and VAE; a different objective, optimizer, encoder and decoder architecture and size, output activation, and use of batch normalization across the two families; no sampling from the prior or interpolation run for the autoencoder or VAE; MNIST as the only training data; and training that had not converged at epoch 20. Nothing here says anything about complex images.
