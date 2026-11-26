# *Chasing noise*: ten extra epochs of a butterfly diffusion model

*Coursework for CS 6078 Generative AI, Spring 2026; Revised November 2026.*

A diffusion model learns to make images by learning to remove noise. In training, it sees a photo with a known amount of random noise added and predicts that noise; to generate, it starts from pure noise and removes a little at a time, a thousand times over. The assignment started from such a model, already trained for 50 epochs on small butterfly photos, and asked whether training it further makes it better. The short answer from this run: after the first epoch, neither the loss nor the image statistics changed detectably with the number of epochs. The models differ in color, but in no detectable order, and most of what looked like change in the loss is consistent with the noise of the measurement. Nothing here measures image quality.

## What was run

The model is a UNet with 63,151,235 parameters that works on 64×64 color images. The data are 1,000 butterfly photographs from the Smithsonian's National Museum of Natural History, in `huggan/smithsonian_butterflies_subset` on the Hugging Face Hub. That subset's card states no license; the dataset it was cut from, `ceyda/smithsonian_butterflies`, lists its images as public domain (CC0).

Ten runs each loaded the same 50-epoch checkpoint, which isn't in the repository, and trained one to ten more epochs, so run 1 ends at epoch 51 and run 10 at epoch 60. Each run is a fresh restart with a new optimizer, so the "epoch 56" and "epoch 57" models come from two different runs, not from two points on one path. There was one run per length and no fixed seed.

After training, each model generated four images with each of the notebook's versions of three course scripts, GA7E, GA7G, and GA7H. All three run the same 1,000-step sampler; GA7G and GA7H also save pictures along the way.

## The loss that was recorded

The number the notebook saved for each epoch is the average loss over that epoch's 63 batches, measured during training while the weights were changing, on the training images. For each image, the code draws one random timestep (that is, one random amount of noise) and one random noise pattern. That detail, it turns out, is where most of the loss's noise comes from (measured on stand-in images, below).

<!-- [[table (pop-out, sortable): Table I of the paper, every epoch's loss by run and total epochs, with each run's first epoch in bold. Suggested: highlight the first-epoch column.]] -->
<!-- github -->

**Table I.** Recorded training loss of every epoch, by run and total epochs. Run *k* restarts from the 50-epoch checkpoint and trains *k* epochs; its first epoch (bold) is always epoch 51. Each value is the mean of the epoch's 63 batch losses during training; Mean is the run's mean over all its epochs. Values are rounded to four decimals; the summaries in the text use the unrounded values.

<table><thead><tr><th>Run</th><th>51</th><th>52</th><th>53</th><th>54</th><th>55</th><th>56</th><th>57</th><th>58</th><th>59</th><th>60</th><th>Mean</th></tr></thead><tbody><tr><td>1</td><td><b>0.0174</b></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>0.0174</td></tr><tr><td>2</td><td><b>0.0141</b></td><td>0.0160</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>0.0150</td></tr><tr><td>3</td><td><b>0.0155</b></td><td>0.0142</td><td>0.0140</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>0.0146</td></tr><tr><td>4</td><td><b>0.0156</b></td><td>0.0141</td><td>0.0137</td><td>0.0150</td><td></td><td></td><td></td><td></td><td></td><td></td><td>0.0146</td></tr><tr><td>5</td><td><b>0.0159</b></td><td>0.0143</td><td>0.0142</td><td>0.0139</td><td>0.0139</td><td></td><td></td><td></td><td></td><td></td><td>0.0144</td></tr><tr><td>6</td><td><b>0.0160</b></td><td>0.0142</td><td>0.0155</td><td>0.0154</td><td>0.0139</td><td>0.0157</td><td></td><td></td><td></td><td></td><td>0.0151</td></tr><tr><td>7</td><td><b>0.0167</b></td><td>0.0136</td><td>0.0139</td><td>0.0144</td><td>0.0145</td><td>0.0144</td><td>0.0139</td><td></td><td></td><td></td><td>0.0145</td></tr><tr><td>8</td><td><b>0.0165</b></td><td>0.0144</td><td>0.0137</td><td>0.0163</td><td>0.0159</td><td>0.0148</td><td>0.0133</td><td>0.0141</td><td></td><td></td><td>0.0149</td></tr><tr><td>9</td><td><b>0.0160</b></td><td>0.0154</td><td>0.0157</td><td>0.0169</td><td>0.0165</td><td>0.0141</td><td>0.0142</td><td>0.0149</td><td>0.0141</td><td></td><td>0.0153</td></tr><tr><td>10</td><td><b>0.0166</b></td><td>0.0144</td><td>0.0153</td><td>0.0165</td><td>0.0160</td><td>0.0139</td><td>0.0140</td><td>0.0165</td><td>0.0155</td><td>0.0153</td><td>0.0154</td></tr></tbody></table>

<!-- /github -->

<!-- [[figure: loss_by_run.png from hw7_output/colab_results/hw7_results_20260208_185411/. The 55 losses against total epochs, first epochs in blue, later epochs joined by run, with a band at the later epochs' mean ± two SDs.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/loss_by_run.dark.svg"><img src="../figures/site/loss_by_run.light.svg" alt="Dot plot with total epochs 51 to 60 across and training loss up, over a wide shaded band (0.0129 to 0.0167). A column of blue dots at 51 reaches from mid-band to above its top; gray lines from them mostly drop at 52, then zigzag through smaller dots mostly within the band, one above it at 54, with fewer runs at each later epoch and one dot at 60." loading="lazy"></picture>

*Plate 1.* The 55 recorded losses against total epochs. Blue: the first epoch of each run, all started from the same weights. Gray lines join the epochs of one run. Shaded: the mean of the 45 later epochs ± two SDs.

<!-- /github -->

**In most runs, the first epoch is higher than the average of the rest of that run.** That happens in 8 of the 9 runs with more than one epoch, by 8.0% on average over the nine (a mean difference of 0.0011, 95% interval 0.0002 to 0.0021; sign test p = 0.039 and Wilcoxon signed-rank test p = 0.098, counting each run once). The pattern was found after looking at the data, so it's exploratory. The files cannot show why. Both readings involve the restart, a new optimizer at a learning rate ten times below the course script's: either the checkpoint's loss was at the higher level and the lower learning rate let it settle lower, or it was at the lower level and the fresh optimizer pushed it up for a while. Neither reading was tested: the per-batch losses were not saved, and the checkpoint's own loss on the training images was never measured.

**After the first epoch, there is no detectable trend.** Fit one straight line per run through its later epochs, and the slope is up in 4 of 8 runs and down in the rest. The average slope is −0.000002 per epoch. That is not proof that nothing changed: the 95% interval still allows a change of −10.9% to +10.6% between epoch 52 and epoch 60. Run 10, the only run to reach epoch 60, ended at 0.0153 after values between 0.01388 and 0.01662.

## Why the loss can't see small changes

Here's the clue. The ten first epochs all started from exactly the same weights with the same settings, yet their losses range from 0.0141 to 0.0174. That one range covers 80% of the spread of all 55 recorded losses.

To measure the noise directly, the same loss was computed six times on the frozen starting model, with nothing changing but the random draws. The training photos weren't on hand for this, so the run's own 120 generated butterflies stood in for them. That makes the absolute loss different from the training loss; only the relative spread can carry over, and only if the loss depends on the timestep in a similar way on the real photos.

<!-- [[table: Table II of the paper, the three noise estimates as a share of the mean loss: six seeds on the frozen model (6.8%) and the formula from the same per-image draws (5.6%), both on stand-in images, and the run's ten first epochs (5.6%).]] -->
<!-- github -->

**Table II.** Three estimates of the loss's measurement noise, as an SD in percent of the mean. The first two rows: the frozen checkpoint on stand-in images (the run's 120 samples). The last row: the run's first epochs on the training images, each including an epoch of training. The intervals are chi-square intervals for an SD; the formula assumes independent draws and has no interval.

<table><thead><tr><th>Estimate</th><th>SD (%)</th><th>95% interval</th></tr></thead><tbody><tr><td>Frozen checkpoint, 6 seeds</td><td>6.8</td><td>4.2 to 16.6</td></tr><tr><td>Formula, per-image draws</td><td>5.6</td><td>—</td></tr><tr><td>Run's 10 first epochs</td><td>5.6</td><td>3.9 to 10.2</td></tr></tbody></table>

<!-- /github -->

The estimates put the noise of one recorded loss at 5.6% and 6.8% of its value (one SD), or about ±0.0008 to ±0.0010 at this run's level; with only six seeds, the larger one's 95% interval runs from 4.2% to 16.6%. The later epochs wander by about that much (6.5%), which is about what the noise alone would give.

On the stand-in images, most of that noise comes from the random timesteps. The loss for an image with almost no noise added (timesteps 0 to 9) averages 0.2306, and for an image that is nearly all noise (700 to 999), it averages 0.0009, 256 times smaller. A thousand random draws of such a lopsided quantity give a noisy average. A fixed seed would only make the same noisy number come back. Seeing small changes would need a fixed evaluation of each saved model: the same images, timesteps spread evenly, several noise draws, and ideally images held out from training.

<!-- [[demo: a "draw the loss" button. Each press shows one of the six recorded frozen-model losses (0.019938, 0.020570, 0.017109, 0.019940, 0.020298, 0.018627) as a percentage above or below their own mean, beside the later epochs' losses shown the same way around theirs, to show that a model that never changes still gives a different number with each new set of random draws. Don't put the six on the training-loss axis: on stand-in images, their level differs. Show only recorded values; label the six as stand-in images.]] -->
<!-- github -->

*Plate 2, live:* [Draw the loss of a model that never changes](https://ryanjosephkamp.github.io/generative-ai-studies/diffusion-model-epoch-study/#plate-2), a live plate on the book's site.

<!-- /github -->

<!-- github -->

*Plate 3, live:* [Where the noise in one loss comes from, on stand-in images](https://ryanjosephkamp.github.io/generative-ai-studies/diffusion-model-epoch-study/#plate-3), a live plate on the book's site.

<!-- /github -->

## What the samples show

<!-- [[figure (pop-out): samples_grid.png from the same run folder. All 120 samples, one row per model from epoch 51 to 60, four from each script. Suggested: tap to enlarge.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/samples_grid.dark.webp"><img src="../figures/site/samples_grid.light.webp" alt="Grid of butterfly images, ten rows labeled 51 to 60 and twelve columns in three headed groups of four. Each shows one butterfly with spread wings on a pale background, some with smeared or ragged edges. Colors tend to repeat within a row: row 55 is mostly orange and brown, row 54 mostly blue, and pale blue and teal recur in row 58." loading="lazy"></picture>

*Plate 4.* All 120 final samples, one row per fine-tuned model (total epochs 51 to 60), with four images each from GA7E, GA7G, and GA7H, left to right. No seed was set; each image is a random draw from its model.

<!-- /github -->

By eye (one viewer, not a blinded comparison), every model draws recognizable butterflies with blurred wing patterns and a few broken shapes, and epoch 51 and epoch 60 look alike in quality. To the eye, what changes from row to row is mostly color.

The pixel statistics, which don't measure quality, show no detectable trend with epochs either. Of the twelve recorded series of image statistics (four statistics for each of three scripts), none trends detectably with epochs (Spearman p from 0.16 to 0.99). With only ten models, though, a trend would need a Spearman correlation beyond about ±0.63 to reach p < 0.05 (by the t approximation used here), so "not detectable" is all this can say. The original coursework report (not in the repository) read an improvement into dynamic range, from 0.8202 at epoch 51 to 0.9419 at epoch 60 for GA7E, but that compares four random images with four others, GA7H's changed only +0.56%, and GA7E's four images at epoch 51 alone vary with an SD of 0.0637.

**The models differ in color on average.** Measured per image, blue minus red differs between models far beyond chance (p = 5.0 × 10⁻¹⁰), and 40% of its variation lies between models, so most of it is still within them. Some models lean strongly one way: epoch 57 gives 0 of 12 images bluer than red, and epoch 59 gives 11 of 12; others are split. The differences have no detectable relation to epoch order (p = 0.58). A likely reading, not tested here, is that this code keeps no running average of the weights, so each run's last few updates set its colors.

<!-- [[table (pop-out): Table IV of the paper, each model's mean red, blue, brightness, blue minus red, and number of images bluer than red.]] -->
<!-- github -->

**Table IV.** Mean red, blue, and brightness of each model's 12 samples, and how many of them are bluer than red (mean blue above mean red).

<table><thead><tr><th>Epoch</th><th>Red</th><th>Blue</th><th>Brightness</th><th>Blue − red</th><th>Bluer than red</th></tr></thead><tbody><tr><td>51</td><td>0.546</td><td>0.650</td><td>0.614</td><td>+0.104</td><td>8 of 12</td></tr><tr><td>52</td><td>0.485</td><td>0.348</td><td>0.404</td><td>−0.137</td><td>5 of 12</td></tr><tr><td>53</td><td>0.474</td><td>0.351</td><td>0.485</td><td>−0.123</td><td>4 of 12</td></tr><tr><td>54</td><td>0.500</td><td>0.547</td><td>0.493</td><td>+0.047</td><td>10 of 12</td></tr><tr><td>55</td><td>0.580</td><td>0.279</td><td>0.424</td><td>−0.301</td><td>1 of 12</td></tr><tr><td>56</td><td>0.577</td><td>0.447</td><td>0.467</td><td>−0.130</td><td>3 of 12</td></tr><tr><td>57</td><td>0.655</td><td>0.352</td><td>0.538</td><td>−0.303</td><td>0 of 12</td></tr><tr><td>58</td><td>0.606</td><td>0.750</td><td>0.699</td><td>+0.144</td><td>8 of 12</td></tr><tr><td>59</td><td>0.529</td><td>0.660</td><td>0.623</td><td>+0.131</td><td>11 of 12</td></tr><tr><td>60</td><td>0.456</td><td>0.467</td><td>0.428</td><td>+0.011</td><td>8 of 12</td></tr></tbody></table>

<!-- /github -->

## Three scripts, one sampler

GA7E, GA7G, and GA7H run the same algorithm on the same model; the code shows it, and their image statistics show no detectable difference (Friedman p from 0.273 to 0.905). GA7E took 23.3 s for four images, GA7G 24.8 s, and GA7H 30.5 s on an A100. The extra time is most likely spent on the figures the last two save; it wasn't timed separately. Training cost 11.41 s per epoch, and the ten runs, sampling included, took 1,428.1 s.

## What this run can and can't say

- One run per length, no seed, and a loss measured during training on the training images. No held-out loss, so nothing here speaks to overfitting.
- The restarts tie extra epochs to a new optimizer and a lower learning rate.
- Four samples per model and script, described by simple pixel statistics. No FID, KID, or diversity measure was computed, so nothing here is a measured quality score.
- The noise measurement used generated images as stand-ins for the training photos.
- The fine-tuned models weren't kept, so the samples can't be redrawn.

These data support no "best" training length. To see whether ten more epochs help, save each model, score it with a fixed evaluation, and use a sample-quality metric.
