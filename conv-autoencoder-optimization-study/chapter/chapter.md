# *Squeezing digits*: what changes a convolutional autoencoder

*Coursework for CS 6078 Generative AI, Spring 2026; Revised November 2026.*

An autoencoder is a network that squeezes an image into a short list of numbers and then tries to rebuild the image from that list. How well the rebuilt digit matches the original shows you how much the short list kept. This chapter asks which choices matter for that squeeze on handwritten MNIST digits: how many images to process at once, how long to train, how short the list is, and a handful of design choices. The answer comes with a warning about evidence. Every changed setting ran once, so the study measures its own noise first, with seven runs that repeat the same settings, and compares the other Experiment 3 runs with them.

## The model and the score

The encoder shrinks the image four times, from 28 pixels across to 1, with 128, 256, 512, and 1,024 channels, and a linear layer turns the result into 16 numbers. The decoder builds the image back up from those numbers. Two versions of the model appear. Experiments 1 and 2 use the course model (17.2 million parameters; its output passes through batch normalization and ReLU) on a CPU. Experiment 3 uses a configurable version (22.2 million; a linear output unless a sigmoid is added) on a GPU. Results are compared only between runs of the same model.

The score is the mean squared error (MSE) between each test image and its reconstruction, averaged over all 10,000 MNIST test images. Lower is better. All runs in the three experiments use AdamW, starting at a learning rate of 1e-4. There's no validation set, so the test set both scores the runs and picks out the best one, and nothing was seeded.

<!-- [[figure (pop-out): exp1_reconstructions.png and exp2_reconstructions.png from results/figures/. The first eight test images and what the model rebuilt at each batch size and after each epoch. Suggested: tap to enlarge. These need the saved models to redraw, so they appear as the committed images only.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/exp1_reconstructions.dark.webp"><img src="../figures/site/exp1_reconstructions.light.webp" alt="Grid of handwritten digits, four rows labeled original, batch 64, batch 128, and batch 256, and eight columns: 7, 2, 1, 0, 4, 1, 4, and 9. Every rebuilt digit is still readable but softer than the original, with faint gray speckle around it; the 9 and the second 4 are the most smeared, and the batch 256 row is the grainiest." loading="lazy"></picture>

*Plate 1.* The first eight test images (top row) and what the Experiment 1 model rebuilt from each at every batch size.

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/exp2_reconstructions.dark.webp"><img src="../figures/site/exp2_reconstructions.light.webp" alt="Grid of handwritten digits, four rows labeled original, epoch 1, epoch 2, and epoch 3, and eight columns: 7, 2, 1, 0, 4, 1, 4, and 9. From epoch 1 to epoch 3, the rebuilt digits get a little crisper and the gray speckle around them fades, though the 9 stays smudged in every row." loading="lazy"></picture>

*Plate 2.* The first eight test images (top row) and what the Experiment 2 model rebuilt from each after every epoch.

<!-- /github -->

## Experiment 1: batch size

<!-- [[figure (pop-out): exp1_batch_size.png. Test MSE, training loss over the last 100 batches, CPU time, and updates per batch size. Suggested: hover for the exact values from the results file.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/exp1_batch_size.dark.svg"><img src="../figures/site/exp1_batch_size.light.svg" alt="Four bar charts in a two-by-two grid, each with bars for batch sizes 64, 128, and 256. Test MSE (0.0128, 0.0148, 0.0199) and training loss (0.0146, 0.0165, 0.0241) rise with batch size, CPU time falls slightly (629, 621, 593 s), and parameter updates about halve at each step (938, 469, 235)." loading="lazy"></picture>

*Plate 3.* Experiment 1: test MSE, training loss over the last 100 batches, training time on the CPU, and updates per batch size.

*Plate 4, live:* [The same batches, counted two ways](https://ryanjosephkamp.github.io/generative-ai-studies/conv-autoencoder-optimization-study/#plate-4), a live plate on the book's site.

<!-- /github -->

**Smaller batches gave a lower test MSE after one epoch, at almost the same CPU time.** The test MSE was 0.0128 at batch size 64, 0.0148 at 128 (15.7% higher), and 0.0199 at 256 (56.2% higher). The epoch took 629, 621, and 593 seconds, so batch size 256 saved only 5.8% of the time. About 9.9 to 10.5 milliseconds went into each image at every size.

Caveats that go with this result:

- **Fewer updates.** The learning rate and the single epoch were fixed, so batch size 256 made 235 updates against 938, about a quarter as many. The experiment cannot show how much of the gap is batch size and how much is fewer updates. Batch size also changes the model's batch normalization, which follows every convolution: in training, each of those layers normalizes with the statistics of the current batch.
- **One repeated pair.** Batch size 64 after one epoch ran twice, once here and once as Experiment 2's first epoch. The two differ by 0.0003 (2.3%), less than either gap, but one pair is a thin measure of run-to-run spread.
- **A CPU.** The time saving is for this CPU. It does not show that larger batches are faster in general.

## Experiment 2: three epochs

<!-- [[figure (pop-out): exp2_epochs.png. Per-batch training loss over three epochs, and the test MSE and last-100-batch training loss after each epoch. Suggested: hover for values.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/exp2_epochs.dark.svg"><img src="../figures/site/exp2_epochs.light.svg" alt="Two line charts. Left: the thin per-batch trace starts above 0.40 and its thick moving average below 0.10; both fall steeply over the first few hundred batches, then slowly to just above 0.01, crossing two dashed vertical lines. Right: two falling lines over epochs 1 to 3, blue squares above orange circles labeled 0.0125, 0.0103, and 0.0093." loading="lazy"></picture>

*Plate 5.* Experiment 2: training loss per batch over three epochs (left, log scale) and the test MSE and last-100-batch training loss after each epoch (right).

<!-- /github -->

**More epochs lowered the test MSE, with shrinking gains.** It was 0.0125, 0.0103, and 0.0093 after epochs 1, 2, and 3: a fall of 17.3% and then 9.8%, 25.4% in all. Each epoch took about 9.9 to 10.5 minutes on the CPU.

**Nothing here suggests overfitting, and the evidence is the test MSE.** It fell at every epoch. The gap between training and test loss is not good evidence either way. Measured over the last 100 batches of each epoch, the training loss exceeded the test MSE by 0.0020, 0.0015, and 0.0015, and training above test is the opposite of an overfitting gap. The epoch-mean version (an excess of 0.0114, 0.0024, and 0.0017) narrows mostly because epoch 1's mean includes the start of training, when the first batch's loss was 0.44; the smaller narrowing after epoch 2 follows the slower fall of the loss within each epoch. This is one run of three epochs.

## Experiment 3: sixteen one-epoch runs

<!-- [[table (pop-out, sortable): Table III of the paper, all sixteen runs: parameters, training loss, test MSE, time, the test MSE against the replicate mean, and the Holm-adjusted p-value for the nine changed runs. Suggested: a filter that highlights the replicates.]] -->
<!-- github -->

**Table III.** Experiment 3: sixteen one-epoch runs at batch size 64 on an A100 GPU. <sup>†</sup>One of the seven replicates (mean 0.0142). <sup>a</sup>Mean of the last 100 batch losses. “vs. mean” is the test MSE against the replicate mean. Holm *p* is for the 9 changed runs, *t* test on 6 degrees of freedom. Times include the periodic test passes.

<table><thead><tr><th>Run</th><th>Parameters (M)</th><th>Train loss<sup>a</sup></th><th>Test MSE</th><th>Time (s)</th><th>vs. mean</th><th>Holm <i>p</i></th></tr></thead><tbody><tr><td>Latent size 2</td><td>22.2</td><td>0.0454</td><td>0.0444</td><td>123</td><td>+212.8%</td><td>&lt;0.0001</td></tr><tr><td>Latent size 8</td><td>22.2</td><td>0.0230</td><td>0.0214</td><td>121</td><td>+50.7%</td><td>&lt;0.0001</td></tr><tr><td>Latent size 16<sup>†</sup></td><td>22.2</td><td>0.0155</td><td>0.0141</td><td>120</td><td>−0.8%</td><td></td></tr><tr><td>Linear output<sup>†</sup></td><td>22.2</td><td>0.0157</td><td>0.0142</td><td>121</td><td>+0.0%</td><td></td></tr><tr><td>Sigmoid output</td><td>22.2</td><td>0.0109</td><td>0.0093</td><td>122</td><td>−34.5%</td><td>&lt;0.0001</td></tr><tr><td>Constant rate<sup>†</sup></td><td>22.2</td><td>0.0158</td><td>0.0143</td><td>122</td><td>+0.6%</td><td></td></tr><tr><td>Step schedule</td><td>22.2</td><td>0.0168</td><td>0.0153</td><td>121</td><td>+7.9%</td><td>0.018</td></tr><tr><td>Exponential schedule</td><td>22.2</td><td>0.0236</td><td>0.0224</td><td>121</td><td>+57.7%</td><td>&lt;0.0001</td></tr><tr><td>Cosine schedule</td><td>22.2</td><td>0.0167</td><td>0.0153</td><td>122</td><td>+8.1%</td><td>0.018</td></tr><tr><td>Linear schedule</td><td>22.2</td><td>0.0158</td><td>0.0142</td><td>123</td><td>+0.1%</td><td>0.970</td></tr><tr><td>Shallow model</td><td>5.5</td><td>0.0180</td><td>0.0169</td><td>120</td><td>+18.9%</td><td>0.0003</td></tr><tr><td>Standard model<sup>†</sup></td><td>22.2</td><td>0.0158</td><td>0.0147</td><td>121</td><td>+3.6%</td><td></td></tr><tr><td>Wide decoder</td><td>38.9</td><td>0.0148</td><td>0.0163</td><td>126</td><td>+14.9%</td><td>0.0010</td></tr><tr><td>Evaluate every 50<sup>†</sup></td><td>22.2</td><td>0.0155</td><td>0.0141</td><td>178</td><td>−0.3%</td><td></td></tr><tr><td>Evaluate every 100<sup>†</sup></td><td>22.2</td><td>0.0156</td><td>0.0140</td><td>122</td><td>−1.0%</td><td></td></tr><tr><td>Evaluate every 200<sup>†</sup></td><td>22.2</td><td>0.0154</td><td>0.0139</td><td>92</td><td>−2.1%</td><td></td></tr></tbody></table>

<!-- /github -->

<!-- [[figure (pop-out): exp3_runs.png. Test MSE and run time for all sixteen runs, replicates in gray and their range shaded. Suggested: tap a bar to read the exact value from the results file.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/exp3_runs.dark.svg"><img src="../figures/site/exp3_runs.light.svg" alt="Two horizontal bar charts side by side, sharing sixteen rows in five labeled groups. Most test MSE bars end near the 0.0142 mean line, but latent size 2 (0.0444), latent size 8 (0.0214), and the exponential schedule (0.0224) run well past it, and sigmoid output (0.0093) stops short. Run times are 120 to 126 s except 178 and 92." loading="lazy"></picture>

*Plate 6.* Experiment 3: test MSE and run time for all sixteen runs. Replicates are gray, the shaded band is their range, and the line is their mean.

<!-- /github -->

**The yardstick.** Seven runs share every training setting: the four runs labeled latent size 16, linear output, constant rate, and standard model, which have the same configuration, and the three evaluation-interval runs (a test pass doesn't change training). Their test MSE has a mean of 0.0142 and spans 0.0139 to 0.0147. A changed run is called outside the replicate range when it lands outside it; by chance alone, a run with no real effect would do that about one time in four, so the t test below measures how far out it is. The 9 changed runs are each tested with a t statistic on 6 degrees of freedom, adjusted for 9 comparisons. That test assumes the replicates' spread is the run-to-run spread. The script shuffles the data once when it loads it, so if the unsaved notebook that made these runs did the same, all runs saw the same batches in the same order, and the true spread is probably larger. Every test-MSE percentage below is against the replicate mean unless another baseline is named.

**A sigmoid on the output gave the largest improvement.** The test MSE was 0.0093 against 0.0142 for the same model with a linear output, 34.5% lower and the lowest of the sixteen runs. The difference is 6.0 times the replicate range. A likely reason, which was not tested: pixels lie between 0 and 1 and most are background, a sigmoid output cannot leave that range, and a linear output has to learn it. The comparison is a sigmoid against a linear output, not against ReLU.

**Latent size matters a lot.** The test MSE was 0.0444 at 2 dimensions, 0.0214 at 8, and 0.0141 at 16. The 2-dimensional run's error is 3.15 times the 16-dimensional run's, and the 8-dimensional run's is 1.52 times. These codes hold 392, 98, and 49 times fewer numbers than the 784 pixels. In the 2-dimensional codes of the test images (the run's own figure), the digits 0, 1, and 7 form mostly separate clusters and 6 a tight one whose edges mix with 0 and 2, while 4 and 9, and 3, 5, and 8, overlap. That reading is from the figure, not a measurement.

<!-- [[figure (pop-out): idea1_2d_latent_space_visualization.png from results/exp3_20260123_175305/hw4_exp3_figs/. The 2-dimensional codes of the test set colored by digit. This is the run's own figure and cannot be redrawn.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/idea1_2d_latent_space_visualization.dark.webp"><img src="../figures/site/idea1_2d_latent_space_visualization.light.webp" alt="Dense scatter of small dots on two latent axes, with a color bar for digits 0 to 9. The 0s form a broad cloud at the top, the 1s a band along the bottom, and the 7s a cloud at the lower left; the other digits overlap heavily in the middle, with the 6s in a tight knot just above center and the 3s and 8s spreading to the right." loading="lazy"></picture>

*Plate 7.* The 2-number codes of the test images from the run with a 2-number code, one point per image, colored by digit. This is the run's own figure.

<!-- /github -->

**No learning-rate schedule lowered the test MSE below the replicate range in one epoch.** The linear schedule ended at 0.0142, inside the replicate range and level with the constant rate (0.0143). Step and cosine decay reached 0.0153 and 0.0153, 7.9% and 8.1% higher than the replicate mean and just outside the range. Exponential decay reached 0.0224, 57.7% higher. These are end-of-epoch values: at batch 900, step and cosine sat among the three constant-rate runs whose training-curve figures show a test pass there, and the linear schedule sat below all three (read from the figures, not measured), so how these three rank against the constant rate depends on when the runs are scored.

A likely reason exponential decay did so badly, which was not tested: the rate is multiplied by 0.99 after every batch, so the sum of its rates over the epoch equals about 100 batches at the constant rate, about a tenth of the constant run's 938, and 90% of it is spent by batch 230. Every schedule starts at the constant rate and only decays, so each has a smaller sum of learning rates than the constant run (46.8% for step, 50.1% for cosine, and 55.0% for linear). In a one-epoch run that hasn't converged, equal or worse results are what a smaller sum would predict. The experiment cannot test whether a schedule helps convergence over a longer run.

<!-- [[demo (exploration): the learning rate against the batch number for each of the four schedules, drawn from the schedule settings (step halving every 234 batches, a factor of 0.99 for exponential, cosine to 0, linear to 0.1 times the start). Add a cumulative curve of the rate each update used, to show the summed rate. Label it an exploration: it plots the schedule settings. No per-batch logs from the run are in the repository, but its own figures (idea3_training_curves_scheduler-*.png in results/exp3_20260123_175305/hw4_exp3_figs/) show the rate recorded after each update, the training loss, and the test loss every 100 batches, and can sit beside the demo as images.]] -->
<!-- github -->

*Plate 8, live:* [Four schedules, drawn down](https://ryanjosephkamp.github.io/generative-ai-studies/conv-autoencoder-optimization-study/#plate-8), a live plate on the book's site.

<!-- /github -->

**The shallow model and the wide decoder both did worse than the replicates.** The shallow model (5.5 million parameters) reached 0.0169, 18.9% higher than the replicate mean, and the wide-decoder model (38.9 million) 0.0163, 14.9% higher. Both are outside the replicate range, from one run each. The wide-decoder model keeps the standard encoder and doubles the widths of the decoder's four transposed convolutions, and the shallow model also changes its decoder, so these runs show nothing about network depth. The wide decoder is also the only run whose test loss (0.0163) exceeded its training loss (0.0148); the cause was not examined. Its penalty did not show up in the wider model of the second implementation below, which widens the encoder too, so it's this run's result and may not be a general one.

**The evaluation interval changed the run time.** A test pass every 50, 100, or 200 batches gave a test MSE of 0.0141, 0.0140, and 0.0139, all replicates, in 178, 122, and 92 seconds. By a line fitted to the three times, one test pass costs about 6.2 seconds, so evaluating every 50 batches took 94.2% longer than every 200. If a test pass costs about the same in every model, about 55.6 seconds of each ordinary run is its nine test passes, so Experiment 3's times mix training and evaluation and show little about the architectures.

## A second implementation

A smaller model trained in a separate notebook (1.38 million parameters, Adam at 1e-3, different schedule settings) shows the same main directions: larger batches higher, the sigmoid lower, a 2-dimensional latent higher and a 16-dimensional one lower than its baseline's 8, and exponential decay the worst schedule. Its replicate noise is larger, though (4.6% of the mean, against 1.8% above). After adjusting for 11 comparisons, only the two latent sizes have an adjusted p below 0.05, and the wide decoder's penalty does not appear in its wider model, which widens the encoder too. This is agreement in direction between different models, not a replication. Its numbers come from saved models and a notebook that aren't in this repository.

## What to take from it

- In one epoch, the sigmoid output helped most, and a 2-dimensional latent and the per-batch exponential schedule hurt most.
- Smaller batches and more epochs gave lower test MSE at this learning rate, and the batch-size gap is mixed up with the number of updates.
- No schedule lowered the test MSE below the replicate range in one epoch: step and cosine decay ended just above the replicate range, and the linear schedule ended level with the constant rate. The evaluation interval changed the run time; a test pass doesn't change training, so its runs served as replicates.
- These are single runs of each changed setting, on two models, one epoch each in Experiment 3, scored on the test set, and the replicates' spread may understate run-to-run noise. Effects at convergence may differ, and no seed was set, so a rerun would not give the same numbers.
