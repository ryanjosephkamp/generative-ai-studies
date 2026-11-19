# *Teaching an autoencoder to be an image filter*

*Coursework for CS 6078 Generative AI, Spring 2026; Revised November 2026.*

Image filters are fixed recipes: blur a picture, sharpen it, find its edges. An autoencoder is a network that squeezes an image into a short list of numbers and rebuilds an image from that list. This chapter asks what happens when the rebuilt image is not the original but a filtered copy of it. For which of seven filters does a small autoencoder with a 16-number code do better than baselines that use no trained model, and which filter is hardest? The answer to the second depends on how you measure.

## The task and the seven filters

The input is an MNIST digit, and the target is the same digit after one filter from the Pillow image library. One model is trained per filter, for five epochs. Each filter is a small kernel applied to every interior pixel's neighborhood:

- **BLUR** averages a ring of pixels, and **SMOOTH** takes a weighted 3×3 average. Both soften the digit.
- **EMBOSS** is a diagonal first difference placed on mid-gray.
- **SHARPEN** and **EDGE_ENHANCE** boost the center pixel against its neighbors.
- **FIND_EDGES** is the Laplacian with negatives clipped to 0, and **CONTOUR** is the same Laplacian on a white background.

Pillow leaves the outer border unfiltered (one pixel wide, two for BLUR), so CONTOUR and EMBOSS targets have a dark frame of 108 pixels around a white or gray background.

<!-- [[figure (pop-out): filter_examples.png from hw5_results/full_filter_comparison/filter_comparison_20260130_171202/full_test/figures/. Three test digits and their seven targets. Suggested: tap to enlarge.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/filter_examples.dark.webp"><img src="../figures/site/filter_examples.light.webp" alt="Grid of the digits 7, 2, and 1 in rows and eight columns: the input, then BLUR, SMOOTH, EMBOSS, SHARPEN, EDGE ENHANCE, FIND EDGES, and CONTOUR. Most are white on black; BLUR smears the digit into soft gray, EMBOSS sets it on mid-gray with dark and light edges, and CONTOUR draws a black outline on white." loading="lazy"></picture>

*Plate 1.* Three test digits (rows) and their seven filtered targets.

<!-- /github -->

## How the models are scored

The score is the mean squared error (MSE) over all 10,000 MNIST test images. Raw MSE depends on how much a target's pixels vary, which differs a lot between filters, so three baselines that use no trained model give it context:

- **Identity** returns the input digit unchanged.
- **Affine input** returns a×input+b, with a and b fitted on the training images. It's a fairer copy of the input when a filter rescales or offsets the image.
- **Mean image** returns the average filtered training digit for every input, the least-squares guess, fitted on the training images, that ignores the input.

For EMBOSS and CONTOUR, the identity is a straw baseline, because Pillow adds 128 or 255 to every interior pixel. The comparison uses a 2.1-million-parameter model with a 16-number code, trained once per filter on a GPU. The course model (17.2 million parameters) appears only in the single-filter run at the end. Numbers are compared within one run, except one comparison at the end, which says why it's loose; the course model's run-to-run spread is also used as a rough yardstick, since the comparison model's was not measured.

## Results

<!-- [[figure (pop-out): error_and_baselines.png. Test MSE per filter with the three baselines on a log scale. Suggested: hover for values from full_test_summary.csv, and mark the identity for EMBOSS and CONTOUR as not comparable, since those filters add an offset.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/error_and_baselines.dark.svg"><img src="../figures/site/error_and_baselines.light.svg" alt="Dot plot on a log axis, one row per filter with four markers. The blue trained-model dots are labeled 0.0013 for BLUR, rising down the rows to 0.0317 for CONTOUR, and sit left of the gray mean-image triangle in every row. In SHARPEN, EDGE ENHANCE, and FIND EDGES, the orange unchanged-input diamond and green fitted square sit left of the blue dot." loading="lazy"></picture>

*Plate 2.* Test MSE per filter with the identity, affine-input, and mean-image baselines (log scale). The identity is not a fair comparison for EMBOSS and CONTOUR, where the filter adds an offset.

<!-- /github -->

**By raw error, BLUR and SMOOTH are lowest and CONTOUR is highest.** The test MSE is 0.0013 for BLUR, 0.0034 for SMOOTH, 0.0094 for EMBOSS, 0.0131 for SHARPEN, 0.0171 for EDGE_ENHANCE, 0.0246 for FIND_EDGES, and 0.0317 for CONTOUR. Each is 29% to 174% above the one before it. The sample of test images cannot explain gaps that size, since each mean's standard error is 0.4% to 0.7% of its value. Seed noise is not measured for this model, since each filter was trained once. Four runs of a different model span 7.6% of their mean, and every gap here is several times that, so the order would probably hold under another seed, but this is not measured for this model.

**For three filters, the model loses to a copy of its input.** Returning the input scores 0.0181 for FIND_EDGES, 0.0019 for SHARPEN, and 0.0055 for EDGE_ENHANCE, against the models' 0.0246, 0.0131, and 0.0171. A fitted a×input+b does better still. A likely reason, which was not tested, is that the model has to rebuild the image from 16 numbers and loses more detail than these filters change; its outputs look like slightly blurred copies of the digit. The control that would separate that from "it did not learn the filter" is the same model trained to reproduce its own input, and it was not run. So what the data show is narrow: through a 16-number code and after five epochs, this model did not beat a copy of the input on these targets.

<!-- [[figure (pop-out): examples_saved_models.png. The same three test digits for every filter: target and model output on a fixed gray scale.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/examples_saved_models.dark.webp"><img src="../figures/site/examples_saved_models.light.webp" alt="Grid with seven filter rows, BLUR through CONTOUR, and six columns pairing target and model for the digits 7, 2, and 1. Most model outputs match their targets closely but look slightly softer. The EMBOSS outputs have a grainy gray background and fainter edges, and the CONTOUR 2 comes out as a smudged gray outline." loading="lazy"></picture>

*Plate 3.* The same three test digits for every filter: target and model output on a fixed gray scale.

<!-- /github -->

**For BLUR, EMBOSS, and CONTOUR, the model clearly beats the baselines.** Each beats every baseline by a wide margin: BLUR 0.0013 against 0.0175 for the mean image, EMBOSS 0.0094 against 0.0242, and CONTOUR 0.0317 against 0.0858; the fitted a×input+b scores 0.0192, 0.0483, and 0.1770. For EMBOSS and CONTOUR, the mean image is the fair comparison: the identity ignores the offset those filters add, and a×input+b can't reproduce the dark frame.

**SMOOTH is borderline.** The model beats the identity (0.0034 against 0.0055), but a dimmed copy of the input, 0.845×input+0.020, scores 0.0033, and the model's error is 3.0% above that. On this test set, that gap is real, but the course model's runs vary by about as much and this model's spread was not measured, so the model is neither clearly learning the filter nor clearly worse than a rescaled copy of the input.

### No single hardest filter

<!-- [[figure (pop-out): normalized_error.png. Model MSE over mean-image MSE, and over the global variance, per filter. Suggested: a toggle that re-sorts the filters by each measure.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/normalized_error.dark.svg"><img src="../figures/site/normalized_error.light.svg" alt="Dumbbell chart, one row per filter, each joining an orange diamond on the left to a blue dot by a gray bar. The blue values rise down the rows from 0.075 for BLUR to 0.387 for EMBOSS. CONTOUR and EMBOSS have the longest bars, with their diamonds left of the FIND EDGES diamond." loading="lazy"></picture>

*Plate 4.* Model MSE over mean-image MSE and over the global variance (the error of predicting the mean gray level), per filter. The last three filters trade places.

*Plate 5, live:* [Ten thousand errors per filter](https://ryanjosephkamp.github.io/generative-ai-studies/multi-filter-mnist-autoencoder-study/#plate-5), a live plate on the book's site.

<!-- /github -->

Which filter has the most error left over depends on the measure. Dividing each model's error by the mean-image error gives the share of the input-dependent error that remains: BLUR 0.075, SMOOTH 0.076, SHARPEN 0.171, EDGE_ENHANCE 0.206, FIND_EDGES 0.332, CONTOUR 0.370, and EMBOSS 0.387. BLUR and SMOOTH come first under all three measures in the paper, and SHARPEN and EDGE_ENHANCE come next under both normalized ones. FIND_EDGES, CONTOUR, and EMBOSS are last under both, each with 0.33 to 0.39 of the mean-image error left, against 0.21 or less for the other four. Which of those three is hardest cannot be said: raw MSE puts CONTOUR last and EMBOSS third, the mean-image measure puts EMBOSS last, and the global-variance measure puts FIND_EDGES last. Under the mean-image measure, EMBOSS's ratio is only 4.6% above CONTOUR's, within the spread that seed noise could plausibly produce.

The global-variance measure flatters CONTOUR and EMBOSS because it counts structure every target shares (the frame, the background, and the average digit): 53.5% of CONTOUR's variance and 56.4% of EMBOSS's, against 21.2% of FIND_EDGES's.

<!-- [[table (pop-out, sortable): Tables III and IV of the paper: test MSE, MAE, and the three baselines for each filter, with ranks by the three measures. Suggested: sort by any column; each baseline that beats the model is in bold. Mark the identity for EMBOSS and CONTOUR as not comparable, and keep that mark when sorting.]] -->
<!-- github -->

**Table III.** Test MSE and MAE of the seven models on all 10,000 test images, with the MSE of the three baselines. Bold: the baseline beats the trained model. <sup>a</sup>Not a fair comparison for EMBOSS and CONTOUR, where the filter adds an offset.

<table><thead><tr><th>Filter</th><th>Model MSE</th><th>Model MAE</th><th>Identity<sup>a</sup></th><th>Affine input</th><th>Mean image</th></tr></thead><tbody><tr><td>BLUR</td><td>0.0013</td><td>0.0208</td><td>0.0467</td><td>0.0192</td><td>0.0175</td></tr><tr><td>SMOOTH</td><td>0.0034</td><td>0.0263</td><td>0.0055</td><td><b>0.0033</b></td><td>0.0451</td></tr><tr><td>EMBOSS</td><td>0.0094</td><td>0.0514</td><td>0.1894</td><td>0.0483</td><td>0.0242</td></tr><tr><td>SHARPEN</td><td>0.0131</td><td>0.0380</td><td><b>0.0019</b></td><td><b>0.0018</b></td><td>0.0771</td></tr><tr><td>EDGE_ENHANCE</td><td>0.0171</td><td>0.0419</td><td><b>0.0055</b></td><td><b>0.0053</b></td><td>0.0829</td></tr><tr><td>FIND_EDGES</td><td>0.0246</td><td>0.0583</td><td><b>0.0181</b></td><td><b>0.0166</b></td><td>0.0739</td></tr><tr><td>CONTOUR</td><td>0.0317</td><td>0.0786</td><td>0.5824</td><td>0.1770</td><td>0.0858</td></tr></tbody></table>

**Table IV.** Ratio and rank of each filter (rank 1 is the lowest) by raw test MSE, by model MSE over mean-image MSE, and by model MSE over the global variance.

<table><thead><tr><th></th><th>Raw MSE</th><th colspan=2>Model / mean image</th><th colspan=2>Model / global var.</th></tr><tr><th>Filter</th><th>Rank</th><th>Ratio</th><th>Rank</th><th>Ratio</th><th>Rank</th></tr></thead><tbody><tr><td>BLUR</td><td>1</td><td>0.075</td><td>1</td><td>0.033</td><td>1</td></tr><tr><td>SMOOTH</td><td>2</td><td>0.076</td><td>2</td><td>0.047</td><td>2</td></tr><tr><td>EMBOSS</td><td>3</td><td>0.387</td><td>7</td><td>0.169</td><td>5</td></tr><tr><td>SHARPEN</td><td>4</td><td>0.171</td><td>3</td><td>0.123</td><td>3</td></tr><tr><td>EDGE_ENHANCE</td><td>5</td><td>0.206</td><td>4</td><td>0.152</td><td>4</td></tr><tr><td>FIND_EDGES</td><td>6</td><td>0.332</td><td>5</td><td>0.262</td><td>7</td></tr><tr><td>CONTOUR</td><td>7</td><td>0.370</td><td>6</td><td>0.172</td><td>6</td></tr></tbody></table>

<!-- /github -->

<!-- [[demo (exploration, no new measurement): a picker for the seven filters that shows the input, the target, and the model's output for the three test digits in the committed figures (filter_examples.png and examples_saved_models.png), with that filter's model MSE and the three baseline MSEs from the table, labeled as means over all 10,000 test images, not the shown digits' errors. No baseline images: the mean images were not saved. Show the model's output only for those three digits, the only model outputs in the repository. Any other digit can show only its input and Pillow target, labeled an exploration with no score.]] -->
<!-- github -->

*Plate 6, live:* [Seven kernels, three digits](https://ryanjosephkamp.github.io/generative-ai-studies/multi-filter-mnist-autoencoder-study/#plate-6), a live plate on the book's site.

<!-- /github -->

**Error varies a lot from digit to digit.** For FIND_EDGES, the per-image MSE runs from 0.0006 to 0.0753 (median 0.0229). By digit class, its mean error runs from 0.0094 for digit 1 to 0.0317 for digit 2, and digit 1 is also the lowest for BLUR and CONTOUR.

**No model had converged after five epochs.** Every epoch-mean training loss fell 4.6% to 8.7% from the fourth epoch to the fifth, and the smoothing filters were still improving fastest in relative terms.

## One more run: the course model on FIND_EDGES

The course model (17.2 million parameters), trained for one epoch on a CPU, took 641.56 seconds and scored 0.0307 on FIND_EDGES. That's 1.70 times the identity's error, so it also loses to a copy of the input, and its error is 24.9% above the comparison model's 0.0246; the two differ in size, training length, and hardware. Four one-epoch runs of the course model (the earlier three with settings that weren't all logged) scored 0.0284 to 0.0307, a range of 7.6% of their mean. With four runs, the standard deviation (3.2% of the mean) is known only loosely: assuming normally distributed results, its 95% interval runs from 1.8% to 11.9% of the mean. It's the only measure of run-to-run noise here, and it's for a different model.

## What to take from it

- BLUR and SMOOTH are reproduced with little error, though for SMOOTH, a rescaled copy of the input does slightly better on this test set.
- For FIND_EDGES, SHARPEN, and EDGE_ENHANCE, this autoencoder, after five epochs, does worse than a copy of the input.
- For BLUR, EMBOSS, and CONTOUR, the model beats every baseline by a wide margin, but FIND_EDGES, CONTOUR, and EMBOSS each keep 0.33 to 0.39 of the mean-image error, and their order depends on the measure.
- Each filter was trained once for five epochs without converging, so close comparisons are uncertain. A fair difficulty comparison needs baselines, not raw MSE alone.
