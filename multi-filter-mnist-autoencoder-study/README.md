# Learning image filters with autoencoders on MNIST

The study trains convolutional autoencoders to turn MNIST digits into filtered copies of themselves, one model for each of seven Pillow image filters, and compares the test mean squared error (MSE) across filters. On all 10,000 test images, BLUR (MSE 0.0013) and SMOOTH (0.0034) have the lowest error and CONTOUR (0.0317) the highest. For FIND_EDGES, SHARPEN, and EDGE_ENHANCE, the trained model does worse than returning the input digit unchanged.
Coursework for CS 6078 Generative AI, University of Cincinnati, spring 2026.

## Question

An autoencoder usually learns to reproduce its input. Here, it is trained on pairs of a digit and the same digit after a fixed filter, with the filtered digit as the target. The study checks whether the course autoencoder can learn Pillow's FIND_EDGES filter this way, then compares the test error across seven filters. The error is the MSE between the model's output and the filtered test image, per pixel, with pixels in [0, 1].

## Setup

- Data: MNIST through torchvision, 60,000 training and 10,000 test digits. Each target is the digit after one Pillow `ImageFilter`: BLUR (a 5 × 5 ring average), SMOOTH (a weighted 3 × 3 average), EMBOSS (a diagonal first difference plus mid-gray), SHARPEN and EDGE_ENHANCE (center boosted against its neighbors, EDGE_ENHANCE more strongly), FIND_EDGES (a 3 × 3 Laplacian, negatives clipped to 0), or CONTOUR (white plus the same Laplacian). Pillow leaves the outer border unfiltered (2 pixels for BLUR, 1 pixel for the others), so the EMBOSS and CONTOUR targets have a dark frame.
- Seven-filter comparison: one model per filter, with a four-block convolutional encoder (32 → 64 → 128 → 256 channels), a 16-dimensional latent vector, a transposed-convolution decoder with a sigmoid output, and 2,135,569 parameters (`scripts/notebook_model.py`). Each trained for five epochs (Adam, learning rate 1e-4, batch size 64) on an A100 GPU in Google Colab, about 26 s per filter.
- Single-filter run: the course's larger autoencoder (`scripts/GA5A.py`, 17,215,633 parameters, 1 → 128 → 256 → 512 → 1024 channels) trained on FIND_EDGES for one epoch on CPU (642 s).
- Quick check: the larger model trained on 50 batches (3,200 images) per filter on CPU and scored on the first 50 test images.
- Baselines that use no trained model: the input returned unchanged (identity; not a fair comparison for EMBOSS and CONTOUR, whose filters add an offset); a × input + b, with a and b fitted on the training pairs; and the mean filtered training image.
- Training sets no random seed. Each filter's model in the seven-filter comparison was trained once; the course model was trained four times for one epoch on FIND_EDGES.

## Results

From `hw5_results/full_filter_comparison/filter_comparison_20260130_171202/full_test/` (all 10,000 test images, the saved five-epoch models):

| Filter | Model MSE | Identity | a × input + b | Mean image | Model / mean image |
|---|---|---|---|---|---|
| BLUR | 0.0013 | 0.0467 | 0.0192 | 0.0175 | 0.075 |
| SMOOTH | 0.0034 | 0.0055 | 0.0033 | 0.0451 | 0.076 |
| EMBOSS | 0.0094 | 0.1894 | 0.0483 | 0.0242 | 0.387 |
| SHARPEN | 0.0131 | 0.0019 | 0.0018 | 0.0771 | 0.171 |
| EDGE_ENHANCE | 0.0171 | 0.0055 | 0.0053 | 0.0829 | 0.206 |
| FIND_EDGES | 0.0246 | 0.0181 | 0.0166 | 0.0739 | 0.332 |
| CONTOUR | 0.0317 | 0.5824 | 0.1770 | 0.0858 | 0.370 |

- BLUR and SMOOTH have the lowest error by raw MSE and relative to either the mean filtered image or the target's variance over all test pixels. SHARPEN and EDGE_ENHANCE come next by both relative measures.
- The order of FIND_EDGES, CONTOUR, and EMBOSS depends on the measure: by raw MSE, EMBOSS is third and CONTOUR last; relative to the mean filtered image, EMBOSS is last (0.387) and FIND_EDGES fifth (0.332); relative to the target's variance over all test pixels, FIND_EDGES is last. Raw MSE depends on each target's own scale, so a fair comparison of difficulty across filters needs the baselines, not raw MSE alone.
- For FIND_EDGES, SHARPEN, and EDGE_ENHANCE, the model's error is above the identity baseline. A likely reason, which was not tested, is that these filters change an MNIST digit little, and the model, which rebuilds each image from 16 numbers, loses more than the filter changes. SMOOTH's model beats the identity but is 3% worse than a dimmed copy of the input (0.845 × input + 0.020). Only for BLUR, EMBOSS, and CONTOUR does the model clearly beat every baseline. The same model trained to reproduce its own input was not run, so how much of the error comes from the 16-number code alone is not measured.
- Error per image varies widely within a filter: for FIND_EDGES, it runs from 0.0006 to 0.0753 (per-image standard deviation 0.0119, about half the mean).
- Epoch-mean training loss was still falling at epoch five for all seven filters (by 4.6% to 8.7% from the fourth epoch to the fifth), so the comparison describes five epochs of training, not converged models.
- The larger course model after one epoch on CPU scores 0.0307 on FIND_EDGES over all test images, against 0.0246 for the comparison model after five epochs. Four one-epoch runs of the course model on FIND_EDGES span 0.0284 to 0.0307 (the earlier three runs' other settings were not logged).
- In the 50-batch check with the larger model, BLUR again has the lowest error (0.0124 on the first 50 test images) and CONTOUR the highest (0.0902); EMBOSS is second and EDGE_ENHANCE sixth.

Figures from these results are in `hw5_results/full_filter_comparison/filter_comparison_20260130_171202/full_test/figures/`. The submitted report scored each filter on its own random draw of 100 test images (BLUR 0.0014 to CONTOUR 0.0297; the same order as above). It also says the seven-filter run used a T4 GPU and the 17.2-million-parameter model; the run's printout shows an A100 and the 2.1-million-parameter model, and this README follows the printout. Neither that printout nor the submitted report is in the repository, and the comparison's GPU, the single-filter run's CPU, and the one-epoch length of the three earlier course-model runs also come from run records outside it.

## Run it

```bash
pip install -r requirements.txt
python scripts/kamp_hw5.py                                   # FIND_EDGES, one epoch, then scores the first 16 test images
python scripts/kamp_hw5_filter_comparison.py --max_batches 50 --num_eval_samples 50  # quick seven-filter check, larger model
python scripts/evaluate_full_test.py                         # full-test scores and baselines; needs the seven five-epoch models (see below)
python scripts/full_test_figures.py                          # figures from those scores
```

The five-epoch comparison comes from `colab_notebooks/kamp_hw5_filter_comparison_colab.ipynb`; open it in Google Colab with a GPU runtime and run all cells. It scores every filter on the whole test set. The seven saved models (`model_<filter>_20260130_171202.pt`) are not in the repository; `evaluate_full_test.py` and the example figure need them in the run's `models/` folder, or in a folder given with `--models_dir`. MNIST (Yann LeCun, Corinna Cortes, and Christopher J. C. Burges) downloads to `./data/` through torchvision on the first run; each `run_info.json` records the SHA-256 of the four files used. `kamp_hw5.py` and `kamp_hw5_filter_comparison.py` use a CUDA GPU when one is available, and `evaluate_full_test.py` and `full_test_figures.py` run on the CPU. All four write results to `hw5_results/`: `evaluate_full_test.py` writes over the committed full-test tables unless given `--out_dir`, and `full_test_figures.py` redraws the committed figures.

The course site shows the chapter's four figures in its own type and colors, in light and dark versions, from `figures/site/`. `figures/site/make_site_figures.py` redraws the two charts from the same files as `scripts/full_test_figures.py` and recomposes the two digit grids from their exact tiles, checking that each shows the same values or pixels as the original; `figures/site/manifest.json` records each figure's source, data, and check. It also needs fontTools and brotli.

## Credits

Parts of the code follow chapter 3 of *Hands-On Generative AI with Transformers and Diffusion Models* by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker (O'Reilly). Copyright 2025 Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, 978-1-098-14924-6. `scripts/GA5A.py` is that chapter's `AutoEncoder` class, used under the book's permission for code examples.

## License

The code is under the MIT License, except `scripts/GA5A.py` (see Credits).
