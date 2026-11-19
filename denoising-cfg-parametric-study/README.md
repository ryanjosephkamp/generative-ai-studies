# Inference steps and guidance scale in Stable Diffusion

The study generates 961 Stable Diffusion v1.5 images, one for every combination of 0 to 30 denoising steps and guidance scale 0 to 30, and measures simple pixel statistics on each. Steps mostly set generation time, guidance mostly sets contrast and clipping, and, with the default scheduler settings, fewer than 3 steps return noise. A follow-up run over four prompts and three seeds, scored with CLIP, finds that, at the common guidance of 7.5, the final image keeps depending on the step count until a median of 25 to 30 steps (by a CLIP image cosine of at least 0.95 to the 50-step image), and that, at guidance 12 and above, most 30-step images still fall short of that.
Coursework for CS 6078 Generative AI, University of Cincinnati, spring 2026.

## Question

The assignment asked how a Stable Diffusion image changes when the denoising loop runs 10 steps instead of 30, and when the classifier-free guidance scale is set to 0. The study extends this to a full grid of both settings, measuring how each affects generation time and the output's pixel statistics, and how many steps it takes until the image stops depending on the step count.

## Setup

- Model: Stable Diffusion v1.5 with its default PNDM scheduler, run through a manual denoising loop in Hugging Face Diffusers at 512 × 512 pixels in float16.
- Prompt and seed: "Acrylic palette knife painting of a flower" with seed 42 for every run, so all runs start from the same noise.
- Grid: inference steps 0 to 30 and guidance scale 0 to 30, both in increments of 1, for 31 × 31 = 961 runs.
- Measured for each image: pixel mean and standard deviation, the share of color-channel values that are clipped or nearly clipped (below 0.02 or above 0.98, called "saturation" in the code; it counts values, not pixels), dynamic range, the spread of the three channel means (called "colorfulness" in the code), histogram entropy, and the time per run, which includes decoding and saving the images.
- Hardware: one NVIDIA T4 on Google Colab, in February 2026. Generation took 63.8 minutes in all.

The grid uses one prompt, one seed, one scheduler, and pixel statistics only, so its results describe this setup rather than image quality in general. The follow-up below adds prompts, seeds, a second scheduler, and CLIP scores.

## Results

- Generation time grows about linearly with steps (Pearson r = 0.993), from a mean of 0.78 s at 0 steps to 6.44 s at 30 steps, and does not depend on guidance (r = 0.014), because this loop computes both predictions at every guidance value (one UNet call on a batch of two per step). A pipeline that skips the unconditional pass at low guidance would be faster there.
- Runs of 0 to 2 steps return noise, and 3 steps is the first step count that removes it. With the default "leading" timestep spacing, the first timestep is 1 for one step and 501 for two, far below the starting noise level; the follow-up shows that "trailing" spacing, which starts at 999, gives an image at 2 steps (by the CLIP score, and by eye in the fox images kept in the repository). At 1 step, under OpenAI's CLIP judge, the trailing images' per-prompt median score is well above the noise for two of the four prompts only. Averaged over guidance values, histogram entropy jumps from 6.77 to 7.77 bits between 2 and 3 steps, and clipped values fall from 32.4% to 9.9%. From 10 to 30 steps, the step averages still move between 12.5% and 16.8% clipped values.
- Guidance drives contrast and clipping. Averaged over 3 to 30 steps (the denoised runs), pixel standard deviation rises from 0.151 at guidance 0 to 0.356 at guidance 30, and clipped values rise from 0.02% to 25.1% (r = 0.881). Entropy falls from 7.67 to 7.18 bits between guidance 15 and 30. Averages that include the noise runs at 0 to 2 steps differ: at guidance 0, the clipped share is then 2.9%, almost all of it from those three runs.
- The assignment cases, rerun on a T4 with the February code and versions: at the default guidance of 7.5, going from 30 to 10 steps halves the time per run (5.78 s to 2.87 s) and leaves the clipped share almost unchanged (9.95% and 10.01%), but the picture differs: by eye, the 10-step image has more, smaller flowers ([figure](hw9_results_colab_t4/figures/assignment_comparison.png)). In the grid, the same comparison gives 8.2% and 8.3% clipped values at guidance 7 and 14.1% and 10.8% at guidance 8. With guidance 0 and 30 steps, the output ignores the prompt, showing, by eye, a person in a knit sweater rather than a flower painting, and has low contrast: almost no clipped values (0.0014%), a pixel standard deviation of 0.158, and a dynamic range of 0.90.

![Heatmap of the percentage of clipped values for every combination of inference steps (vertical axis, 0 to 30) and guidance scale (horizontal axis, 0 to 30)](hw9_results_exp_20260226_180954/figures/heatmap_saturation_pct.png)

Clipping rises with guidance from left to right; the bright band at 0 to 2 steps is undenoised noise, and the two dark columns at the left are guidance 0 and 1.

## Follow-up: how long the image depends on the step count

A second run (November 2026, one NVIDIA A10, 2,691 images in 33 minutes) covers four prompts and three seeds, up to eight guidance values from 0 to 30, and selected step counts from 1 to 30 plus 50, and compares leading with trailing timestep spacing for PNDM and DDIM. Each step count is a separate run with its own timesteps. Each image is scored with two CLIP ViT-L/14 models: OpenAI's, whose text encoder conditions Stable Diffusion 1.5, and LAION-2B's, trained separately. Seven predictions were fixed before the run (according to a record outside this repository); six held, two of them only at the edge, and one (when the image settles) did not. Medians are over the 12 prompt-seed pairs, at guidance 7.5 unless stated, with OpenAI's scores unless stated.

- With the default PNDM and leading spacing, 1- and 2-step images score about the same as the decoded starting noise (median differences −0.01 and 0.39 points), and 3-step images 13.8 points above it. With trailing spacing, 2 steps beat leading by a median 9.6 points with PNDM and 11.5 with DDIM.
- At 10 steps, the spacing matters less on average (median differences 0.8 for PNDM and −0.3 for DDIM), but only 5 and 7 of the 12 pairs are within 1 point, and, with the LAION judge, this prediction would not have held.
- The final image keeps depending on the step count past 10 steps. The first step count from which every step count that was run (up to 30) keeps a CLIP image cosine of at least 0.95 to the 50-step image has a median of 25 (LAION: 30), not the 15 or fewer predicted; at guidance 12 and above, most pairs do not settle by 30 steps.
- At 50 steps, the median CLIP score on these prompts stays within 1.11 points of its highest from guidance 2 to 12 under both judges (highest at 4 under LAION's judge and 7.5 under OpenAI's). A pair's LAION score comes within 1 point of its best at a median guidance of 4 (the low end of the predicted 4 to 12), and the median LAION score is lower at guidance 30 than at 12 (32.1 against 34.3).
- At guidance 0, the four prompts give byte-identical images for every seed, step count, scheduler, and spacing. The byte check used the full image set, which is not in the repository; the repository's records agree in file size and pixel statistics in 105 of 105 groups of four.
- The A10 run, which also differs in its weight files (the float16 files, where the grid cast the float32 files to float16) and its torch version (2.9.1 in place of 2.10.0), does not reproduce the T4's pixels: none of the 91 settings shared with the February grid is pixel-identical, though the median CLIP image cosine is 0.9996 and the median mean absolute difference (MAD) is 0.46 of 255. At guidance 12, 20, and 30, 30 of the 39 settings have a MAD above 3, the largest 43.0, at 12 steps and guidance 20. The run cannot separate the GPU, the weight files, and the torch version.

The predictions with every measured value, the tables, and 12 figures are in [`hw9_results_convergence/analysis/`](hw9_results_convergence/analysis/); the run's per-image records and 32 of its images are in [`hw9_results_convergence/run/`](hw9_results_convergence/run/).

## Run it

```bash
pip install -r requirements.txt
cd hw9_scripts
python test_suite.py                 # offline checks; no GPU or model download
python kamp_hw9.py --preset minimal  # 4 runs: steps 0 and 30, guidance 0 and 7.5
python kamp_hw9.py --preset full     # all 961 runs; needs a CUDA GPU
```

The notebook [`hw9_scripts/kamp_hw9.ipynb`](hw9_scripts/kamp_hw9.ipynb) runs the same code on Colab, and model weights download on the first run. The notebook reads the project folder from `PROJECT_DIR`: set that environment variable, or edit its default at the top of the notebook (`/content/drive/MyDrive/generative-ai-studies/denoising-cfg-parametric-study`). Per-run metrics from the study are in [`metrics.csv`](hw9_results_exp_20260226_180954/data/metrics.csv).

For the follow-up, download the two CLIP models first: the analysis and `test_convergence.py` load them from the local Hugging Face cache, at the revisions named in `convergence_analysis.py`.

```bash
python convergence_study.py --out RESULTS --device cuda   # 2,691 images, about 1.3 GB; needs a CUDA GPU
pip install -r ../requirements-analysis.txt
python convergence_analysis.py --results RESULTS --out ANALYSIS \
    --grid-metrics ../hw9_results_exp_20260226_180954/data/metrics.csv
python test_convergence.py           # CPU checks with a miniature random model; needs both CLIP models cached
```

The job resumes where it stopped when run again. The analysis reads the job's full output; to include a February-style grid run's images, add `--grid GRID/images/individual`, where GRID is that run's output folder. The repository holds neither full image set, so rerunning the analysis means generating the images again, and images made on another GPU may differ, most at high guidance.

The course site shows the chapter's seven figures in its own type and colors, in light and dark versions, from `figures/site/`. `figures/site/make_site_figures.py` redraws the heat map from the `metrics.csv` that `hw9_scripts/sd_analysis.py` plots, and the three convergence charts from the tables that `hw9_scripts/convergence_analysis.py` saved in `hw9_results_convergence/analysis/` (the script plots the same tables in memory before saving them). It recomposes the assignment comparison from the committed figure's own panels and composes the fox and flower grids from the kept images in `hw9_results_convergence/run/images/`, checking each figure against its source; the three photo grids are lossy WebP at quality 90, with every tile exact before encoding. `figures/site/manifest.json` records each figure's source, data, and check. The figures were made with Python 3.11 and the NumPy, pandas, Pillow, and Matplotlib versions in `requirements-analysis.txt` (the checks redraw the committed PNGs pixel for pixel), with the fontTools and brotlipy pins at its end. From the project folder: `pip install -r requirements-analysis.txt`, then `python figures/site/make_site_figures.py`.

## Credits

Parts of the code follow chapter 5 of *Hands-On Generative AI with Transformers and Diffusion Models* by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker (O'Reilly). Copyright 2025 Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, 978-1-098-14924-6.

## License

The code is under the MIT License. The Stable Diffusion v1.5 weights are not included; they download from Hugging Face under their own license.
