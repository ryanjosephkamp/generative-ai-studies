# Parameter sweeps for five Stable Diffusion control methods

The study runs five ways of steering or editing Stable Diffusion output (img2img, inpainting, Compel prompt weighting, SEGA, and LEDITS++) across sweeps of their main settings and across 10 runs of each method's defaults. In these setups, by RMS pixel standard deviation measured on the March images (which are not in the repository), output varied 12.6 times as much across the 10 runs for SEGA, which generates from noise, as for LEDITS++, which edits an existing photo (its runs are unseeded repeats).
Coursework for CS 6078 Generative AI, University of Cincinnati, spring 2026.

## Question

The study looks at how each method's main settings change its output (img2img strength; inpainting strength and steps; Compel token weights and blending; SEGA edit guidance, threshold, and warmup; LEDITS++ skip, inversion steps, edit guidance, and threshold), how much output varies from run to run at the defaults, and how long each method takes.

## Setup

- Models: SDXL Refiner 1.0 for img2img, SDXL Base 1.0 for inpainting and Compel, Stable Diffusion v1.4 for SEGA attribute editing, and Stable Diffusion v1.5 for LEDITS++ editing of a real photo, all in Hugging Face Diffusers at float16.
- Seven experiments: each script's baseline cases, one sweep per method (one to three runs per setting within each sweep, seeded except for LEDITS++), and a seed test that runs each method's defaults 10 times (10 seeds; LEDITS++ unseeded). Every run's main parameters and generation time are logged to CSVs in [`hw12_experiments/`](hw12_experiments/); the baseline and seed-test CSVs mix row layouts. Two logged columns are the March script's approximations and are not used: `effective_steps` in the inpainting CSV rounds strength × steps, where the pipeline truncates it, and `approximate_scale_factor` in the Compel CSV multiplies by 1.3 per `+` and divides by 1.3 per `-`, where Compel multiplies the weight by 1.1 per `+` and 0.9 per `-`.
- Hardware: NVIDIA H100 80 GB on Google Colab for the full runs, and an NVIDIA A10 for the Compel rerun. Generation time across the sweeps totaled 570.6 s.
- Measurement: generation time and, for the seed test, the RMS per-pixel standard deviation across the 10 images (the square root of the mean per-pixel variance, 0 to 255 scale). The March images were also measured by pixel change and SSIM (and the LEDITS++ reconstructions by PSNR), and the March Compel blending images by CLIP similarity in the rerun's analysis; everything else was judged by eye, and no FID or LPIPS was computed. The Compel rerun measures each image's pixel change and its CLIP similarity to the prompts. Each method used one main input image or prompt, and inpainting used a single mask. The March images are not in the repository, except the 36 Compel 4B and 4C images as thumbnails on two contact sheets.

## Results

- Seed sensitivity: the RMS per-pixel standard deviation across 10 runs was 4.77 for LEDITS++ (unseeded repeats), 15.91 for img2img, 24.23 for inpainting, 53.39 for Compel, and 60.26 for SEGA. In these five setups, each with its own combination of model, prompt, and image size, the three methods that start from an image varied least: each of the two that start from text varied 2.2 to 12.6 times as much as each of those three.
- At each method's default settings (the seed test), time per image on the H100 was 1.34 s for SEGA (SD v1.4 at 512 pixels), 1.61 s for img2img, 1.62 s for Compel (without its prompt encoding), 1.80 s for inpainting, and 2.85 s for LEDITS++, which first inverts the photo. The first call in each group's full run took 2.6 to 5.8 s, inversion included for LEDITS++.
- At 1024 pixels, img2img time scales with strength, since strength sets how many denoising steps run: from 0.54 s at strength 0.1 to 2.95 s at 1.0. By eye, the toy-astronaut photo's layout lasts through strength 0.6 or 0.7 (two seeds) and gives way to a new composition by 0.8 or 0.9.
- By eye, Compel's emphasis syntax (weights 0.73 to 1.61) changed details, not the subject. The March blending runs never applied their weights: the prompts used square brackets, so Compel encoded each one as literal text. The Compel rerun in [`hw12_experiments/exp4_ga17c_compel_rerun/`](hw12_experiments/exp4_ga17c_compel_rerun/) repeats them with the weights applied: as the style weight rises, the image moves from the content prompt toward the style prompt, with small reversals (CLIP's van Gogh similarity in its `blend` arm from 0.091 and 0.107 to 0.265 and 0.282 for the two seeds), but by eye, the robot is replaced rather than restyled, and no weight gave a robot eating pasta in the style (two seeds, one content prompt, three styles).
- SEGA's edits grew with edit guidance, and lower thresholds spread them; by eye, neither face in the removal sweep wore glasses, so removal was not tested. By eye, LEDITS++'s edit guidance and threshold decided whether the glasses came off: they came off at every skip from 0.0 to 0.6 at the default guidance and threshold, and stayed at edit guidance 0.5 or threshold 0.99 (two or three unseeded runs per setting).

The original report counts 392 images, 29 of them figure composites. The full runs made 371 generation calls, and the seven result CSVs hold 380 rows, 9 of them from dry runs. Timing comes from the CSVs; the seed-test pixel statistics were computed from the saved images.

## Run it

`kamp_hw12.py` appends its rows to the committed CSVs, so run it in a fresh copy of the project:

```bash
pip install -r requirements.txt                # Python 3.10, as in the Compel rerun
python hw12_scripts/fetch_inputs.py            # the four input images
python hw12_scripts/kamp_hw12.py               # all five groups, A to E
python hw12_scripts/kamp_hw12.py --groups A    # or one group: baselines, img2img, and its seed test
```

A CUDA GPU is required. The scripts read four input images from `hw12_experiments/cached_inputs/`, which is not committed. `fetch_inputs.py` downloads them the way the March runs did and checks each against the SHA-256 of its pixels; `--check-only` checks the files already there. In this repository, Group C writes the blending prompts (`.blend`) and its third baseline prompt (`.and`) with parentheses, so it does not repeat the March strings. The notebooks in [`hw12_scripts/notebooks/`](hw12_scripts/notebooks/) run each group on Colab from a copy of the project, input images included, in Google Drive; their setup cells delete experiment folders, the committed CSVs included, so that copy should be a fresh one too. The notebooks read the project folder from `PROJECT_DIR`: set that environment variable, or edit its default at the top of each notebook (`/content/drive/MyDrive/generative-ai-studies/ldm-control-study`). Their outputs are cleared; the printouts in [`hw12_printouts/`](hw12_printouts/) still show the original Drive paths. Model weights download on the first run.

`python hw12_scripts/compel_rerun.py --out DIR --device cuda` is the Compel rerun (with `--smoke --device cpu`, it runs a tiny random pipeline with no downloads). It needs none of the input images. It reads the March 4B and 4C rows from the committed `hw12_experiments/exp4_ga17c_compel/exp4_ga17c_compel.csv` and stops if a new Group C run has added rows to it. `hw12_scripts/compel_rerun_analysis.py` measures the rerun's images; repeating the measurements needs all 76 images and the per-unit files that `compel_rerun.py` writes with them (12 of the images are committed, and none of the per-unit files), a local copy of CLIP ViT-L/14, and, for the March rows, the March Compel images.

The course site shows the chapter's three figures in its own type and colors, in light and dark versions, from `figures/site/`. `figures/site/make_site_figures.py` recomposes them from the committed figures' own panels, with the labels of `hw12_scripts/compel_rerun_analysis.py`, and writes them as lossless WebP; reading each file back, it checks that every panel is exact, pixel for pixel, in its row and column of the original figure. `figures/site/manifest.json` records each figure's sources and check. It also needs fontTools and brotli.

## Credits

The experiments follow chapter 8 of *Hands-On Generative AI with Transformers and Diffusion Models* by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker (O'Reilly). Copyright 2025 Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, 978-1-098-14924-6. The book's helper package, `genaibook` (version 0.1.1), is used under the Apache License 2.0.

The four input images are the book's sample images, loaded through `genaibook`. They are not in this repository; `fetch_inputs.py` downloads them from their hosts:

- `toy_astronauts.png`: `huggingface/documentation-images`, file `diffusers/img2img-sdxl-init.png`, under CC BY-NC-SA 4.0.
- `dog_bench_image.png` and `dog_bench_mask.png`: `CompVis/latent-diffusion`, files `data/inpainting_examples/overture-creations-5sI6fQgYIuo.png` and `..._mask.png`, under the MIT License, Copyright (c) 2022 Machine Vision and Learning Group, LMU Munich.
- `man_in_glasses.png`: `multimodalart/genai-book-images`, file `man_with_glasses.png`, under the MIT License.

No image made from these inputs is in the repository: the committed images and contact sheets show only Compel's text-to-image outputs, from the rerun and, on the two `bracket` contact sheets, from the March 4B and 4C runs.

## License

The code is under the MIT License. Model weights download from Hugging Face under their own licenses.

## Known issues

Known issues for this study are listed in the repository's [`KNOWN-ISSUES.md`](../KNOWN-ISSUES.md#vi-parameter-sweeps-for-five-stable-diffusion-control-methods).
