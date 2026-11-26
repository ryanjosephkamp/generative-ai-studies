# Training a butterfly diffusion model from 51 to 60 epochs

The study takes a denoising diffusion probabilistic model (DDPM) already trained for 50 epochs on 64 × 64 butterfly photos, trains ten copies for 1 to 10 more epochs, and generates images from each with three sampling loops. Over epochs 51 to 60, the training loss stayed between 0.013253 and 0.017403 without a steady downward trend, and the recorded image statistics showed no detectable trend either.
Coursework for CS 6078 Generative AI, University of Cincinnati, spring 2026.

[Results summary](hw7_output/colab_results/hw7_results_20260208_185411/results_summary.md), computed from the saved results. The original report (February 2026; not in this repository): its loss table (Table III) does not match `all_results.json`, and the file supports neither its statement that the loss fell steadily nor its best training length of 55 to 60 epochs.

## Question

Starting from the course's 50-epoch checkpoint, the study asks whether up to ten more epochs of training change the model's loss or its generated images, and how three ways of running the reverse (denoising) process compare in output and speed.

## Setup

- Data: `huggan/smithsonian_butterflies_subset` from the Hugging Face Hub (1,000 butterfly photos), resized to 64 × 64 with random horizontal flips and scaled to [-1, 1].
- Model: a Hugging Face Diffusers `UNet2DModel` with block channels (64, 128, 256, 512) and attention at the two lowest resolutions, a DDPM scheduler with 1,000 steps and a linear noise schedule from 0.001 to 0.02, AdamW at a learning rate of 1e-4, and batch size 16.
- Runs: ten runs each load the 50-epoch checkpoint and train 1 to 10 more epochs, for 51 to 60 in total.
- Sampling: each trained model generates four images three ways: the Diffusers `DDPMPipeline` (GA7E), a hand-written denoising loop that saves every 100th step (GA7G), and a loop that also plots the scheduler's predicted clean image (GA7H).
- Measured: training loss per epoch, run times, and four statistics of the generated images (mean brightness, brightness spread, dynamic range, and edge density). No sample-quality metric such as FID was computed.
- Hardware and scale: one A100 GPU in Google Colab, 1,428 s for all ten runs. Each setting ran once, with no fixed seed.

## Results

- Training loss did not keep falling. The last-epoch loss was 0.0174 at epoch 51, 0.0140 at epoch 53, 0.0139 at epochs 55 and 57, and 0.0153 at epoch 60. Every epoch in every run landed between 0.013253 and 0.017403.
- The first epoch of a run was higher than the mean of the rest of that run in 8 of 9 runs, by 0.0011 on average over all nine runs (an exploratory contrast, chosen after looking at the data). After the first epoch, the loss sloped up in four runs and down in four (mean slope -0.000002 per epoch). The ten first epochs all start from the same weights and still range from 0.0141 to 0.0174, so most of the spread is consistent with the noise of the measurement: each epoch's loss uses one random timestep and noise draw per image.
- The image statistics showed no detectable trend with epochs. GA7E's dynamic range was 0.820 at epoch 51 and 0.942 at epoch 60, but from 0.819 to 0.891 at the epochs in between. The spread across the four images of a single model (a standard deviation of 0.064 at epoch 51) is about as large as the changes between consecutive epochs.
- Generating four images with 1,000 denoising steps took 23.3 s with `DDPMPipeline`, 24.8 s with the hand-written loop, and 30.5 s with the loop that also saves predicted clean images, averaged over the ten models. The three loops run the same sampling algorithm; the extra time most likely goes to drawing and saving figures, which were not timed separately.
- Training cost grew about linearly with epochs: 13.1 s for one extra epoch and 114.9 s for ten.

## Run it

The 50-epoch starting checkpoint, `GA7Fepoch50.pt` (253 MB), is not in the repository. The course's GA7F script (not in this repository) trains such a checkpoint from a 10-epoch one, `GA7Depoch10.pt`, that no script in the repository writes. With `GA7Fepoch50.pt` in this folder:

```bash
pip install -r requirements.txt
cd hw7_scripts
python kamp_hw7.py                # ten runs, 1 to 10 extra epochs
python kamp_hw7.py --test         # quick check with 1 and 2 extra epochs
python kamp_hw7.py --seed 0       # ten runs, with Python, NumPy, and PyTorch seeded
python results_summary.py         # loss table, loss figure, and summary for the saved Colab run
python sample_statistics.py       # per-image statistics and the sample grid, read back from the saved figures
python eval_noise.py --summarize  # summary of the six saved noise seeds
```

`kamp_hw7.py` uses a CUDA GPU when available and writes to `hw7_output/output_<timestamp>/`: each run's final model (about 253 MB, so about 2.5 GB for the ten runs), its sample figures, `all_results.json` (with every batch's loss), `summary_metrics.csv`, `timing_data.csv`, and the files from `results_summary.py`. A seed makes the random draws repeatable; it does not make the loss less noisy. The last three commands need no checkpoint; they run on a CPU from the committed files and rewrite their committed outputs. The reported run used `hw7_scripts/kamp_hw7_colab.ipynb` in Google Colab with a GPU runtime; the notebook asks for `GA7Fepoch50.pt` as an upload.

The course site shows the chapter's two figures in its own type and colors, in light and dark versions, from `figures/site/`. `figures/site/make_site_figures.py` draws them from the same files and checks that each shows the same values (or, for the sample grid, the same pixels) as the original; `figures/site/manifest.json` records each figure's source, data, and check. It also needs fontTools and brotli.

## Credits

Parts of the code follow chapter 4 of *Hands-On Generative AI with Transformers and Diffusion Models* by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker (O'Reilly). Copyright 2025 Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, 978-1-098-14924-6. The book's helper package, `genaibook` (Apache License 2.0), is imported by the notebook and by `kamp_hw7.py` when it is installed, but neither calls any of its functions.

Images: Smithsonian Institution, National Museum of Natural History, CC0.

## License

The code is under the MIT License. The butterfly photos are downloaded from the Hugging Face Hub at run time and are not part of this repository.

The butterfly photos come from the Smithsonian National Museum of Natural History (NMNH), released through Smithsonian Open Access under CC0. `huggan/smithsonian_butterflies_subset` states no license on its card; its parent data set, `ceyda/smithsonian_butterflies`, lists CC0 1.0.

## Known issues

Known issues for this study are listed in the repository's [`KNOWN-ISSUES.md`](../KNOWN-ISSUES.md#iv-training-a-butterfly-diffusion-model-from-51-to-60-epochs).
