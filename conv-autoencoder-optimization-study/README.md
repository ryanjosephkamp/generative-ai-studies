# Training choices for a convolutional autoencoder on MNIST

Three experiments measure how batch size, training length, and nine model and training variants change a convolutional autoencoder's reconstructions of MNIST digits; seven more runs share one setting and give the spread between identical runs. A sigmoid on the decoder output gave the largest gain, cutting test error by 34.5% in a single epoch.
Coursework for CS 6078 Generative AI, University of Cincinnati, spring 2026.

## Question

The study measures how much batch size, number of epochs, latent size, output activation, learning-rate schedule, and model size change reconstruction error and training time. The error is the mean squared error (MSE) between each MNIST test image and its reconstruction, averaged over the 10,000 test images.

## Setup

- Data: MNIST from the Hugging Face Hub, 60,000 training and 10,000 test images of 28 × 28 pixels, scaled to [0, 1].
- Model: four convolutional blocks (1 → 128 → 256 → 512 → 1024 channels) encode each image into a 16-dimensional latent vector, and transposed convolutions decode it. Experiments 1 and 2 use the course model (17.2 million parameters; its output passes through BatchNorm and ReLU). Experiment 3 uses a configurable version (22.2 million parameters; linear output unless a sigmoid is added). Training uses AdamW, starting at a learning rate of 1e-4, with MSE loss.
- Experiment 1: batch sizes 64, 128, and 256, one epoch each, on CPU.
- Experiment 2: batch size 64 for three epochs, with a checkpoint saved after each, on CPU.
- Experiment 3: 16 one-epoch runs at batch size 64 on an A100 GPU in Google Colab, using a configurable version of the model: latent size 2, 8, or 16; decoder output with or without a sigmoid; a constant learning rate or one of four schedules stepped after every batch (step, halving every 234 batches; exponential, ×0.99 per batch; cosine to 0; and linear decay to 0.1×); three model sizes (a shallow model with three encoder layers, 5.5 million parameters; the standard model, 22.2 million; and a "deep" model, 38.9 million, that keeps the standard encoder and layer count but doubles the widths of the decoder's four transposed convolutions, so it is a wide decoder rather than a deeper network); and evaluation every 50, 100, or 200 batches.
- Each changed setting ran once, with no fixed seed. Seven Experiment 3 runs share every training setting (the four runs labeled latent size 16, linear output, constant rate, and standard model, which have the same configuration, and the three evaluation-interval runs, since a test pass does not change training) and scored between about 0.0139 and 0.0147, a spread that may understate run-to-run noise (the runs may have shared one data order).

## Results

- Batch size: test MSE was 0.0128 at batch size 64, 0.0148 at 128, and 0.0199 at 256. The learning rate and the single epoch were fixed, so batch size 256 also made about a quarter as many updates (235 against 938), and its batch-normalization layers computed their training statistics over its larger batches. On CPU, the larger batches saved little time: 593 s for the epoch at 256 against 629 s at 64.
- Epochs: test MSE fell from 0.0125 after one epoch to 0.0103 after two and 0.0093 after three, at about 10 minutes per epoch on CPU.
- Output activation: a sigmoid on the decoder output lowered one-epoch test MSE from 0.0142 to 0.0093, the best of the 16 runs.
- Latent size: a 2-dimensional latent space gave test MSE 0.0444, 3.15 times the 0.0141 of the 16-dimensional one (8 dimensions gave 0.0214).
- Schedules: no learning-rate schedule lowered the test MSE below the range of the seven identical runs in one epoch. At the end of the epoch, linear decay was level with the constant-rate run (0.0142 against 0.0143), step and cosine decay had reached 0.0153, and exponential decay had reached 0.0224. Every schedule starts at the constant rate and only decays; the exponential one has used 90% of its summed learning rate by batch 230 of 938.
- Model size: the shallow model reached 0.0169 and the wide-decoder model 0.0163, both above the range of the seven identical runs; the standard model's own run scored 0.0147.

The figures in `results/figures/` are drawn by `scripts/make_figures.py` from the committed result files, except the two reconstruction figures, which need the saved models (see below). `results/exp3_20260123_175305/` also holds the Experiment 3 run's own figures: reconstructions for the latent-size, output, and model-size runs, training curves for the schedule and evaluation-interval runs, the 2D latent plot, and two comparison summaries, whose "Training Time" panels include the periodic test passes.

## Run it

```bash
pip install -r requirements.txt
python scripts/kamp_hw4_1.py --batch_size 64 128 256
python scripts/kamp_hw4_2.py --epochs 3
python scripts/kamp_hw4_3.py
python scripts/make_figures.py
```

MNIST downloads on the first run through the Hugging Face `datasets` library. Each experiment script picks a CUDA GPU when one is available and otherwise runs on CPU, where one epoch took about 10 minutes in the reported runs. Results are written to `results/` with a timestamp in each folder name. `make_figures.py` redraws the figures from the committed results; it also draws reconstructions when the saved models of the reported Experiment 1 and 2 runs are in their run folders under `results/` (they are not committed because of their size).

The Experiment 3 results came from a notebook version of `kamp_hw4_3.py` run in Google Colab on an A100 (about 35 minutes for all 16 runs). The notebook was not saved; the script matches that run's models, schedules, evaluation interval (every 100 batches in ideas 1 to 4), run names, and summary CSV. No seed is set, so a rerun gives different numbers. Run times depend on the hardware. In the committed results, the runs that test every 100 batches took 120.3 to 126.1 s each, and an estimated 55.6 s of that, about half, went to their nine test passes (from a line fitted to the three evaluation-interval runs' times, if a test pass costs about the same in every model).

The course site shows the chapter's six figures in its own type and colors, in light and dark versions, from `figures/site/`. `figures/site/make_site_figures.py` redraws the three charts from the same files as `scripts/make_figures.py` and recomposes the two reconstruction grids from their exact tiles, checking that each shows the same values or pixels as the original; the 2-number code scatter is kept as drawn, since its codes are not in the repository. `figures/site/manifest.json` records each figure's source, data, and check. It also needs fontTools and brotli.

## Credits

Parts of the code follow chapter 3 of *Hands-On Generative AI with Transformers and Diffusion Models* by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker (O'Reilly). Copyright 2025 Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, 978-1-098-14924-6. `background_scripts/GA4E.py` is that chapter's `AutoEncoder` class, used under the book's permission for code examples.

## License

The code is under the MIT License, except `background_scripts/GA4E.py` (see Credits).

## Known issues

Known issues for this study are listed in the repository's [`KNOWN-ISSUES.md`](../KNOWN-ISSUES.md#i-training-choices-for-a-convolutional-autoencoder-on-mnist).
