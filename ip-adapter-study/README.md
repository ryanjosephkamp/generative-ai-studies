# IP-Adapter settings on SDXL and Bark text-to-speech

The study runs and extends the course's IP-Adapter and Bark scripts. IP-Adapter conditions Stable Diffusion XL (SDXL) on a reference image; 149 images vary its scale, the attention layers it acts on, the text prompt, and the seed. By eye, with a photo as the reference and an empty prompt, some of the photo's objects appear between scales 0.1 and 0.4, depending on the seed, and the adapter on one attention layer carried a painting's colors and flat style into a cat prompt. Bark's generation time tracked the length of the audio it made, at 2.31 s per second of audio on an unlogged Colab GPU. The assignment's speech recognition experiments are reported, with assignment 14's, in the speech study, [`asr-tts-generativeaudio-study`](../asr-tts-generativeaudio-study/).
Coursework for CS 6078 Generative AI, University of Cincinnati, spring 2026 (assignment 13); revised November 2026.

## Question

For images, the study asks how IP-Adapter's scale moves an image between ignoring the reference and following it, with and without a text prompt, and which attention layers carry a reference's style when the adapter acts on one layer only. For audio, it asks how Bark's output and generation time change with the seed and the text. Each answer holds for the images, prompts, and seeds that were run.

## Setup

- **Images:** SDXL Base 1.0 in half precision with the adapter `h94/IP-Adapter` (`sdxl_models/ip-adapter_sdxl.bin`) through Diffusers, at 1024 by 1024 pixels, 25 steps (10 and 50 in one test), and guidance 5.0. The adapter's scale is set either as one number for every adapter layer (the GA18B script; default 0.8, with an empty prompt) or per layer (GA18C; by default, only the middle attention layer of SDXL's first upsampling block, with the prompt "a cat inside of a box"). The adapter's image encoder, OpenCLIP ViT-bigG/14, was trained on LAION-2B, the English subset of LAION-5B, which LAION took down in December 2023 after a report of links to child sexual abuse material in it.
- **References:** the textbook's two sample images (`multimodalart/genai-book-images`), whose original source is unknown. By eye, one is a flat-lay photo of a mug of hot chocolate, a vintage camera, and a pink flower on a beige blanket ("the photo"), and the other is a flat, brightly colored modernist painting of a village with houses, a bridge over a river, figures, and trees ("the painting").
- **Bark:** `suno/bark-small` through Transformers, with no voice preset and PyTorch's seed set before each call: five seeds on one 17-word text, three text lengths, three kinds of text, and eight seeds in a seed experiment. For a round trip, three clips were resampled to 16 kHz and transcribed by Whisper-medium.
- **Looking and measuring:** every image was looked at on contact sheets of 300-pixel tiles labeled with their settings, not blinded, and statements about what an image shows are by eye. `hw13_scripts/hw13_output_measures.py` computes the change between two images (the mean absolute difference of their RGB values on a 0 to 255 scale, at 256 by 256 pixels), SSIM, and color-histogram overlap (1 for the same color distribution). These say how much an image changed and how close its colors are, not what it shows. No perceptual or semantic score (such as LPIPS or a CLIP similarity) was computed, and only the two clips with errors in the speech-recognition round trip were listened to.
- **Scale:** 149 images (124 distinct files) and 29 clips (18 distinct files), with two or three seeds for most settings, on Google Colab GPUs whose type was not logged. Library versions were not logged either.
- **Speech recognition:** Group B of `kamp_hw13.py` ran four recognizers on MINDS-14 clips. The speech study reports those results; this study uses them only to pick the round-trip recognizer.

## Results

- **Scale 0.0 ignores the reference.** At 0.0, the outputs for the photo and for the painting are the same files at the seeds both sweeps share.
- **By eye, the reference's objects come in early.** With the photo and an empty prompt, some of its objects (cup, camera, flowers, and blanket) appear between 0.1 and 0.4, depending on the seed. From 0.6 up, the mean change per 0.1 step is smaller (6.4 to 11.2 levels against 18.1 to 24.1 up to 0.4), though by eye, objects still come and go at two seeds.
- **By eye, colors converge but the layout does not.** The mean histogram overlap with the photo rises from 0.27 at 0.0 to 0.56 at 0.5 and 0.65 at 1.0, but by eye, even at 1.0, no output is arranged like the photo. With the painting, the overlap rises from 0.09 to 0.52, and by eye, its content appears from 0.2 and its flat style from 0.4.
- **By eye, one attention layer carries the style.** With the adapter at scale 1.0 on the middle attention layer of SDXL's first upsampling block (`block_0`), alone or with that block's other layers, the cat prompt comes out in the painting's colors and flat style; over those settings, the change from the adapter-off image is 34.8 to 43.1, and the overlap with the painting is 0.34 to 0.45. By eye, the block's first or third layer alone, or the same layer in `block_1`, gives photographic cats, with an overlap about the same as the adapter-off images' 0.16. The first and third layers together were not run.
- **The adapter-off control.** A third setting, on `block_2`, applied nothing in Diffusers' code: SDXL's third upsampling block has no attention layers, so Diffusers dropped the entry without an error and set every adapter layer to 0. Those images are SDXL with the adapter off, and the study measures the other one-layer settings against them. This rests on the library's code (the Colab version was not logged); by eye, the images are consistent with it. No image of the cat prompt was made with every adapter scale set to 0 directly, and seed 456 has no adapter-off image.
- **By eye, a sunset prompt and the photo trade places within one step.** With "a beautiful sunset over the ocean" and the photo, the picture changes from the prompt's scene to the photo's objects between scales 0.4 and 0.6, one step of that sweep; a finer sweep would show how sharp the change is.
- **Seeds.** Every repeat of a setting with the same seed gave a byte-identical file, for images and clips alike, within each group's one session on its GPU. Across eight seeds, by eye, GA18B's flat-lays show different objects and GA18C's cat changes pose and frame. No measure here ranks which setting varies more with the seed.
- **Bark.** Over the 28 calls after the first, generation time is 0.14 s plus 2.31 s per second of audio (R² 0.9996), or about 0.43 times real time on that GPU. One 17-word text gave clips from 7.427 to 12.933 s long across five seeds, with RMS levels that differ by a factor of 6.2. In the round trip, Whisper-medium wrote "How are you?" for "Hello, how are you?" (1 word error against 4 reference words, WER 0.250), made 3 word errors against 13 in the technical sentence (WER 0.231), and transcribed the proper-noun sentence exactly. Listening to those two clips shows which model made each error: Bark left out "Hello", and the technical clip says "input tensors" and "learned filters", so Whisper misheard both.

The submitted report described a result for the `block_2` setting, ranked the settings' sensitivity to the seed by how much their generation time varied, and called Bark non-deterministic. The paper reports the `block_2` images as the adapter-off control, describes the saved images instead of ranking the settings, and finds that a text and seed repeat the same file.

## Run it

A CUDA GPU is recommended, and the logged runs used one. Without CUDA, `kamp_hw13.py` falls back to the CPU, with SDXL in float32 instead of half precision. The model weights, MINDS-14, and the two reference images download on first use. From this folder:

```bash
pip install -r requirements.txt
python hw13_scripts/kamp_hw13.py              # groups A (SDXL + IP-Adapter), B (speech recognition), and C (Bark)
python hw13_scripts/hw13_output_measures.py   # image and Bark measures from the saved outputs
python hw13_scripts/hw13_figure_gen.py        # figures from the saved outputs
```

- **Where the logged results came from:** the two Colab notebooks in `hw13_scripts/notebooks/`, one for the images and one for Bark, with an earlier version of the code. The logged Bark run used the notebook's own copy of the Group C code, which makes the same calls as `kamp_hw13.py`'s without the checkpointing; run from this repository, the notebook uses `kamp_hw13.py`'s `run_group_c` instead, because this `kamp_hw13.py` defines `_select_best_group_b_asr_model`. The notebooks read the project folder from `PROJECT_DIR`: set that environment variable, or edit its default at the top of each notebook (`/content/drive/MyDrive/generative-ai-studies/ip-adapter-study`). The saved outputs still show the original Drive paths.
- **The round-trip recognizer:** the Bark group picks it from the speech recognition group's results in this folder, which a full run writes first. Run alone from this repository, where those results are not kept, it uses Whisper-medium, the model the logged run used.
- **A run writes into this folder:** `kamp_hw13.py` appends rows to the committed CSVs in `hw13_experiments/`, overwrites images and clips of the same name, and writes its log to `hw13_printouts/kamp_hw13_execution_log.txt`. Run it in a separate copy, or move the committed results aside first.
- **`hw13_output_measures.py`** reads the saved images, clips, and reference images under `hw13_experiments/` (or `--experiments-dir`) on a CPU and overwrites the six CSVs in `hw13_experiments/measures/` (or `--out-dir`). It stops if any saved image is missing; this repository keeps none of them.
- **`hw13_figure_gen.py`** writes each figure next to its experiment's outputs in `hw13_experiments/`, and only after every figure is made does it copy them all to `hw13_reports/figures/` and `hw13_reports/latex/figures/`. Without the speech recognition CSV, as in this repository, it skips the recognition figures (15 to 19) and the two cross-method figures (28 and 29). Without the saved images and clips, it writes 20 figures into `hw13_experiments/exp*/`, some with gray "Missing" panels, and then stops at figure 26 with a `FileNotFoundError`, because that figure reads Bark's seed clips, so it copies none.

The repository keeps the logged results (`hw13_experiments/exp*/`), the measures (`hw13_experiments/measures/`), the image and Bark run logs (`hw13_printouts/`), and two figures that the paper crops (`hw13_reports/figures/exp1_baseline_gallery.png` and `ga18b_scale_sweep_grid.png`). The generated images and clips are not in the repository. Two results keep a speech recognition entry from the shared baseline run: the GA19B row of `exp1_baselines.csv` and its panel in `exp1_baseline_gallery.png`. Group B's speech recognition results, Experiment 5, are in the speech study's `hw13_experiments/exp5_ga19b_asr/`.

## Credits

Parts of the code follow chapters 8 and 9 of *Hands-On Generative AI with Transformers and Diffusion Models* by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker (O'Reilly). Copyright 2025 Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, 978-1-098-14924-6.

## License

The code is under the MIT License. Stable Diffusion XL, IP-Adapter, Whisper, wav2vec 2.0, Bark, and MINDS-14 download at run time under their own licenses. The images were made with Stable Diffusion XL Base 1.0, whose CreativeML Open RAIL++-M license's use restrictions apply to its outputs.

## Known issues

Known issues for this study are listed in the repository's [`KNOWN-ISSUES.md`](../KNOWN-ISSUES.md#x-ip-adapter-settings-on-sdxl-and-bark-text-to-speech).
