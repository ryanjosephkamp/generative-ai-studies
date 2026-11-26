# Known issues

This file lists known and potential problems in the twelve studies in this repository: a claim that may be stronger than its evidence, a result that depends on a choice the text doesn't state, or something that can't yet be reproduced from this repository. They were found in reviews after release. Each entry says what was observed, where, and its status. An entry marked "potential" has not been rerun.

I'm working through them as time allows. A fixed entry stays here with the commit that fixed it.

Each study has its own section, in the order of the course book's chapters; paths in a section are relative to that study's folder, and `docs/` is the course book's site. A study with no section has nothing listed. If you find something else, please [open an issue](https://github.com/ryanjosephkamp/generative-ai-studies/issues).

## I. Training choices for a convolutional autoencoder on MNIST

[`conv-autoencoder-optimization-study`](conv-autoencoder-optimization-study/)

### Claims and wording

#### KI-01. The latent-size ratios count numbers, not storage

- **Status:** fixed November 26, 2026, in [`d8b661d`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/d8b661d4d954144855f7b1ff8d27527208c31d9a).
- **Where:** `paper/sections/exp3.tex:21` (Experiment 3, "Latent size"); `chapter/chapter.md:86`; `docs/conv-autoencoder-optimization-study/index.html:94`; the ratios come from `paper/make_numbers.py:196`. The same wording is in `autoencoder-vs-unet/paper/sections/setup.tex:4`.
- **Observed:** The paper, chapter, and site said the 2-, 8-, and 16-number codes "compress the 784 pixels by 392:1, 98:1, and 49:1." `make_numbers.py` computes these as 784 divided by the code length, so they compare how many values the image and the code hold. No quantization, bit rate, or file size was measured, and the reconstructions are lossy (test MSE 0.0444, 0.0214, and 0.0141), so a reader could take the ratios as storage savings that the study does not show. The autoencoder-vs-unet study described its 2-value codes the same way (512:1). Both now say how many times fewer numbers the codes hold than the image has pixels.
- **Affects:** The sentence in `exp3.tex:21`, `chapter.md:86`, and the site, and the clause in autoencoder-vs-unet `setup.tex:4`. No number changes.
- **To check:** Read `paper/sections/exp3.tex:21` and `chapter/chapter.md:86` in conv-autoencoder-optimization-study, and `autoencoder-vs-unet/paper/sections/setup.tex:4`; the ratios come from `paper/make_numbers.py:196`.

#### KI-02. The batch-size comparison also changes batch normalization, which the paper does not name

- **Status:** fixed November 26, 2026, in [`d8b661d`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/d8b661d4d954144855f7b1ff8d27527208c31d9a).
- **Where:** `paper/sections/exp1.tex:10` (Experiment 1) and `limitations.tex:6`; `background_scripts/GA4E.py:22` and `:63-65`; `scripts/kamp_hw4_1.py:46`; `chapter/chapter.md:43`; `docs/conv-autoencoder-optimization-study/index.html:73`.
- **Observed:** Experiment 1 said the batch-size gap cannot be separated from the number of updates (235 at batch size 256 against 938 at 64), and the limitations add that the learning rate was not scaled. The course model it trains has batch normalization after every convolution and transposed convolution, including the output layer, so batch size also sets how many images each layer's training-time normalization statistics come from. The paper, chapter, and site did not list this as a third difference between the runs. Experiment 1, the chapter, the site, and the README now name it; the limitations list still names the updates and the learning rate only.
- **Affects:** The sentence in `exp1.tex:10`, `chapter.md:43`, and the site, and `README.md:21`. No number changes.
- **To check:** Open `background_scripts/GA4E.py` (conv_block and conv_transpose_block), then read `paper/sections/exp1.tex:10` and `chapter/chapter.md:43`.

### Methods and results

#### KI-03. Experiment 3 has no reference score at the same code sizes

- **Status:** open since November 25, 2026. Confirmed from the committed files; not rerun.
- **Where:** `paper/sections/exp3.tex:21` and Table III (`paper/table_exp3.tex`); `results/exp3_20260123_175305/experiment3_results_20260123_175305.csv`; `chapter/chapter.md:86`.
- **Observed:** Every Experiment 3 test MSE is compared with other runs of the same network or with the mean of its replicates; the paper gives no reference that uses a simple linear code at the same sizes, and the results file holds only the 16 network runs. Computed after release: PCA fitted on the 60,000 training images (28 by 28, pixels in [0, 1]) gives a test MSE of 0.0557, 0.0374, and 0.0269 at 2, 8, and 16 components, and the mean training image 0.0675. The one-epoch network's 0.0444, 0.0214, and 0.0141 are lower at every size.
- **Affects:** No stated number changes. A PCA and mean-image row beside the Experiment 3 table would give the latent-size paragraph (`paper/sections/exp3.tex:21`, `chapter/chapter.md:86`) a scale.
- **To check:** Search the study for "PCA" or "mean image" (no matches). Fit PCA on the MNIST training images and score the 10,000 test images; a CPU takes seconds.

## III. Autoencoder, VAE, and a UNet without skip connections on MNIST

[`autoencoder-vs-unet`](autoencoder-vs-unet/)

### Claims and wording

#### KI-04. The header of `models.py` does not mention the bottleneck model added in November

- **Status:** fixed November 26, 2026, in [`f3f92e9`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/f3f92e944786de88a25d75dee2a9c2fdfa23d11a).
- **Where:** `hw8_scripts/hw8_implementation/models.py:1-16` (the module docstring) and the class at `:327`.
- **Observed:** The module docstring, dated February 10, 2026, listed the autoencoder, the VAE, and the UNet with and without skip connections. The file also defines UNetNoSkipLatent, the UNet with a 2- or 16-value bottleneck used in the November 2026 follow-up runs, which the docstring did not list. The docstring now lists it.
- **Affects:** Only the docstring. No result changes.
- **To check:** Open `models.py`: line 15, in the module docstring, lists UNetNoSkipLatent.

### Methods and results

#### KI-05. Scored outputs are not clipped to the image range, and clipping removes the standard-SSIM reversal

- **Status:** open since November 25, 2026. Rescored on a CPU from the committed weights; the study's scripts and text not yet updated.
- **Where:** `hw8_scripts/hw8_implementation/unet_skip_study.py:486-493` (clean scoring) and `:350-415` (the metrics), and `hw8_scripts/hw8_implementation/models.py` (each UNet ends in SiLU); the reversal is stated in `paper/sections/study.tex:9`, `paper/sections/limitations.tex:9`, `chapter/chapter.md:56`, and `docs/autoencoder-vs-unet/index.html:74` and `:76`.
- **Observed:** The UNets end in a convolution followed by SiLU, so their outputs aren't bounded to [0, 1]; the study scores them raw, while its figures clip them for display (`hw8_scripts/hw8_implementation/unet_study_figures.py:65`). Rescored on a CPU from the 13 committed weight files (raw scores matching the recorded ones to within 1e-6 in MSE and 1.3e-4 in SSIM), 27% to 54% of output pixels are below 0 (the lowest about -0.23) and up to 3.3% above 1. Clipped to [0, 1], seed-mean clean MSE falls from 0.000910 to 0.000688 with skips and from 0.001821 to 0.001611 without, so the skip-free-to-skip ratio rises from 2.00 to 2.34. Clipped standard SSIM is 0.957, 0.980, and 0.970 with skips against 0.951, 0.961, and 0.922 without: the model with skips is higher at all three seeds, where raw scoring puts the skip-free model higher at two.
- **Affects:** The caveat that "by the standard SSIM, the skip-free UNet scores higher at 2 of the three seeds" and that "the cause was not isolated" (paper, chapter, and site), and the clean-input MSE and SSIM values in the paper's study table (`study.tex`), the README, the chapter, and the site, which would all change if outputs were clipped before scoring. The ranking of the models by MSE does not change.
- **To check:** Add `.clamp(0, 1)` to the model outputs before the clean metrics in `unet_skip_study.py`'s scoring and rescore the committed weights (`hw8_experiments/unet_skip_study_20261111/units/*/model.pt`) on the 10,000 test images; a CPU is enough.

#### KI-06. The model comparison has no reference without a trained model, and on 30%-noise input the autoencoders score worse than the noisy image

- **Status:** open since November 25, 2026. Confirmed from the committed files; not rerun.
- **Where:** `paper/sections/original.tex:2-11` and Table II (`paper/table_same.tex`); Table IV (`paper/table_study.tex`); `hw8_experiments/unet_skip_study_20261111/summary.csv`; `hw8_scripts/hw8_implementation/unet_skip_study.py:498-520` (the reference unit).
- **Observed:** Every clean and 30%-noise MSE in the paper's tables compares trained models with each other; `summary.csv` and the script's reference unit have no row for a reference that uses no trained model. Computed after release with the script's own data preparation (32 by 32, `make_noisy`), on the 10,000 test images: the mean training image scores 0.0568 against the clean images, an all-zero image 0.1028, and the 30%-noise input returned unchanged 0.0273. The 2-value models' clean scores (0.0282 for the autoencoder, 0.0284 for the VAE, and 0.0326 for the 2-value UNet) are about half the mean image's. On 30%-noise input, the autoencoder (0.0454), the VAE (0.0576), and the 2-value UNet (0.0322) all score worse than leaving the noise in (0.0273). The paper says the autoencoder's and VAE's 30%-noise scores are not a matched task, but not that they are worse than the unchanged input.
- **Affects:** No stated number changes. The 30%-noise column of the paper's tables and the README would read differently with the unchanged-input reference beside it, and the clean column with the mean-image reference.
- **To check:** Search the paper, README, and chapter for a mean-image or unchanged-input score (none). Both references take a few seconds on a CPU with `hw8_scripts/hw8_implementation/unet_skip_study.py`'s data preparation and `make_noisy`.

## IV. Training a butterfly diffusion model from 51 to 60 epochs

[`diffusion-model-epoch-study`](diffusion-model-epoch-study/)

### Claims and wording

#### KI-07. The summary gives only the sign test for the first-epoch effect

- **Status:** fixed November 26, 2026, in [`d8b661d`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/d8b661d4d954144855f7b1ff8d27527208c31d9a).
- **Where:** `paper/sections/abstract.tex:1`; `chapter/chapter.md:37`; `docs/diffusion-model-epoch-study/index.html:63`; all three tests are in `paper/sections/loss.tex:21`.
- **Observed:** In 8 of the 9 runs with two or more epochs, the first epoch's loss is above the mean of the rest of the run (mean difference 0.0011, 95% interval 0.0002 to 0.0021). The sign test gives p = 0.039, a one-sample t test p = 0.027, and the Wilcoxon signed-rank test p = 0.098. The abstract, the chapter, and the site quoted only the sign test. The body of the paper gives all three and explains why the rank test is weaker: the one run in the other direction has the second-largest difference. The abstract, the chapter, and the site now give the Wilcoxon test's p = 0.098 beside the sign test's.
- **Affects:** The parenthetical in `abstract.tex:1`, `chapter.md:37`, and the site. No number changes.
- **To check:** Read `paper/sections/abstract.tex:1` and `chapter/chapter.md:37`; all three tests are in `paper/sections/loss.tex:21`.

### Reproducibility

#### KI-08. The training scripts do not pin the butterfly dataset's revision

- **Status:** open since November 25, 2026. Confirmed from the committed files; not rerun.
- **Where:** `hw7_scripts/kamp_hw7.py:252`; `hw7_scripts/kamp_hw7_colab.ipynb` (the dataset cell); `paper/sections/references.tex:13`; `reproducibility.tex:3`.
- **Observed:** Both `kamp_hw7.py` and the notebook load huggan/smithsonian_butterflies_subset with no revision. The paper cites revision 3cdedf8, the latest as of November 13, 2026, and says the reported run recorded none. A new run of either script uses whatever revision is current on the Hub.
- **Affects:** No reported number. A rerun could train on different images if the dataset changes; the fix is to pass the full revision hash to load_dataset.
- **To check:** `grep -n load_dataset hw7_scripts/kamp_hw7.py hw7_scripts/kamp_hw7_colab.ipynb`.

## VI. Parameter sweeps for five Stable Diffusion control methods

[`ldm-control-study`](ldm-control-study/)

### Reproducibility

#### KI-09. A rerun of sweep 3E would again overwrite 8 of its 10 images

- **Status:** open since November 25, 2026. Confirmed from the committed files; not rerun.
- **Where:** `hw12_scripts/kamp_hw12.py:328-340`; `hw12_scripts/hw12_experiment_runner.py:68`; `hw12_experiments/exp3_ga17b_inpainting/exp3_ga17b_inpainting.csv` (rows with sub_experiment 3e); `paper/sections/inpainting.tex:7` and `limitations.tex:6`.
- **Observed:** Sweep 3E runs five prompts at two seeds, all with the same sub_experiment label, and the image file name is built from that label, the strength, the steps, and the seed, not the prompt. Each prompt's image therefore overwrites the previous one at the same seed: the March log has 10 rows for 3E but only 2 distinct image paths. The paper reports the 8 lost images and leaves 3E out, but the script in the repository still names the files this way, so a rerun loses the same 8 images. No other March sweep has this collision.
- **Affects:** No reported number. Any rerun of sweep 3E with `kamp_hw12.py`; giving each prompt its own label (for example 3e_p0 to 3e_p4) would keep all ten images.
- **To check:** In `exp3_ga17b_inpainting.csv`, count the 3e rows and their distinct image_path values; read `kamp_hw12.py:328-340` and `hw12_experiment_runner.py:68`.

## VII. Text-to-audio latent diffusion: AudioLDM 2, AudioLDM, and MusicLDM

[`latent-diffusion-audio-music-study`](latent-diffusion-audio-music-study/)

### Claims and wording

#### KI-10. The README's summary leads with the test that ignores the seed pairing

- **Status:** fixed November 26, 2026, in [`d8b661d`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/d8b661d4d954144855f7b1ff8d27527208c31d9a).
- **Where:** `README.md:3` (first paragraph), against `README.md:34` and the paper's Statistics subsection (`paper/sections/setup.tex:38`); the seed-blocked ANOVA is computed in `paper/make_numbers.py`.
- **Observed:** The README's first paragraph said only that the prompt was the only setting whose effect on the spectral centroid had a one-way ANOVA p below 0.05 after Holm adjustment. The paper notes that the one-way ANOVA treats each sweep's 15 clips as independent, although the same three seeds recur at every setting. With the seed as a block, guidance also falls below 0.05 after Holm adjustment for AudioLDM 2 (p 0.00012, against 0.067 one-way) and for MusicLDM (p 0.0089, against 1.0 one-way). Steps and length stay above 0.05 under every test. The README gives the blocked values in its Results list (line 34), and the chapter gives them too; the first paragraph now adds the blocked result for guidance.
- **Affects:** The summary sentence in `README.md:3`. The abstract states the one-way result first, but it gives AudioLDM 2's blocked value in the next sentence. No number changes.
- **To check:** Read `README.md:3` and compare it with `README.md:34` and with `gd_a2_c_pbh` and `gd_m_c_pbh` in `paper/numbers.tex`.

### Methods and results

#### KI-11. The five prompts differ in several ways at once, and an unused complexity label in the results is inconsistent

- **Status:** fixed November 26, 2026, in [`69817c1`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/69817c1dbda2ee94d4db1b5cf2dc3bf326987078).
- **Where:** The prompt sweep (Exp 4): `paper/sections/setup.tex:16` and `paper/sections/results.tex:23-25`; the `prompt_complexity` column of `hw15_experiments/group_a_audio_diffusion/exp4_prompt_variation/exp4_prompt_variation.csv`; `hw15_scripts/implementation_scripts/hw15_experiment_runner.py:821-828`; `hw15_scripts/implementation_scripts/hw15_figure_gen.py:476-488`.
- **Observed:** The five prompts change genre, instruments, and length together, from the single word "Music" to a 12-word jazz prompt, so the sweep can show that these five prompts move the centroid, not which of those attributes does. The paper reports the means per prompt and doesn't attribute the effect, but it also didn't say that the design can't separate them. The result files carry a `prompt_complexity` label (Minimal for "Music", 9 rows; Medium for the techno and ambient prompts, 18; High for the jazz and rock prompts, 18) that the paper, README, and chapter never use. `hw15_figure_gen.py` labeled the ambient prompt "High" in the Exp 4 spectrogram panel (not committed; it needs the audio), where the runner and the CSV say "Medium". The paper, the README, and the chapter now say that the prompts differ in genre, instruments, and length at once, and the figure script labels the ambient prompt "Medium".
- **Affects:** The sentence in `paper/sections/results.tex:23`, `README.md:33`, `chapter/chapter.md:58`, and the site, and lines 477 and 487 of `hw15_figure_gen.py`. No number changes.
- **To check:** Read `paper/sections/results.tex:23`, the `prompt_tag` and `prompt_complexity` columns of `exp4_prompt_variation.csv`, and `hw15_figure_gen.py` lines 477 and 487.

### Reproducibility

#### KI-12. The AudioLDM 2 and AudioLDM checkpoints are not pinned to a Hub revision

- **Status:** open since November 25, 2026. Confirmed from the committed files; not rerun.
- **Where:** `hw15_scripts/implementation_scripts/kamp_hw15.py:40-66` (`PIPELINE_CONFIGS`) and `hw15_scripts/implementation_scripts/hw15_experiment_runner.py:88-91` (`load_pipeline`); the paper's Runs subsection (`paper/sections/setup.tex:34`) and `README.md:16`.
- **Observed:** Only the MusicLDM entry in `PIPELINE_CONFIGS` names a Hub revision. `load_pipeline` passes `revision=cfg.get("revision")`, which is `None` for `cvssp/audioldm2-music` and `cvssp/audioldm-s-full-v2`, so a rerun loads whatever revision the Hub serves that day. The paper said that the April run logged neither the GPU type nor the library versions, and that MusicLDM's April revision wasn't logged; it didn't say that the revisions behind the April AudioLDM 2 and AudioLDM rows are also unknown, or that the code leaves those two checkpoints unpinned. The paper, the README, and the chapter now say both (November 26, 2026, in [`69817c1`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/69817c1dbda2ee94d4db1b5cf2dc3bf326987078)); the code is unchanged, so a rerun of those two still loads the Hub's current revision.
- **Affects:** Any rerun of the AudioLDM 2 and AudioLDM rows. The description of the runs now says it (`paper/sections/setup.tex:5` and `:34`, `README.md:16`, and `chapter/chapter.md:7`). No reported number changes.
- **To check:** Open `kamp_hw15.py:40-66` and `hw15_experiment_runner.py:88-91`.

#### KI-13. The length sweep records failed calls as zero-valued rows and marks them done

- **Status:** open since November 25, 2026. Confirmed from the committed files; not rerun.
- **Where:** `hw15_scripts/implementation_scripts/hw15_experiment_runner.py:445-467` (`run_experiment_loop`) and `:1041-1045` (`run_duration_experiment`); `hw15_scripts/implementation_scripts/hw15_data_utils.py:60-75` (`init_csv`); `hw15_experiments/group_b_duration_seed_cross/exp5_duration/exp5_duration.csv`.
- **Observed:** Exp 5 is the only experiment that runs its loop with `catch_errors=True`. When a pipeline call raises, the loop writes a result row with RMS 0, spectral centroid 0, generation time 0, and sample count 0, adds the call's label to the completed list, and saves it in the checkpoint, so a restart skips it. `init_csv` keeps an existing CSV, so such rows are appended to the committed `exp5_duration.csv`. The paper says the runner can't run AudioLDM 2 under the pinned versions; Exp 5 runs AudioLDM 2 first, so a full Group B run under those versions would add 15 such rows before Exp 6, which doesn't catch errors, stops. The committed result files hold no zero-valued rows, so no reported number is affected.
- **Affects:** Reruns of Group B (`group_b_full.ipynb`, or `kamp_hw15.py --group b --mode full`). No reported number.
- **To check:** Read `run_experiment_loop` (lines 433 to 467) and the `catch_errors=True` call at line 1044; search the file for `catch_errors`.

## IX. Does CLIP score more specific true captions higher?

[`clip-experiment`](clip-experiment/)

### Claims and wording

#### KI-14. The "prior-corrected cosine" is a centering over the 95 study photos, not a text prior

- **Status:** fixed November 26, 2026, in [`d8b661d`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/d8b661d4d954144855f7b1ff8d27527208c31d9a).
- **Where:** `README.md:27`; the Measures subsection (`paper/sections/methods.tex:36`) and `paper/sections/results.tex:26`; `study/score.py:19-22` and `:100-111`.
- **Observed:** The measure is the true caption's cosine to its photo minus that caption's mean cosine over all 95 study photos, the caption's own photo included (`score.py:110`). The paper defines it this way. The name, and the docstring in `score.py`, which said it "removes the caption's text-only prior", suggested a correction for how likely the caption is on its own; a mean over these 95 photos only approximates that, and its value depends on which photos are in the pool. The README used the name without the definition. It now gives the definition, own photo included, and the docstring calls the mean a stand-in for a text-only prior; the name is unchanged.
- **Affects:** The definition in `README.md:27` and the docstring in `study/score.py`. No number changes.
- **To check:** Read `prior_corrected` in `study/score.py` (lines 100 to 111) and compare it with `README.md:27`.

#### KI-15. "Underconfident" is stated for all five measured cells; in two, the gap is within the noise

- **Status:** fixed November 26, 2026, in [`d8b661d`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/d8b661d4d954144855f7b1ff8d27527208c31d9a).
- **Where:** The abstract, the calibration paragraph of Results (`paper/sections/results.tex:61`, with Table V), the Conclusion (`paper/sections/conclusion.tex:3`), `README.md:37`, and `chapter/chapter.md:128`; data in `study/results/scores/per_photo.csv` and `study/results/tables/calibration.csv`.
- **Observed:** These five places said the models were underconfident in all five cells where calibration was measured (all near-arm cells at L3 or L4). The support given is that mean confidence is below accuracy in each and that every fitted temperature is below 1; intervals are given for the ECE, not for the gap between accuracy and confidence. Bootstrapping that gap over photos (10,000 resamples, stratified by category) gives ViT-B/32 L4 +0.112 [0.056, 0.165], ViT-L/14 L3 +0.020 [−0.030, 0.067] (55 of 59 right, mean confidence 0.912), ViT-L/14 L4 +0.099 [0.042, 0.154], OpenAI L3 +0.128 [0.074, 0.181], and OpenAI L4 +0.059 [−0.023, 0.138], so zero is inside the interval in two cells. The fitted temperature is below 1 in every cross-validation fold of all five cells (0.30 to 0.78), which points the same way but has no interval. In the ViT-L/14 L3 cell, temperature scaling lowers the ECE but raises the Brier score (0.0493 to 0.0504); the text quoted only the ViT-L/14 L4 Brier score, which falls (0.097 to 0.082). The five places now say that mean confidence was below accuracy; the Results paragraph, the README, and the chapter add that the gap has no interval, and the Results paragraph gives both Brier scores.
- **Affects:** The five places, and the Brier clause in `paper/sections/results.tex:61`. No reported number changes; the intervals above are not in the study.
- **To check:** From `study/results/scores/per_photo.csv` (arm `near`, variant `plain`), compute mean `top1` minus mean `top_prob` per model and level, with a bootstrap over photos; read `brier`, `brier_ts`, `temperature_min`, and `temperature_max` in `study/results/tables/calibration.csv`.

#### KI-16. The result for the 16 captions with a wrong detail is computed but not reported

- **Status:** fixed November 26, 2026, in [`d8b661d`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/d8b661d4d954144855f7b1ff8d27527208c31d9a).
- **Where:** "Captions that did not fit" in the section on the original experiment (`paper/sections/original.tex:14`), `README.md:14`, and the chapter's bullet (`chapter/chapter.md:22`); `paper/numbers.tex` (`o_det_wins`, `o_det_p1`); the labels in `paper/make_numbers.py:43-57`.
- **Observed:** The section said that, on the paper's labels, 24 of the 100 position-1 captions name a subject not in the photo and 16 more get a stated detail wrong. It gave the result for the 60 fitting rows (38 wins, mean probability 52.6%) and the 24 wrong-subject rows (3 wins, 12.5%), but not for the 16 detail-wrong rows, so the stated wins added to 41 of the 42. `paper/numbers.tex` computes them (`o_det_wins` = 1, `o_det_p1` = 15.8), and neither the paper, the README, nor the chapter printed them. Recomputed from `results/results.csv` with the typed labels: 1 win in 16, mean position-1 probability 15.8%, close to the wrong-subject rows. Like the rest of the split, this rests on labels made after the scores were seen. The paper, the README, and the chapter now give it.
- **Affects:** `paper/sections/original.tex:14`, `README.md:14`, and `chapter/chapter.md:22`. No printed number changes.
- **To check:** Read `paper/sections/original.tex:14`, then `o_det_wins` and `o_det_p1` in `paper/numbers.tex`, or count Prompt 1 wins in `results/results.csv` for the `DETAIL_WRONG` set in `paper/make_numbers.py`.

### Methods and results

#### KI-17. The subordinate level mixes kinds of step, and its photos are spread unevenly across categories

- **Status:** fixed November 26, 2026, in [`69817c1`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/69817c1dbda2ee94d4db1b5cf2dc3bf326987078).
- **Where:** Captions and the L3 contrasts: `paper/sections/methods.tex:7`, `paper/sections/results.tex:29`, and the L3 item of Limitations (`paper/sections/discussion.tex:11`); `README.md:22`; `study/captions.csv`; `study/results/scores/per_photo.csv`.
- **Observed:** The paper defines L3 as the subordinate level and reports that 16 of the 59 L3 captions name a particular place, product, or object, and that without them, ViT-L/14's L3−L2 step falls from +1.49 to +0.75. Two more L3 captions give the animal's sex rather than a kind ("a male lion" under "a lion", and "lionesses" under "lions"; the `notes` column of `captions.csv` says so). L3 exists for all 10 animal photos and 9 of 10 architecture photos, but for 3 of 10 sports, 3 of 8 technology, and 4 of 10 instrument photos. ViT-L/14's L3−L2 margin change, averaged within categories (fixed arm, plain captions), runs from +0.06 for food (6 photos) and +0.20 for instruments (4) to +2.65 for clothing (5) and +3.64 for space (6), and 14 of the 59 photos have a negative change. The paper said that category differences are not tested and that the named captions sit mostly in three categories; it didn't give the L3 coverage by category or mention the two captions that give sex. The paper now gives the range per category (3 to 10 photos) and the two captions, and the README gives the whole breakdown; the category means above are still not in the study.
- **Affects:** `paper/sections/methods.tex:7`, the L3 item of Limitations (`paper/sections/discussion.tex:11`), `README.md:22`, `chapter/chapter.md:49`, and the site. No reported number changes; the paper prints three new counts from `study/captions.csv` (`l3_cat_lo`, `l3_cat_hi`, and `n_l3_sex` in `paper/numbers.tex`).
- **To check:** Read `paper/sections/methods.tex:7` and `paper/sections/discussion.tex:11`, then count photos with an L3 by `category` in `study/captions.csv` and read its `notes` column.

#### KI-18. The paper doesn't say the photos may be in the models' training data

- **Status:** fixed November 26, 2026, in [`69817c1`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/69817c1dbda2ee94d4db1b5cf2dc3bf326987078).
- **Where:** Photos and Models (`paper/sections/methods.tex` lines 4 and 14) and the Photos and Provenance items of Limitations (`paper/sections/discussion.tex` lines 12 and 15); the `url` column of `study/photos.csv`.
- **Observed:** All 100 photos are public Unsplash images (`photos.csv` lists their `images.unsplash.com` addresses). The two LAION checkpoints were trained on LAION-2B, a set of image-text pairs collected from the web, and OpenAI's checkpoint on its own web-collected pairs. The paper discussed the LAION-5B takedown but didn't say whether these photos, or text that came with them on the web, could have been in any checkpoint's training data, and that was not checked. If they were, the scores could partly reflect pairs seen in training, and how that would bear on the specificity steps is unknown. The Models paragraph, the README, and the chapter now say that the photos may be in any of the three models' training data and that this was not checked.
- **Affects:** The Models paragraph (`paper/sections/methods.tex:14`), `README.md:21`, `chapter/chapter.md:48`, and the site. No number changes; whether the photos were in the training data is still not known.
- **To check:** Read `paper/sections/methods.tex:14`, `README.md:21`, and `chapter/chapter.md:48`; see the `url` column of `study/photos.csv`.

## X. IP-Adapter settings on SDXL and Bark text-to-speech

[`ip-adapter-study`](ip-adapter-study/)

### Claims and wording

#### KI-28. The README gave the range over every setting with the middle layer as the middle layer's alone

- **Status:** fixed November 26, 2026, in [`69817c1`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/69817c1dbda2ee94d4db1b5cf2dc3bf326987078).
- **Where:** `README.md:24`; Table II (`paper/table_blocks.tex`) and `mid_lo`, `mid_hi`, `hist_mid_lo`, and `hist_mid_hi` in `paper/make_numbers.py` (lines 396 to 402).
- **Observed:** The README said that with the adapter only on the middle attention layer of the first upsampling block, the change from the adapter-off image is 34.8 to 43.1 and the overlap with the painting is 0.34 to 0.45. Those are the ranges over every 3A setting that includes the middle layer at scale 1.0, as the paper (`paper/sections/layers.tex:16`) and the chapter give them; the middle layer alone changes the image by 40.43 and 34.76 at seeds 42 and 123, with an overlap of 0.34 and 0.36 (Table II). The README now gives them as the ranges over the settings with the middle layer at scale 1.0, alone or with the block's other layers.
- **Affects:** `README.md:24` only. No number changes.
- **To check:** Read Table II's "Layer 2 only" row and the rows with layer 2 in `paper/table_blocks.tex`, then `mid_lo` to `hist_mid_hi` in `paper/make_numbers.py`.

### Methods and results

#### KI-19. The layer comparison has no directly set adapter-off image and skips the first-and-third-layer pattern

- **Status:** fixed November 26, 2026, in [`69817c1`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/69817c1dbda2ee94d4db1b5cf2dc3bf326987078).
- **Where:** `hw13_experiments/exp3_ga18c_blocks/exp3_ga18c_blocks.csv` (sub-experiments 3a and 3b); Table I (`paper/table_runs.tex:9`, "6 patterns"); Table II and Section "One attention layer" (`paper/sections/layers.tex:5`, `:9`, and `:16`); `paper/sections/limitations.tex:8`; `README.md:24-25`.
- **Observed:** Experiment 3A turns the adapter on in six of the eight on/off patterns of the first upsampling block's three attention layers ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], and [1, 1, 1]) at seeds 42, 123, and 456. The pattern [1, 0, 1], the first and third layers without the middle one, was not run. The only adapter-off images of the cat prompt are 3B's two `block_2` images, at seeds 42 and 123, which are off because Diffusers drops a block that has no attention layers, as the paper states. No image was made with the adapter's scale set to 0 directly, so that reading of the code was not checked against a direct off image at the same seeds, and seed 456 has no off image. The paper, the README, and the chapter now say that [1, 0, 1] was not run and that no image of the cat prompt was made with every adapter scale set to 0.
- **Affects:** `paper/sections/layers.tex:16`, the adapter-off item of Limitations (`paper/sections/limitations.tex:8`), `README.md:24` and `:25`, `chapter/chapter.md:63` and `:76`, and the site. No number changes; Table II's "change from off" columns and the change of 34.8 to 43.1 in `README.md:24` are still measured against the `block_2` images.
- **To check:** Read `paper/sections/layers.tex:16` and `paper/sections/limitations.tex:8`, then list `block_level_scale_config` with `seed` for sub-experiments 3a and 3b in `exp3_ga18c_blocks.csv`.

### Reproducibility

#### KI-20. The image notebook's check cell asserts a dry-run notebook that is not in the repository

- **Status:** fixed November 26, 2026, in [`f3f92e9`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/f3f92e944786de88a25d75dee2a9c2fdfa23d11a).
- **Where:** `hw13_scripts/notebooks/group_a_full.ipynb`, the verification cell (the seventh cell).
- **Observed:** The cell's first check was `assert (NB_DIR / 'group_a_dry_run.ipynb').exists(), 'FAIL: Dry-run notebook missing'`. `hw13_scripts/notebooks/` holds only `group_a_full.ipynb` and `group_c_full.ipynb`, so after a full run from this repository, the cell stopped at that assertion before its checks of the saved images, and "Run all" stopped before the two cells that zip and download the results. Image generation, in the cell before it, was not affected. The assertion is removed, and the cell's message now names one notebook.
- **Affects:** No result. Only a rerun through the notebook, which `README.md:43` points to.
- **To check:** Read the first lines of the notebook's verification cell: it checks only `group_a_full.ipynb`.

#### KI-21. Model weights are loaded by name, with no recorded revision

- **Status:** open since November 25, 2026. Confirmed from the committed files; not rerun.
- **Where:** `hw13_scripts/kamp_hw13.py` (lines 59 to 62, 158 to 165, 187 and 188, 459 to 519, and 522 to 544); `README.md:16`; `paper/sections/limitations.tex:10`.
- **Observed:** `kamp_hw13.py` loads `stabilityai/stable-diffusion-xl-base-1.0`, `h94/IP-Adapter` (`sdxl_models/ip-adapter_sdxl.bin`), `suno/bark-small`, and the Whisper models by name. No call passes a revision, and no committed file records which revision of each model the April 2026 runs downloaded. The paper and README say the library versions and the GPU were not logged; they do not say the model revisions were not recorded. The RAG study in this repository loads its models at pinned revisions.
- **Affects:** No number changes. A rerun downloads each model's current revision, which may differ from the one used, so it may not reproduce the committed images, clips, or measures.
- **To check:** `grep -n "from_pretrained\|load_ip_adapter\|pipeline(" hw13_scripts/kamp_hw13.py` and `grep -rn revision hw13_scripts`.

## XI. Hyperparameter sensitivity of a small GPT on held-out text

[`gpt-oat-corpora-study`](gpt-oat-corpora-study/)

### Claims and wording

#### KI-22. The two worst settings behind the top two ranges end at the same unigram level

- **Status:** open since November 25, 2026. Confirmed from the committed files; not rerun.
- **Where:** `paper/sections/sweeps.tex:22` (embedding size), `paper/sections/ranking.tex:24` and `:26`, and `paper/sections/conclusion.tex:3`; `README.md:25` and `chapter/chapter.md:68` ("Embedding size") say the same.
- **Observed:** After 1,000 steps at learning rate 0.001, the 512-wide model's training loss (`train_mean` in `hw10_rerun/analysis/tables/cells.csv`) is 6.329 on Tiny Shakespeare, 6.001 on the King James Bible, and 6.560 on The War of the Worlds, and the runs at learning rate 0.0001 end at 6.324, 6.019, and 6.561. The unigram entropy of each text's training part (GPT-2 tokens; the loss of a model that predicts every token at its overall frequency and ignores context) is 6.315, 5.973, and 6.485 nats. The 512-wide runs' batch loss (`loss_history`) averages 6.41 to 6.44 on Shakespeare at steps 90 to 110 and 6.33 over the last 20 steps (6.01 on the Bible and 6.51 on The War of the Worlds), while the baseline falls to 4.85, 4.54, and 5.11 over the same steps. On Shakespeare and the Bible, the two largest ranges, embedding size (1.267 and 1.139) and learning rate (1.171 and 1.090), are both set by a run that stopped at that level, so both measure how far the baseline got below it.
- **Affects:** The paper says the 512-wide model "underfits after 1,000 steps of this recipe" and "why was not tested", and that 0.0001 "trains slowly in 1,000 steps". Neither says that both runs stop at the text's unigram level, which is why the top two ranges are close on those two texts. Every width shares one constant learning rate, and no run crossed width with learning rate, so the width ranking may reflect that recipe rather than width.
- **To check:** The `n_embd=512` and `learning_rate=0.0001` rows of `cells.csv` and `sensitivity.csv`; the `loss_history` in `hw10_rerun/results/units/<text>/seed<k>/n_embd=512.json`; the unigram entropy from the committed texts with tiktoken's GPT-2 encoding and the split in `hw10_rerun/design.py`.

#### KI-23. The growing gap between held-out and training loss is called the evidence for memorization

- **Status:** fixed November 26, 2026, in [`d8b661d`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/d8b661d4d954144855f7b1ff8d27527208c31d9a).
- **Where:** `README.md:31`; Section "Training length and held-out loss", paragraph "Samples" (`paper/sections/curves.tex:23`); `chapter/chapter.md:42`; the same sentence on the study's site page (`docs/gpt-oat-corpora-study/index.html:62`).
- **Observed:** On The War of the Worlds, the seed-mean gap between held-out and training loss grows from 1.201 at 1,000 steps to 8.611 at 10,000 steps (held-out loss 9.272, training loss 0.661, at 267.7 passes over the training part), and the longest run of words from a 10,000-step sample that appears in its own text is 3, 6, and 7 words on the three texts. A gap that grows while training loss falls shows overfitting: the model fits the training part more closely and the held-out part worse. The text named that gap as the evidence for memorization; the measure closer to memorization is the training loss itself, 0.661 nats per token (a perplexity of about 1.9). The README, the paper, the chapter, and the site now name the training loss as the evidence and the growing gap as overfitting.
- **Affects:** `README.md:31`, `paper/sections/curves.tex:23`, `chapter/chapter.md:42`, and the site. No number changes.
- **To check:** Read those three lines. In `hw10_rerun/analysis/tables/curves.csv`, take the rows with `run` = `max_iters_curve` and `text` = `war_of_the_worlds` and average `heldout_loss`, `train_loss`, and `gap` over the three seeds at steps 1,000 and 10,000.

## XII. Chunking and retrieval settings in a small RAG pipeline

[`rag-oat-study`](rag-oat-study/)

### Claims and wording

#### KI-24. The repository's README calls the RAG study's three texts AI Act documents

- **Status:** fixed November 26, 2026, in [`f3f92e9`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/f3f92e944786de88a25d75dee2a9c2fdfa23d11a).
- **Where:** The repository's root `README.md:19`, against this study's `README.md:1` and `README.md:12` and `paper/sections/methods.tex:14`, and the Chapter XII entry in `docs/index.html`.
- **Observed:** The root README described `rag-oat-study` as "Retrieval-augmented generation on AI Act documents." Two of the study's three documents are AI Act texts (the 2021 proposal and a January 2024 Council text); the third is Egan and Heim's paper on know-your-customer checks for compute providers (arXiv 2310.13625). The study's own README says the original report wrongly called all three AI Act texts, and the site's index describes "the 2021 AI Act proposal and two other documents." The row now reads "Chunking and retrieval settings on two AI Act texts and an off-topic paper."
- **Affects:** The repository's root `README.md:19` only.
- **To check:** Read line 19 of the repository's root `README.md`, and compare it with this study's `README.md:1` and `README.md:12`.

### Reproducibility

#### KI-25. The rerun's answers and retrieved chunks are not in the repository

- **Status:** open since November 25, 2026. Confirmed from the committed files; not rerun.
- **Where:** `hw11_experiments/rerun_20261112/units.csv`; `hw11_rerun/rerun.py:528-544` (the per-answer record); `README.md:54`; `paper/sections/reproducibility.tex:3` and `conclusion.tex:3`.
- **Observed:** `rerun.py` writes one record per answer with the answer, the retrieved chunk indices and scores, and the retrieved chunks' text (`units/<seed>/<document>/<sweep>=<value>/q<i>.json`). The repository keeps `units.csv` (675 rows, 225 per document), which has lengths, mean scores, and times but no answer text, chunk indices, or chunk text, and none of the per-answer records. That holds for the 450 answers about the 2021 proposal and the KYC paper, both public documents, as well as the 225 about the Council text, which is not public.
- **Affects:** No number changes. The rerun's answers cannot be read or scored from this repository, and the next step that `conclusion.tex:3` names, judging the saved chunks against the proposal's articles, cannot be taken from it.
- **To check:** Read the header of `units.csv`, count its rows by `doc_label`, and compare with the fields `rerun.py:528-544` writes.

## Across studies

### Claims and wording

#### KI-26. Five chapter files skip the numbers of live plates they do not link

- **Status:** fixed November 26, 2026, in [`d8b661d`](https://github.com/ryanjosephkamp/generative-ai-studies/commit/d8b661d4d954144855f7b1ff8d27527208c31d9a).
- **Where:** The chapter files of `gpt-oat-corpora-study` (Plate 9), `rag-oat-study` (Plate 2), `ip-adapter-study` (Plate 4), `diffusion-model-epoch-study` (Plate 3), and `clip-experiment` (Plates 4 and 6), against each study's page in `docs/`.
- **Observed:** Each of these studies' site pages has live plates that its chapter file, the version GitHub shows, neither showed nor linked: Plate 9, "How far each setting moves held-out loss" (GPT); Plate 2, "Many short candidates, a few long ones" (RAG); Plate 4, "Which attention layers change the image and its colors" (IP-Adapter); Plate 3, "Where the noise in one loss comes from, on stand-in images" (diffusion epochs); and Plates 4 and 6 (CLIP). The chapters' other live plates have a link line ("Plate 3, live:" and the like), so on GitHub the numbering skipped with no mention of the missing plate. The other seven chapters link every live plate. Each of the six plates now has its link line.
- **Affects:** The five chapter files only; the site pages and the papers are complete.
- **To check:** `grep -n "Plate [0-9]" <study>/chapter/chapter.md` against `grep -o 'Plate [0-9]*, live' docs/<study>/index.html`.

### Reproducibility

#### KI-27. The rerun records name code commits that are not in this repository's history

- **Status:** open since November 25, 2026. Confirmed from the committed files; not rerun.
- **Where:** `gpt-oat-corpora-study/hw10_rerun/results/DONE.json:29` and `results/env/session-20261111T210052Z.json:58`; `rag-oat-study/hw11_experiments/rerun_20261112/DONE.json:28` and `env/session-20261112T221409Z.json:39`.
- **Observed:** The GPT study's November 11, 2026, rerun records its code as commit `8e2dbf00080ce3a3b29f5154f95fae05e8edc031` (clean), and the RAG study's November 12, 2026, rerun as `5a1c57bba908d1adab3e5358d71550aaa3d67508`. Neither commit is in this repository, whose history begins at the public release, so neither can be checked out. The same session records hold SHA-256 hashes of the code files: `rerun.py` and `design.py` (GPT) and `rerun.py` (RAG) match the committed files, and `gpt_model.py`, `rag_pipeline.py`, and `experiment_runner.py` differ by one header comment line each, as the two READMEs say (`gpt-oat-corpora-study/README.md:50`, `rag-oat-study/README.md:54`).
- **Affects:** No result. The recorded commits cannot be used to recover the code that ran; the file hashes identify it instead.
- **To check:** In a clone, `git cat-file -t 8e2dbf0` and `git cat-file -t 5a1c57b`; then `shasum -a 256` of each file named under `code_sha256` in the two session records, compared with the recorded values.
