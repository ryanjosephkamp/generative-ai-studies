# *Steps, guidance, and spacing*: what changes a Stable Diffusion image

*Coursework for CS 6078 Generative AI, Spring 2026; Revised November 2026.*

Stable Diffusion starts from noise and removes it over a chosen number of steps. At each step, classifier-free guidance pushes the result toward the text prompt, and the guidance scale sets how hard. The assignment asked two things about Stable Diffusion 1.5: what changes when the loop runs 10 steps instead of 30, and what changes when guidance is set to 0. This chapter answers both, first with a grid of every setting from 0 to 30 steps and guidance 0 to 30, then with a follow-up run that tested seven predictions written down before it started (the record of when is outside this repository).

Everything here is Stable Diffusion 1.5 at 512 × 512 pixels. The grid uses one prompt ("Acrylic palette knife painting of a flower") and one seed; the follow-up uses four prompts and three seeds. The measures are pixel statistics and CLIP similarity. Neither is image quality, and no person rated these images.

## How guidance works in this loop

At every step, the network predicts the noise twice, once with the prompt and once with an empty prompt, and mixes the two: the empty-prompt prediction plus the guidance scale times the difference. The course's script, and this study's code, compute both predictions at every guidance value. So guidance 0 here means the empty-prompt prediction alone, and the prompt has no effect at all. Diffusers' ready-made pipeline behaves differently: it skips guidance at a scale of 1 or less and runs the prompt's prediction alone. "Guidance 0" in this chapter always means this loop's version.

## The grid: 961 images

The grid ran every combination of 0 to 30 steps and guidance 0 to 30 on a T4 GPU in February 2026, 63.8 minutes of generation in all. Each image got six pixel statistics. The one this chapter uses most is the **clipped share**: the percentage of color-channel values below 0.02 or above 0.98. It counts values, not pixels, and the code calls it "saturation".

<!-- [[figure (pop-out): heatmap_saturation_pct.png from hw9_results_exp_20260226_180954/figures/. The clipped share for every setting: steps up the side, guidance across. The bright band at the bottom is 0 to 2 steps; the two dark columns at the left are guidance 0 and 1.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/heatmap_saturation_pct.dark.svg"><img src="../figures/site/heatmap_saturation_pct.light.svg" alt="Heatmap with guidance 0 to 30 across and inference steps 0 to 30 up, shaded from black through red and yellow to white on a color bar marked 0 to 35. Above the bright yellow strip along the bottom, cells warm from black at the left to orange and yellow at the right, with near-white cells at the upper right and a yellow streak near 5 steps." loading="lazy"></picture>

*Plate 1.* The grid: clipped share (labeled “saturation” in the plot) for every setting of steps (vertical) and guidance (horizontal); one prompt, seed 42. The bright band at 0 to 2 steps is undenoised noise. Clipping rises from left to right with guidance; the two dark columns at the left are guidance 0 and 1.

<!-- /github -->

**Time follows steps, not guidance.** Time per run fits 1.407 s plus 0.172 s per step (r = 0.993), from a mean of 0.78 s at 0 steps to 6.44 s at 30. Guidance did not change the time (r = 0.014), because this loop runs both predictions at every guidance value, including 0. A pipeline that skips the empty-prompt pass would be faster at low guidance. The times include decoding and saving several images per run, so they are compared only within one run.

**Below 3 steps, the default scheduler leaves noise.** At 0 steps, the decoder simply decodes the starting noise. With Stable Diffusion 1.5's default scheduler (PNDM) and its default "leading" timestep spacing, a 1-step run visits only timestep 1, the nearly clean end of the schedule, and a 2-step run visits 501 and 1. At 1 step, the scheduler treats pure noise as an almost finished image, and at 2 steps, as one already midway through the schedule. Averaged over guidance, the clipped share is 28.18%, 28.17%, and 32.36% at 0, 1, and 2 steps, then 9.95% at 3, the first step count that removes the noise.

Those 93 noise runs (9.7% of the grid) can distort averages that include them. Averaged over all step counts, guidance 0 has 2.92% clipped values, and 99.4% of that comes from the noise runs; the unguided images themselves average 0.02%. The rest of the grid's numbers below leave them out and cover 3 to 30 steps.

**Guidance sets contrast and clipping.** From guidance 0 to 30, the clipped share rises from 0.02% to 25.1% (r = 0.881), and the pixel standard deviation from 0.151 to 0.356. The histogram entropy peaks at guidance 3 (7.76 bits) and falls to 7.18 at 30. Once an image exists, steps move these statistics much less than guidance does, but they still move them: between 10 and 30 steps, the clipped share's step averages range from 12.5% to 16.8%. So the statistics keep changing between 10 and 30 steps.

## The assignment's question: 10 or 30 steps

<!-- [[figure (pop-out): assignment_comparison.png from hw9_results_colab_t4/figures/. Three rows: 30 steps at guidance 7.5, 10 steps at 7.5, and 30 steps at guidance 0. Columns: the decoded latent after the first, middle, and last step, and the final image.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/assignment_comparison.dark.webp"><img src="../figures/site/assignment_comparison.light.webp" alt="Grid of twelve images, three rows by four columns. All first-step images are color noise. In the top two rows, red and orange blotches show by the middle step, and each row ends in two matching paintings of red and yellow flowers on teal; the bottom row is still noise at the middle step and ends as a photo of a torso in a gray knit cardigan." loading="lazy"></picture>

*Plate 2.* The assignment's three cases from the November T4 runs: 30 steps at guidance 7.5, 10 steps at 7.5, and 30 steps at 0. Columns: the decoded latent after the first, middle, and last step, and the final image.

<!-- /github -->

The grid has only whole-number guidance values, so the common default of 7.5 was run separately on a T4 in November, with the February code and the same torch, Diffusers, and Transformers versions. For the original prompt and seed at guidance 7.5, cutting 30 steps to 10 halved the time (5.78 s to 2.87 s) and left the clipped share almost unchanged: 9.95% and 10.01%. **The pictures are not the same.** By eye, the 10-step image is a different composition of the same subject, with more and smaller flowers.

That near tie is one image, not a rule. In the grid, guidance 7 gives 8.15% at 30 steps and 8.31% at 10, also close, but guidance 8 gives 14.12% and 10.80%. The follow-up below measures the picture across 12 prompt-seed pairs: at guidance 7.5, the 10-step image's median similarity to the 50-step image is 0.868, against 0.965 at 30 steps (CLIP image cosine). The clipped share barely differs; the picture does.

**Guidance 0 ignores the prompt.** By eye, at 30 steps, the original prompt's unguided image is a person in a knit sweater, not a flower painting. It also has low contrast: 0.0014% clipped values and a standard deviation of 0.158.

## The follow-up: seven predictions

The grid could not say why 1 and 2 steps fail, or when the image stops changing, and it had one prompt and one seed. The follow-up ran 2,691 images on an A10 GPU in 33.0 minutes, on November 11, 2026: four prompts (the flower painting, a red fox in snow, a lighthouse at sunset, and a ceramic teapot), three seeds, two schedulers (PNDM and DDIM), and both timestep spacings. Every image was scored by two CLIP models. OpenAI's CLIP shares its text encoder with Stable Diffusion 1.5, so a second judge that doesn't share that encoder (LAION's) was added. Seven predictions were written down before the run (according to a record outside this repository). Of the seven, 6 held, two of them only at the edge, and one failed.

All the numbers below are medians over the 12 prompt-seed pairs, at guidance 7.5 unless stated. The pairs are prompts crossed with seeds, not 12 independent draws, so the chapter gives how many of the 12 agree next to most medians. A **CLIP score** is 100 times the cosine between an image's and the prompt's embeddings. The **noise baseline** is the score of the decoded starting noise.

### Leading spacing is why 2 steps fail

<!-- [[figure (pop-out): spacing_low_steps_laion.png from hw9_results_convergence/analysis/figures/. Median LAION CLIP score at guidance 7.5 for 1 to 10 steps, by scheduler and spacing, with the decoded noise as a dotted line.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/spacing_low_steps_laion.dark.svg"><img src="../figures/site/spacing_low_steps_laion.light.svg" alt="Line chart of median CLIP score against steps 1 to 10; PNDM blue dots, DDIM orange squares, leading solid, trailing dashed. At 1 step, dashed lines start well above the dotted decoded-noise line, where both solid lines sit; solid PNDM stays near it at 2 steps. By 3 steps all four have climbed; they converge and cross, then DDIM leads from 5 steps." loading="lazy"></picture>

*Plate 3.* Median LAION CLIP score over the 12 pairs at guidance 7.5 for 1 to 10 steps, by scheduler and spacing. The dotted line is the median score of the decoded starting noise. Trailing spacing scores higher at 1 and 2 steps for both schedulers; from 3 steps on, the curves cross. The OpenAI judge's version (in the repository) shows the same pattern at 1 and 2 steps.

<!-- /github -->

With the default settings, 1- and 2-step images score like the noise: their median differences from it are −0.01 and 0.39 OpenAI CLIP points, against 13.77 at 3 steps. Under both judges, all 12 pairs are within 3 points of the noise at 1 and 2 steps and at least 5 points above it at 3.

"Trailing" spacing counts down from timestep 999 instead of up from 1. With it, **2 steps give an image** (by the CLIP score, and by eye in the kept fox images): the score is a median 9.63 OpenAI points above leading spacing with PNDM (12 of 12 pairs higher) and 11.49 with DDIM (10 of 12). It works for both schedulers, so it is not a PNDM quirk. Not every prompt agrees: with DDIM, the flower prompt's median difference is −1.20 under OpenAI's judge. Trailing spacing moves both ends of the schedule (at 2 steps, it starts at 999 and ends at 499), so the run shows that the spacing explains the failure, not that the first timestep alone does.

<!-- [[figure (pop-out): a 4 × 3 grid of kept images from hw9_results_convergence/run/images/: the fox prompt, seed 42, guidance 7.5, at 1, 2, and 3 steps for PNDM leading, PNDM trailing, DDIM leading, and DDIM trailing, plus noise_s42.png and the 50-step image. One pair of 12, an example only.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fox_low_steps.dark.webp"><img src="../figures/site/fox_low_steps.light.webp" alt="Fox images in a grid: rows PNDM lead., PNDM trail., DDIM lead., and DDIM trail. across 1, 2, and 3 steps, then decoded noise and a crisp fox photo. Leading rows are noise or texture until a snowy forest with a small animal appears at 3 steps; trailing rows start as a red blur and become a fox, neon-colored and streaked for PNDM, natural for DDIM." loading="lazy"></picture>

*Plate 4.* The fox prompt, seed 42, guidance 7.5, at 1 to 3 steps in each arm, with the decoded starting noise and the default arm's 50-step image. One pair of 12, shown as an example.

<!-- /github -->

**At 1 step, trailing spacing lifts the per-prompt median score well above the noise for two prompts only, by OpenAI's judge.** By eye, the fox at 1 step is a blurred orange shape. The median lead over the noise is 7.36 OpenAI points with PNDM (10 of 12 pairs above it, 8 by 3 points or more), but for the flower painting and the teapot, it's near zero (−0.08 and 0.59). LAION's judge differs: it puts all 12 pairs above the noise, by a median 5.23 points.

**By 10 steps, the median difference is small, but pairs differ both ways.** The median difference is 0.81 points (PNDM) and −0.30 (DDIM), but only 5 and 7 of the 12 pairs are within 1 point. This prediction held under OpenAI's judge, with an image similarity of 0.905 just above its 0.90 bound. Under LAION's judge, it would have failed. It's the only verdict on which the two judges differ.

### At guidance 7.5, most images depend on the step count past 15 steps

The prediction that failed was that, at guidance 7.5, the image would settle by 15 steps. "Settled" here means that from some step count on, every step count that was run (up to 30) gives an image with a CLIP image cosine of at least 0.95 to the 50-step image. The median settled step was **25** under OpenAI's judge and 30 under LAION's; 2 and 5 of the 12 pairs never settled by 30 steps. Each step count is a separate run with its own timesteps, so "settled" describes how much the final image depends on the step count. The 50-step image is a reference, not a limit; nothing past 50 was run.

<!-- [[figure (pop-out, wide): calibrated_curves_to_50_steps.png from hw9_results_convergence/analysis/figures/. Similarity of each PNDM-leading image (1 to 30 steps) to its 50-step image, by guidance and measure, with bands for two seeds of one prompt and two prompts with one seed.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/calibrated_curves_to_50_steps.dark.svg"><img src="../figures/site/calibrated_curves_to_50_steps.light.svg" alt="Grid of 24 line charts, three rows by eight guidance columns, each with steps on a log axis from 1 to 30. In the two cosine rows, the thick blue median changes little over the first two steps, then climbs to near the top by 30; in the SSIM row, it climbs more slowly, finishing lower at high guidance, well below the dashed line at guidance 30." loading="lazy"></picture>

*Plate 5.* Similarity of each arm-A image to the same pair's 50-step image, by guidance (columns) and measure (rows: OpenAI image cosine, LAION image cosine, SSIM), for steps 1 to 30. Gray lines are the 12 pairs, and blue is their median. Bands give the calibration at 50 steps: the median and range for two seeds of one prompt (orange) and two prompts with one seed (green). The dashed line is the pre-stated threshold. At guidance 0, the 12 pairs are 3 distinct images, and two prompts with one seed are identical.

<!-- /github -->

**OpenAI's 0.95 threshold is lenient.** At guidance 7.5, two images of the same prompt from different seeds, at 50 steps, already have a median cosine of 0.926, and 4 of the 12 pass the 0.95 threshold. The pixel threshold (SSIM 0.90) is far stricter: none of them passes it. So "the content settles before the pixels" is close to built into the two thresholds and is not a finding. And SSIM at this size tracks layout and tone more than subject: two different prompts with the same seed are more alike by SSIM (0.390) than two seeds of one prompt (0.298).

**From guidance 4 up, higher guidance makes the image depend on the step count for longer, in the median.** Pooling guidance 4 and 7.5, LAION's median settled step is 25; pooling 20 and 30, it is 50. That 50 is mostly "never": of the 24 cases at guidance 20 and 30 (12 pairs at each), 18 never settled by 30 steps. Why higher guidance does this was not tested.

<!-- [[figure (pop-out): a 4 × 4 grid of kept images from hw9_results_convergence/run/images/: the flower prompt, seed 42, PNDM leading, at guidance 0, 2, 7.5, and 30 (rows) and 3, 10, 30, and 50 steps (columns). By eye, at guidance 30, the 30-step and 50-step images are different paintings; at 2 and 7.5, they keep the same layout. At guidance 0, by eye, the 10-, 30-, and 50-step images are the person in a sweater; the 3-step image is a texture.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/flower_guidance_steps.dark.webp"><img src="../figures/site/flower_guidance_steps.light.webp" alt="Four rows by four columns of the flower prompt at seed 42: guidance 0, 2, 7.5, and 30 down the side, and 3, 10, 30, and 50 steps across. At guidance 0, the 3-step image is a texture and the rest show a person in a sweater. At 2 and 7.5, the 30- and 50-step paintings keep the same composition; at 30, the 50-step image is one large yellow flower." loading="lazy"></picture>

*Plate 6, live:* [The follow-up's proof sheet](https://ryanjosephkamp.github.io/generative-ai-studies/denoising-cfg-parametric-study/#plate-6), a live plate on the book's site.

<!-- /github -->

### At 50 steps, the median CLIP score barely changes from guidance 2 to 12

On these prompts, the median CLIP score at 50 steps stays within 1.11 points of its highest from guidance 2 to 12 under both judges. It's highest at 4 under LAION's judge and 7.5 under OpenAI's. At 50 steps, a pair's LAION score comes within 1 point of its best at a median guidance of 4, the low end of the predicted 4 to 12. The median score is lower at guidance 30 than at 12 under both judges (32.06 against 34.26 for LAION). Per prompt, the score falls from 12 to 30 for 3 of the four prompts under LAION's judge and 2 under OpenAI's: the teapot scores higher at 30 under both, and the lighthouse does under OpenAI's. CLIP scores are compared within one judge and across settings for the same pairs; their absolute levels differ across judges and prompts.

<!-- [[figure (pop-out): score_vs_guidance_laion.png from hw9_results_convergence/analysis/figures/. LAION CLIP score at 50 steps by guidance, one line per prompt (the median over three seeds).]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/score_vs_guidance_laion.dark.svg"><img src="../figures/site/score_vs_guidance_laion.light.svg" alt="Line chart of median CLIP score against guidance 0 to 30, one line per prompt. All four start low at guidance 0, prompt 1 just below 0, and jump steeply over the first few settings; prompt 3 (bold amber diamonds) eventually leads and finishes near the 40 tick, while the other three level off lower and drift down to end near 30 at guidance 30." loading="lazy"></picture>

*Plate 7.* LAION CLIP score at 50 steps (arm A) by guidance, the median over three seeds for each prompt. Prompts: 0 the flower painting, 1 the fox, 2 the lighthouse, 3 the teapot.

<!-- /github -->

**Guidance 0 really does ignore the prompt.** At guidance 0, the four prompts gave byte-identical images for every scheduler, seed, and step count, which is what the formula predicts. (The byte check used the full image set, which isn't in the repository; the repository's records agree.) So at guidance 0, the 12 pairs are only 3 images. At 50 steps, they mostly score below the decoded noise against their prompts: 8 of 12 pairs fall below it by OpenAI's judge.

### Two GPUs, two weight files

The November T4 rerun reproduced February byte for byte at its controls: 10 of 10 control images were identical. The A10 run, which also loaded different (float16) weight files and an older torch, did not: none of the 91 settings it shares with the grid gave a pixel-identical image. They are close at most settings (median difference 0.46 of 255 per color value), but at guidance 12 and up, 30 of 39 settings differ by more than 3, the largest by 43.0, at 12 steps and guidance 20. The run cannot separate the GPU, the weight files, and the torch version.

<!-- [[demo: a grid explorer for the follow-up's kept images and measured values. Pick a guidance value (0, 2, 7.5, or 30) and a step count (3, 10, 30, or 50) for the flower prompt at seed 42, and show the kept image with its CLIP score from both judges and its cosine and SSIM to the 50-step image (at 50 steps, label it the reference), from scores.csv and to_50_steps.csv. A second tab picks the spacing and scheduler for the fox at 1 to 3 steps. Snap to the settings that have kept images; label everything else "image not kept" and show only the measured numbers.]] -->
<!-- github -->

*Plate 8, live:* [When each pair settles](https://ryanjosephkamp.github.io/generative-ai-studies/denoising-cfg-parametric-study/#plate-8), a live plate on the book's site.

<!-- /github -->

## What this does and does not show

- **10 or 30 steps at guidance 7.5:** almost the same clipped share, a different picture, and the 10-step image is further from the 50-step one. One prompt and seed for the statistics; 12 pairs for the similarity.
- **Guidance 0 in this loop:** the unconditional image. The prompt has no effect.
- **1 and 2 steps:** noise with the default PNDM and leading spacing, an image at 2 steps with trailing spacing, for both schedulers (by the CLIP score, and by eye in the kept images).
- **When the image stops depending on the step count:** in the median, not by 15 steps at guidance 7.5, by a lenient threshold, and later at higher guidance from guidance 4 up.

All of it is Stable Diffusion 1.5 at 512 × 512, with these prompts and seeds. CLIP score and pixel statistics are not image quality, and no person rated the images.
