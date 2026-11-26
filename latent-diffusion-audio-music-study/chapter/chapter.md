# *Noisy knobs*: three text-to-audio pipelines, three seeds, and a fix to MusicLDM

*Coursework for CS 6078 Generative AI, Spring 2026; Revised November 2026.*

Text-to-audio latent diffusion pipelines take a prompt and a few settings: how many denoising steps to run, how much weight the prompt gets against an unconditioned prediction (the guidance scale), and how long a clip to make. This study turned those four knobs (steps, guidance, prompt, and length), one at a time, on three pipelines from the course, AudioLDM 2, AudioLDM, and MusicLDM, with three seeds at every setting. That came to 210 result rows and 168 distinct clips. The study also found that one of its own patches had changed every MusicLDM clip, and MusicLDM was rerun with the fix.

*Limitations*: Each clip was measured by its spectral centroid (how bright it is), its level and loudness, its clipping, and two signal statistics. None of these measures quality, musical structure as a listener hears it, or how well a clip fits its prompt, and no clip was judged by listening. Three seeds can show only large or very consistent effects. AudioLDM 2 and AudioLDM ran in April 2026 on a Colab GPU; its type, the library versions, and the checkpoints' revisions were not logged (the code pins only MusicLDM's checkpoint); MusicLDM's clips come from a November 2026 rerun on an NVIDIA A10. Each pipeline also ran at its own default steps, length, and guidance, so comparisons across pipelines compare setups, not models.

## The three pipelines and what was measured

<!-- [[table (pop-out): Table I of the paper, the three checkpoints with their default steps, length, and guidance, and the run date and GPU of each.]] -->
<!-- github -->

**Table I.** Pipelines, checkpoints, and the script defaults that each sweep holds fixed

<table><thead><tr><th>Pipeline</th><th>Checkpoint</th><th>Steps</th><th>Length, s</th><th>Guidance</th><th>Run (2026); GPU</th></tr></thead><tbody><tr><td>AudioLDM 2</td><td><code>cvssp/audioldm2-music</code></td><td>100</td><td>10</td><td>3.5</td><td>Apr. 10; Colab (not logged)</td></tr><tr><td>AudioLDM</td><td><code>cvssp/audioldm-s-full-v2</code></td><td>100</td><td>5</td><td>2.5</td><td>Apr. 10; Colab (not logged)</td></tr><tr><td>MusicLDM</td><td><code>ucsd-reach/musicldm</code></td><td>10</td><td>5</td><td>2.0</td><td>Nov. 11; A10</td></tr></tbody></table>

<!-- /github -->

Four sweeps each changed one setting and held the others at the pipeline's defaults: steps (10 to 200), guidance (1.0 to 7.5), five prompts (techno, jazz piano, ambient synthesizer, rock guitar, and the single word "Music"), and requested length (2.5 to 20 seconds), each with seeds 42, 123, and 456. Two caveats about the settings matter later. A guidance scale of 1.0 turns guidance off in all three pipelines, so the first guidance step compares no guidance with guidance. And MusicLDM's sweeps other than steps ran at its default of 10 steps, while the other two ran at 100.

The main measure is the **spectral centroid**: for each 64 ms slice of the clip, the average frequency weighted by each frequency's magnitude (its amplitude, not its energy), then averaged over the clip. Here, "brighter" means only a higher centroid; nobody listened. Level is the waveform's RMS and its loudness in LUFS. The **pulse** indicator looks for repeating onsets at 41 to 250 beats per minute: on the analysis script's test signals, a 120 beats-per-minute click train scores 0.64 and white noise 0.07. It says nothing about whether a listener would hear a beat.

## One missing normalization changed every MusicLDM clip

To run MusicLDM under version 5 of the Transformers library, the April notebooks replaced its prompt encoder. The replacement left out one step, the L2 normalization of the CLAP text embedding, and nothing failed. MusicLDM conditions its denoiser on that vector for the prompt and for the empty prompt that guidance compares it with, so every April MusicLDM clip was conditioned on a vector of the wrong length: a norm of 8.46 for the techno prompt and 9.44 for the empty string, instead of 1.

The rerun measured the change directly. A clip made on the new GPU without the fix matches the April clip at a correlation of 0.9996, a difference of 2.85% of the April clip's RMS, about what switching precision on one GPU does (2.92%). With the fix, the same seed on the same GPU gives a different clip (correlation 0.272). That check covers one clip at one setting, but every one of the 55 April clips differs from its rerun clip by at least 26.5% in RMS.

<!-- [[figure (pop-out): musicldm_fix_check.png from hw15_experiments/musicldm_rerun/analysis/. Four MusicLDM clips with seed 42: without the fix on the left, with it on the right; default settings on top, guidance 7.5 below (April on the left). By eye, the clips without the fix fill the spectrogram with dense energy, and the April guidance 7.5 waveform swings to full scale throughout; the clips with the fix show separate horizontal lines. The pictures are all that was looked at; no clip was listened to.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/musicldm_fix_check.dark.webp"><img src="../figures/site/musicldm_fix_check.light.webp" alt="Two-by-two grid, each cell a spectrogram above its waveform. The left spectrograms are brighter and blurrier, with broad horizontal streaks; the lower-left waveform fills the whole amplitude axis, and its title reads 13.5% of samples at an absolute amplitude of at least 0.99. The right spectrograms have sharper bands, above smaller waveforms." loading="lazy"></picture>

*Plate 1.* MusicLDM clips with seed 42, without (left) and with (right) the L2 normalization of the CLAP text embedding: spectrograms (linear frequency) and waveforms. Top: default settings, both made in the November rerun. Bottom: guidance 7.5, from April (left) and from the rerun (right). Each title gives the clip's RMS in dBFS and its share of samples at |*x*| ≥ 0.99.

*Plate 2, live:* [Fifty-five clips, before and after the fix](https://ryanjosephkamp.github.io/generative-ai-studies/latent-diffusion-audio-music-study/#plate-2), a live plate on the book's site.

<!-- /github -->

Most April MusicLDM clips at high guidance clipped. Only 8 of the 55 had any sample within 1% of full scale, all at guidance 5.0 or 7.5: at 7.5 in the guidance sweep, 12.4% to 16.7% of their samples sat at or near full scale, and two of the three Exp 7 clips, also at 7.5, reached 28.4% and 28.5%. In the rerun, with the fix, no sample in any of the 55 distinct clips comes within 10% of full scale, at guidance 7.5 or anywhere else. So in April, clipping within 1% of full scale appeared only where the too-long vector was used with high guidance; the check at one setting doesn't isolate the cause. Median loudness fell from −14.0 to −20.3 LUFS, and the median pulse rose from 0.099 to 0.256, still below AudioLDM 2's 0.845.

The April MusicLDM results changed, too. The prompt's share of the centroid's variance fell from 0.81 to 0.05, and guidance's from 0.50 to 0.02. The wrong-length vector may have amplified those April effects, but nothing here isolates that. AudioLDM 2 and AudioLDM were not rerun.

## The prompt moved the centroid for two of the three

<!-- [[figure (pop-out): exp4_prompt_spectral_centroid.png from hw15_reports/figures/. Mean centroid over the three seeds for each prompt, grouped by pipeline. By eye: AudioLDM 2's lowest bar is ambient and its highest techno; MusicLDM's are nearly level, with "Music" lower.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/exp4_prompt_spectral_centroid.dark.svg"><img src="../figures/site/exp4_prompt_spectral_centroid.light.svg" alt="Grouped bar chart with three pipeline groups of five prompt bars each, values printed on top. AudioLDM 2 swings from 387 (ambient synth) to 2375 (techno); AudioLDM reaches highest, from 1973 (music) to 3968 (techno); MusicLDM&#x27;s five bars are nearly level, from 1238 to 1420." loading="lazy"></picture>

*Plate 3.* Mean spectral centroid over the three seeds for each prompt, by pipeline (Exp 4, each pipeline at its defaults). Each pipeline's label gives its run date.

<!-- /github -->

Of the 12 centroid tests of each kind (four sweeps by three pipelines), only the prompt sweeps of AudioLDM 2 and AudioLDM have one-way ANOVA p-values below 0.05 after a Holm adjustment, and under the exact Friedman test, only AudioLDM 2's does. The one-way ANOVA treats a sweep's 15 clips as independent, though the same three seeds recur at every setting. An ANOVA with the seed as a block, which takes out the differences between seeds, also puts guidance below 0.05 for AudioLDM 2 and MusicLDM. For AudioLDM 2, the prompt means span 1,988.0 Hz, from 387.3 Hz for the ambient prompt to 2,375.3 Hz for techno, and all three seeds put the five prompts in the same order. For AudioLDM, they span 1,995.4 Hz in a different order (seeds 42 and 456 agree; seed 123 reorders the three darkest prompts), though techno is the brightest and jazz the second brightest in all three.

Brightness is not prompt fit. The five prompts also change genre, instruments, and length at once, so the sweep can show that they move the centroid, not which of those does. And AudioLDM 2's order (ambient darkest, techno brightest) doesn't show that it follows prompts more closely than AudioLDM. A CLAP score between each clip and its prompt would be a proxy for fit; it was not computed.

For the fixed MusicLDM at its defaults, the prompt hardly moved the centroid: the means span 182.1 Hz, and the three seeds account for 90% of the variation against 5% for the prompt, mostly because seed 123's clips sit lower (973 Hz on average, against 1,502 and 1,644 Hz). One consistent prompt effect is that "Music" gave the darkest clip, and the one with the lowest RMS, with every seed. These comparisons use one setting and three seeds.

<!-- [[demo: choose a sweep (steps, guidance, prompt, or length) and a pipeline; plot the centroid of each of the three seeds at the five settings, from consolidated_metrics.csv, with the seed mean as a line. Only the measured points, no interpolation. Label each pipeline with its run date and GPU, and mark guidance 1.0 as "guidance off". The point is to see seed spread against the setting's effect.]] -->
<!-- github -->

*Plate 4, live:* [Seed against setting](https://ryanjosephkamp.github.io/generative-ai-studies/latent-diffusion-audio-music-study/#plate-4), a live plate on the book's site.

<!-- /github -->

## Guidance: consistent for AudioLDM 2, mixed for AudioLDM

<!-- [[figure (pop-out): exp3_guidance_spectral_centroid.png from hw15_reports/figures/. Mean centroid against guidance with a band of one standard deviation across seeds. By eye: AudioLDM 2 rises to 5.0 and then levels off; AudioLDM's band is wide; MusicLDM's line drifts down.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/exp3_guidance_spectral_centroid.dark.svg"><img src="../figures/site/exp3_guidance_spectral_centroid.light.svg" alt="Line chart with three lines, each in a shaded band, over guidance scales from 1 to past 7. AudioLDM sits highest, jumping between 1 and 2 and then edging up, its band widest at the ends. AudioLDM 2 rises over the first three points and then levels off. MusicLDM sits lowest and nearly flat, its band wider than AudioLDM&#x27;s in the middle." loading="lazy"></picture>

*Plate 5.* Spectral centroid against guidance scale (1.0 is guidance off): the mean over three seeds, with a band of ± 1 population standard deviation across seeds. Each pipeline at its default steps and length.

<!-- /github -->

AudioLDM 2's centroid rose with every step of guidance from 1.0 to 5.0 in all three seeds, from a mean of 1,808.9 Hz to 2,424.0 Hz. Across all five guidance settings, its one-way ANOVA p is 0.0067, or 0.067 after the Holm adjustment, but with the seed as a block, it's 0.00012 after the adjustment. The largest step, from 1.0 to 2.0, is the one from no guidance to guidance.

AudioLDM's mean rose from 3,512.9 to 4,203.2 Hz, but its seeds disagree: from 1.0 to 7.5, they changed by +1,714, +401, and −45 Hz. With three seeds, that can't be told apart from seed variation.

For MusicLDM, guidance raised the level in every seed (RMS 0.0920 to 0.1830). Its centroid is lower at 7.5 than at 1.0 in every seed, by 100 to 122 Hz, but not steadily (seed 42 dips at 3.5 and climbs again, and seed 123 climbs from 5.0 to 7.5), and the seeds account for 98% of the centroid's variation.

## Steps and length: no detectable change in the centroid

From 10 to 200 steps, no pipeline's centroid moved by more than seed variation can explain with three seeds (no test's p is below 0.05 after the Holm adjustment). AudioLDM 2's five means span 16.0 Hz, against a pooled standard deviation of 123.5 Hz between seeds at one setting. AudioLDM's mean fell 129.4 Hz, with its seeds going different ways (−180, +38, and −246 Hz). With three seeds, that's undetected, not shown to be absent. Generation time grew in a straight line with steps. In April, AudioLDM 2 took 0.098 s per step, 2.3 times AudioLDM's 0.043 s, for 10-second against 5-second clips; MusicLDM's times come from the A10 and are not comparable.

Every clip came out exactly the requested length, but that holds by construction: the pipelines trim the waveform to it. Each length also draws different starting noise from the same seed. The centroid did not change detectably with length for any pipeline, and the time per clip barely changed in April (AudioLDM 2's first call, likely a warm-up, took 12.93 s against 10.23 to 10.76 s for the rest). That likely means the GPU was not saturated at these sizes, which was not tested; it doesn't mean longer audio is free.

## Same seed, same clip, on one machine

Running each pipeline twice with the same seed gave identical audio for all 9 pipeline and seed pairs. At the one setting checked on a different GPU and library stack, the same seed gave a close but not identical clip (the 2.85% difference above); here, a recorded seed reproduced a clip exactly only on one machine and software stack.

## The "optimal" settings were picked by RMS

Exp 7 compared the three pipelines at the step count and guidance with the highest mean RMS from the step and guidance sweeps. Those are picks by RMS, one setting at a time, not the best by any measure. For AudioLDM, the rule picked guidance 1.0, which turns guidance off, by a margin of 0.00018 in mean RMS. With settings and GPUs differing, Exp 7 ranks nothing.

## AudioLDM's clips are much quieter

AudioLDM's clips have a median loudness of −36.7 LUFS, about 20 LU below AudioLDM 2 and 16 LU below the fixed MusicLDM. On average, 15.6% of their 64 ms slices are below −60 dBFS, against none for the other two, and at its default setting, the level varied 9.0-fold across three seeds and one unseeded run. Anyone comparing these clips by ear would need to match their levels first.

## What this study does not show

- Anything about quality, musicality, or prompt fit. The centroid is brightness, RMS and LUFS are level, and the pulse indicator is a signal statistic.
- Small effects. With three seeds, a setting whose effect does not stand out is undetected, not absent.
- Which model is faster, brighter, or louder in general. The pipelines ran at different defaults, and on different GPUs.
- That every April MusicLDM clip would reproduce without the fix. The check covers one clip.
- How AudioLDM 2 and AudioLDM behave under the pinned library versions. They were not rerun, and whether April's AudioLDM 2 got a normalized CLAP embedding isn't known.
