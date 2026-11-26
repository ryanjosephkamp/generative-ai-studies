# *Tuning sight and sound*: IP-Adapter settings on SDXL and Bark text-to-speech

*Coursework for CS 6078 Generative AI, Spring 2026 (Assignment 13); Revised November 2026.*

Chapters 8 and 9 of the course textbook (*Hands-On Generative AI with Transformers and Diffusion Models*, by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, O'Reilly, 2024) show how to prompt an image model with a picture and how to generate speech. This study ran the course's scripts for both and then varied their settings. IP-Adapter lets Stable Diffusion XL (SDXL) take a reference image as well as a text prompt; 149 images vary how strongly it follows the reference, which of its attention layers the adapter acts on, the prompt, and the seed. Bark, a text-to-speech model, made 29 clips across seeds and texts. The assignment's speech recognition script (GA19B) is reported with a second assignment's in the companion speech study, `asr-tts-generativeaudio-study`.

*Limitations*: There are two reference images, one prompt per sweep, and two or three seeds per setting (eight in one seed experiment). What an image shows was judged by eye, on contact sheets labeled with their settings (not blinded); the images themselves are not in the repository, except in the two committed figures. The main measures, pixel change and color-histogram overlap, say how much an image changed and how close its colors are, not what it depicts. And only two of Bark's clips were listened to, the two whose transcripts came back wrong.

## The setup

<!-- [[table (pop-out): Table I of the paper, every sub-experiment: what varies, its values, the seeds, and the number of images or clips.]] -->
<!-- github -->

**Table I.** The runs. “Runs” counts images, or clips for Bark; Experiments 1 and 7 made both. Experiments 2 and 4A to 4C use GA18B's one-scale setting, Experiment 3 varies GA18C's per-layer setting, 4D uses it, and 4E compares the two. Experiment 5, speech recognition, is in the companion study.

<table><thead><tr><th>Exp</th><th>What varies</th><th>Values</th><th>Seeds</th><th>Runs</th></tr></thead><tbody><tr><td>1</td><td>Defaults (GA18B, GA18C, GA19C)</td><td>–</td><td>42</td><td>2 + 1</td></tr><tr><td>2A</td><td>Uniform scale, photo</td><td>0.0, 0.1, …, 1.0</td><td>42, 123, 456</td><td>33</td></tr><tr><td>2B</td><td>Uniform scale, painting</td><td>0.0, 0.2, …, 1.0</td><td>42, 123</td><td>12</td></tr><tr><td>2C</td><td>Steps (scale 0.8, photo)</td><td>10, 25, 50</td><td>42, 123</td><td>6</td></tr><tr><td>3A</td><td>Active layers of up block 0</td><td>6 patterns</td><td>42, 123, 456</td><td>18</td></tr><tr><td>3B</td><td>Block (middle layer)</td><td>up 0, 1, 2</td><td>42, 123</td><td>6</td></tr><tr><td>3C</td><td>Scale on the middle layer</td><td>0.25, 0.5, 0.75, 1.0, 1.5</td><td>42, 123</td><td>10</td></tr><tr><td>3D</td><td>Prompt (GA18C setting)</td><td>4 prompts</td><td>42, 123</td><td>8</td></tr><tr><td>3E</td><td>Reference (GA18C setting)</td><td>painting, photo</td><td>42, 123</td><td>4</td></tr><tr><td>4A</td><td>Uniform scale with a prompt</td><td>0.0, 0.2, …, 1.0</td><td>42, 123</td><td>12</td></tr><tr><td>4B</td><td>Prompt detail (scale 0.5)</td><td>3 prompts</td><td>42, 123</td><td>6</td></tr><tr><td>4C</td><td>Prompt subject (scale 0.5)</td><td>3 prompts</td><td>42, 123</td><td>6</td></tr><tr><td>4D</td><td>Prompt (GA18C setting)</td><td>2 prompts</td><td>42, 123</td><td>4</td></tr><tr><td>4E</td><td>Uniform 0.5 against GA18C</td><td>2 settings</td><td>42, 123, 456</td><td>6</td></tr><tr><td>6A</td><td>Bark seed, one text</td><td>5 seeds</td><td>42–1024</td><td>5</td></tr><tr><td>6B</td><td>Bark text length</td><td>4, 17, 30 words</td><td>42, 123</td><td>6</td></tr><tr><td>6C</td><td>Bark text kind</td><td>3 texts</td><td>42, 123</td><td>6</td></tr><tr><td>6D</td><td>Bark, then Whisper-medium</td><td>3 texts</td><td>42</td><td>3</td></tr><tr><td>7</td><td>Seed (GA18B, GA18C, Bark)</td><td>8 seeds</td><td>8 seeds</td><td>16 + 8</td></tr></tbody></table>

<!-- /github -->

- **Images:** SDXL Base 1.0 with the adapter `h94/IP-Adapter` (`ip-adapter_sdxl.bin`), 1024 by 1024 pixels, 25 steps (10 and 50 in one test), guidance 5.0. Two references from the textbook's sample images: by eye, a flat-lay photo of a mug, a vintage camera, and a pink flower on a blanket ("the photo"), and a brightly colored modernist painting of a village by a river ("the painting").
- **Two ways to apply the adapter:** one scale on every adapter layer (the GA18B script; default 0.8, no prompt), or a scale per layer. The GA18C script turns the adapter on at one layer only (the middle of the three attention layers in SDXL's first upsampling block), with the prompt "a cat inside of a box".
- **Bark:** the small checkpoint, no voice preset, seeded before each call, 24 kHz output. Three clips were also transcribed by Whisper-medium.
- **Measures:** *change* is the mean absolute difference between two images' RGB values on a 0 to 255 scale, at 256 by 256 pixels; *histogram overlap* compares their color distributions in 8 bins per channel (1 means the same binned distribution).

## The scale acts early, then changes the image less

<!-- [[figure (pop-out): hw13_reports/figures/ga18b_scale_sweep_grid.png, the photo as reference at scales 0.0 to 1.0, three seeds per row.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/paper-fig2.dark.webp"><img src="../figures/site/paper-fig2.light.webp" alt="Three blocks of images headed seeds 42, 123, 456, with rows labeled 0.0 to 0.3, 0.4 to 0.7, and 0.8 to 1.0. At 0.0, they show a floral pattern, a forest scene, and a drawn interior; they drift toward pink teacups and flowers, and from 0.4 on, each is an overhead shot of coffee, roses, or a camera on pale or pink fabric, little changed after 0.7." loading="lazy"></picture>

*Plate 1.* Experiment 2A: GA18B's uniform scale (left of each row) from 0.0 to 1.0 with the photo as reference and an empty prompt, at seeds 42, 123, and 456 (left to right in each row). Rows of `ga18b_scale_sweep_grid.png`, rearranged into three columns.

<!-- /github -->

At scale 0.0, the reference has no effect at all: the outputs for the photo and for the painting are the same files at the two seeds both sweeps ran. By eye, some of the photo's objects (cup, camera, flowers, and blanket) come in early: at 0.1 for seed 123 and by 0.3 or 0.4 for the other two. Averaged over the three seeds, each 0.1 step changes the image by 18.1 to 24.1 levels up to 0.4, and by 6.4 to 11.2 from 0.6 to 1.0. By eye, objects still change above 0.6: seed 42's camera is gone from 0.7, and seed 123's cup merges with a camera from 0.7.

<!-- [[figure (pop-out): the paper's Fig. 3, change from the 1.0 output and histogram overlap against scale for the three sweeps (data: hw13_experiments/measures/).]] -->
<!-- github -->

*Plate 2, live:* [The scale sweeps, seed by seed](https://ryanjosephkamp.github.io/generative-ai-studies/ip-adapter-study/#plate-2), a live plate on the book's site.

<!-- /github -->

On average over the seeds, the colors keep moving toward the photo's (overlap 0.27 at 0.0, 0.56 at 0.5, 0.65 at 1.0), but by eye, the layout never does: at 1.0, each seed shows its own arrangement, such as a camera with a single rose, and none is laid out like the photo. The painting's colors move the same way (overlap 0.09 to 0.52): by eye, its content appears at 0.2 in a realistic style, its flat style from 0.4, and from 0.6, the outputs are re-paintings of its village, trees, and figures, and of its footbridge from 0.6 or 0.8, depending on the seed.

More steps cost time in a straight line: 0.74, 1.54, and 2.88 seconds per image at 10, 25, and 50 steps. By eye, 25 and 50 steps give the same layout; 10 steps changed the layout at one of the two seeds. That rests on the eye alone: the 10- and 50-step images all differ from the same seed's 25-step image by 16.28 to 19.25 levels. Whether 10 steps lose fine detail was not settled: the one detail measure rises with leftover noise as well.

## By eye, one attention layer carries the style

<!-- [[figure (pop-out): the two default images, cropped from hw13_reports/figures/exp1_baseline_gallery.png: GA18B's flat-lay and GA18C's painted cat.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/paper-fig1.dark.webp"><img src="../figures/site/paper-fig1.light.webp" alt="Two square images side by side. Left: an overhead photo of black coffee in a white cup, with pale pink roses and dark dried flowers on a white textured blanket. Right: a painted cartoon cat with big green eyes and a white and gold stripe down its face, sitting in an open cardboard box before a bright backdrop of leaves and colored shapes." loading="lazy"></picture>

*Plate 3.* The two defaults at seed 42. Left: GA18B, the photo as reference, scale 0.8 on every layer, empty prompt. Right: GA18C, the painting as reference, the adapter on one attention layer, prompt “a cat inside of a box”. Crops of `exp1_baseline_gallery.png`.

<!-- /github -->

The GA18C setting puts a cat in a box in the painting's flat colors (by eye). Experiment 3 took that setting apart, and the images show which part matters (by eye, on two or three seeds):

- **Any setting with the first block's middle layer on at scale 1.0** gives a painted cat with the painting as reference. The change from the adapter-off image is 34.8 to 43.1 (seeds 42 and 123), and the color overlap with the painting rises to 0.34 to 0.45 (three seeds).
- **The first or third layer alone** gives a photographic cat in a cardboard box (5.5 to 17.3 from the adapter-off image, overlap 0.16 to 0.19, about the same as the adapter-off image's 0.16). The first and third layers together were not run.
- **The same middle layer one block later** gives, by eye, almost the adapter-off image (change 5.03 and 14.03).
- **The scale on that one layer** sets the strength: photographic at 0.25, faint at 0.5 for one seed and not visible for the other, clearly painted at 0.75 and 1.0, and at 1.5, one seed's cat becomes a costumed, painted figure.

<!-- [[table (pop-out): Table II of the paper, the 3A to 3C settings against the adapter-off images: change and overlap with the painting, seeds 42 and 123.]] -->
<!-- github -->

**Table II.** Experiments 3A to 3C against the adapter-off images, at the two seeds that have one (42 and 123): change (0 to 255 scale, as stored) and color-histogram overlap with the painting. “Layer 2” is the middle attention layer (up blocks numbered from 0, as in Diffusers); every active layer is at scale 1.0 unless a scale is named. The default is the 3A [0, 1, 0] image, which is also 3B's block-0 and 3C's 1.0 image.

<table><thead><tr><th>Setting</th><th colspan=2>Change from off</th><th colspan=2>Overlap, painting</th></tr><tr><th></th><th>42</th><th>123</th><th>42</th><th>123</th></tr></thead><tbody><tr><td>Adapter off (3B <code>block_2</code>)</td><td>0</td><td>0</td><td>0.16</td><td>0.16</td></tr><tr><td>Layer 1 only</td><td>13.11</td><td>17.28</td><td>0.17</td><td>0.16</td></tr><tr><td>Layer 2 only (default)</td><td>40.43</td><td>34.76</td><td>0.34</td><td>0.36</td></tr><tr><td>Layer 3 only</td><td>5.50</td><td>5.55</td><td>0.17</td><td>0.19</td></tr><tr><td>Layers 1 and 2</td><td>37.99</td><td>37.38</td><td>0.36</td><td>0.39</td></tr><tr><td>Layers 2 and 3</td><td>43.14</td><td>37.52</td><td>0.34</td><td>0.39</td></tr><tr><td>All three layers</td><td>40.86</td><td>39.77</td><td>0.37</td><td>0.45</td></tr><tr><td>Layer 2 of up block 1</td><td>5.03</td><td>14.03</td><td>0.16</td><td>0.16</td></tr><tr><td>Layer 2 at 0.25</td><td>9.35</td><td>14.38</td><td>0.16</td><td>0.17</td></tr><tr><td>Layer 2 at 0.5</td><td>29.48</td><td>24.16</td><td>0.17</td><td>0.21</td></tr><tr><td>Layer 2 at 0.75</td><td>33.20</td><td>30.06</td><td>0.26</td><td>0.33</td></tr><tr><td>Layer 2 at 1.5</td><td>45.25</td><td>37.41</td><td>0.34</td><td>0.36</td></tr></tbody></table>

<!-- /github -->

**Where the adapter-off image comes from.** One setting asked for the adapter on SDXL's third upsampling block. That block has no attention layers, and the Diffusers library drops such an entry without an error and sets every adapter layer to 0, so those two images are SDXL with the adapter switched off. The submitted report described a result for that block; here, it's the control. It rests on the library's code (the Colab version was not logged); the images are consistent with it (by eye, photographic cats), though the first or third layer alone also gives photographic cats. No image of the cat prompt was made with every adapter scale set to 0, which would check this directly, and seed 456 has no adapter-off image.

By eye, the setting carries the style to other prompts. A mountain landscape, an old man's portrait, a futuristic city, and a sunset over the ocean all come out in the painting's flat colors. Some of the painting's content also comes along, by eye: palm trees stand behind both old men and in a cityscape. With the photo as reference instead, the cats look photographic.

<!-- github -->

*Plate 4, live:* [Which attention layers change the image and its colors](https://ryanjosephkamp.github.io/generative-ai-studies/ip-adapter-study/#plate-4), a live plate on the book's site.

<!-- /github -->

## By eye, a sunset prompt and the photo trade places within one step

<!-- [[figure (pop-out): the paper's Fig. 3, the 4A curve: the sunset prompt with the photo, scales 0.0 to 1.0 in steps of 0.2.]] -->
<!-- github -->

*Plate 5, live:* [The sunset prompt against the photo](https://ryanjosephkamp.github.io/generative-ai-studies/ip-adapter-study/#plate-5), a live plate on the book's site.

<!-- /github -->

With the prompt "a beautiful sunset over the ocean" and the photo as reference, by eye, the picture is a sunset over the ocean at 0.0, the sea in the photo's pale palette at 0.4, and only the photo's objects from 0.6 (two seeds). Averaged over the two seeds, the change from the 1.0 output falls from 39.2 at 0.4 to 18.7 at 0.6, but the change per 0.2 step is about the same from 0.0 to 0.6 (30.9 to 34.1). What is abrupt is the change of content, by eye, seen at a 0.2 spacing; a finer sweep between 0.4 and 0.6 would show how sharp it is.

At scale 0.5, by eye, whether a prompt shows varies with the seed and the prompt: "a mountain landscape at sunset" appeared inside a cup at one seed and behind a teacup at the other, while "an abstract painting" changed the objects but brought in nothing abstract. The prompts that blended in were ones whose subject can sit behind or inside the objects; that's a reading of a few prompts, not a tested rule.

**One scale everywhere against one layer.** With the cat prompt and the painting, one scale of 0.5 on every layer gives, by eye, the painting's village and trees with a small cat, while GA18C's one layer at 1.0 keeps the cat in its box as the subject. The two also differ in strength, so this comparison cannot credit the difference to the choice of layers alone.

## Seeds: same seed, same image; by eye, a new seed changes GA18B's objects and GA18C's cat

Every repeat of a setting with the same seed gave a byte-identical image (23 repeats; with the 2 scale-0.0 images that two sweeps share, 149 images are 124 distinct files). Across eight seeds, by eye, GA18B's flat-lays show a cup only, a camera only, or both, depending on the seed; GA18C always gives a painted cat in a box, in a different pose and frame.

The submitted report ranked the settings' sensitivity to the seed by how much their generation time varied. Every image in the seed experiment runs 25 steps, and the time barely varies, so that ranking is dropped. The pixel measures cannot rank the two settings either: three adapter-off images, unrelated by eye, differ by only 32 on average, less than either setting's seeds (65 and 68), which suggests pixel change follows contrast and color more than content. The two settings also differ in prompt and reference.

## Bark: time follows the length of the clip

<!-- [[figure (pop-out): the paper's Fig. 4, Bark's generation time against clip duration for all 29 calls, with repeated files and the first call marked (data: hw13_experiments/measures/bark_clips.csv).]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/paper-fig4.dark.svg"><img src="../figures/site/paper-fig4.light.svg" alt="Scatter plot with clip duration from 0 to 16 seconds across and generation time in seconds up. The filled dots fall almost exactly on a dashed straight line rising from the origin; open circles ring several of them, and a single X sits just above the line near the middle, the only point clearly off it." loading="lazy"></picture>

*Plate 6.* Bark's generation time against the duration of the clip it made, for all 29 calls. Repeated files (open circles) are calls that produced a file already made; they sit on the earlier copies' durations. The line is the fit over the 28 calls after the first. Data: `hw13_experiments/measures/bark_clips.csv`.

<!-- /github -->

Bark's generation time tracks how much audio it makes: 2.31 seconds per second of audio, plus 0.14 s, over the 28 calls after the first (R² 0.9996), so it produced audio at about 0.43 times real time on that session's unlogged Colab GPU. The number of words predicts time less well (R² 0.73): one 17-word text took 17.480 to 29.906 seconds across five seeds, as its clips ran from 7.427 to 12.933 seconds.

**The seed changes the clip; in one session, the same text and seed repeat it.** Across those five seeds, the clip length ran from 7.427 to 12.933 seconds (coefficient of variation 21.3%) and the RMS level varied by a factor of 6.2. Every repeat of a text and seed gave the same file, so the 29 clips are 18 distinct ones; the submitted report called Bark non-deterministic. Whether the seed changes the words Bark says was not measured.

**Round trip.** Whisper-medium transcribed three clips, one per text: "Hello, how are you?" came back as "How are you?"; the technical sentence came back with 3 word errors against 13 reference words ("in PEP tensors" for "input tensors", "LARM filters" for "learned filters"); the sentence of proper nouns came back exactly. One clip each. Listening to the two with errors shows which model made each: the short clip has no "Hello", so Bark left it out, and the technical clip says "input tensors" and "learned filters", so Whisper misheard both.

## What this study does not show

- Anything about image quality, or a perceptual or semantic similarity (no LPIPS or CLIP score was computed).
- Whether 10 steps lose fine detail, or which image setting varies more with the seed.
- A comparison of one scale everywhere against one layer at matched strength.
- How Bark's audio sounds, or whether it says the same words at every seed.
- Speeds on any GPU but the unlogged Colab GPUs used.
