# *Beyond the prompt*: five ways to steer Stable Diffusion, and a blend that swapped the subject

*Coursework for CS 6078 Generative AI, Spring 2026; Revised November 2026.*

A text prompt is a blunt control. Chapter 8 of the course textbook (*Hands-On Generative AI with Transformers and Diffusion Models*, O'Reilly, 2024) shows five ways to steer Stable Diffusion more finely: start from an existing image (img2img), repaint part of an image under a mask (inpainting), weight the words of a prompt (Compel), push a concept in or out during generation (SEGA), and edit a real photo after inverting it (LEDITS++). This study ran each one, swept its main settings around the defaults, and ran each method's defaults ten times. One result is about the study itself: the blending runs never applied their weights, and when they were rerun with the weights applied (two seeds, one content prompt, three styles), mixing the two prompts' encodings replaced the robot, by eye, with another subject instead of painting it in the style.

*Limitations*: Each method used one main input image or prompt, one to three runs per setting within each sweep (seeded, except for LEDITS++), and sweeps that mostly change one setting at a time, so no interaction between settings was measured. Each method also ran on its own combination of model and image size, so comparisons across methods compare setups, not methods. Most visual statements are judgments by eye. The pixel measures say how much an image changed, not whether it's good.

## The five methods

<!-- [[table (pop-out): Table I of the paper, the five methods as run: model, image size, steps and guidance, default settings, and input image.]] -->
<!-- github -->

**Table I.** The five methods as run. Size is the image side in pixels. Steps and guidance are the pipelines' defaults except where set; img2img and inpainting run int(steps × strength) of their steps.

<table><thead><tr><th></th><th>Method</th><th>Checkpoint</th><th>Size</th><th>Steps; guidance</th><th>Default settings</th><th>Input</th></tr></thead><tbody><tr><td>A</td><td>Img2img</td><td>SDXL Refiner 1.0</td><td>1024</td><td>50-step schedule; guidance 5.0</td><td>strength 0.5</td><td>toy-astronaut photo</td></tr><tr><td>B</td><td>Inpainting</td><td>SDXL Base 1.0</td><td>512</td><td>50 steps; guidance 7.5</td><td>strength 0.8</td><td>dog-on-bench photo, mask</td></tr><tr><td>C</td><td>Compel</td><td>SDXL Base 1.0</td><td>1024</td><td>30 steps; guidance 5.0</td><td>“a humanoid robot eating pasta”</td><td>none</td></tr><tr><td>D</td><td>SEGA</td><td>SD 1.4</td><td>512</td><td>50 steps; guidance 7.5</td><td>prompt “a photo of the face of a man”; edit “smiling, smile”, edit guidance 4, warmup 10, threshold 0.99, momentum 0.3 (beta 0.6)</td><td>none</td></tr><tr><td>E</td><td>LEDITS++</td><td>SD 1.5</td><td>512</td><td>invert 50, edit 50</td><td>remove “glasses”, skip 0.2, edit guidance 1.5, threshold 0.95</td><td>man-in-glasses photo</td></tr></tbody></table>

<!-- /github -->

- **Img2img** (SDXL Refiner 1.0) adds noise to a photo up to a level set by the *strength*, then denoises it toward the prompt. At strength 0.5, it runs 25 of 50 steps.
- **Inpainting** (SDXL Base 1.0) repaints the masked region (here a dog on a bench that the prompt turns into a tiger) and keeps the rest close to the photo. SDXL Base is a text-to-image model, not an inpainting checkpoint: its network takes no mask as input, and the pipeline only puts the noised photo back outside the mask at each step. It ran at 512 pixels, half its native size.
- **Compel** (SDXL Base 1.0) turns prompt syntax into weighted conditioning: `humanoid+++` multiplies the word's weight by 1.1 per plus sign, and `("a", "b").blend(w1, w2)` mixes the encodings of two prompts.
- **SEGA** (Stable Diffusion 1.4) adds the direction of an edit concept, such as "smiling," to the noise prediction at each step, only where that direction is strongest (the *threshold*), with some momentum, and only after some *warmup* steps.
- **LEDITS++** (Stable Diffusion 1.5) inverts a real photo into the noise that would recreate it, then applies SEGA-style guidance to remove the glasses its subject wears. *Skip* sets how noisy the starting point of the edit is.

The March runs made 371 generation calls on one H100 GPU and saved 363 images. The submitted report counted 392, because it also counted 29 figure files. The images themselves are not in the repository (apart from the Compel blending images, as contact-sheet thumbnails); the numbers measured on them are listed as typed exceptions in the paper.

## Img2img: the layout outlasts the look

<!-- [[table (pop-out): Table III of the paper, change from the input photo, SSIM, and change from the strength-1.0 output at strengths 0.1 to 1.0 (mean of three seeds). Keep the caption's note that these were measured on the March images, which aren't in the repository.]] -->
<!-- github -->

**Table III.** Img2img with the toy-astronaut photo (sweep 2A), means of seeds 42, 123, and 456, measured on the March images (not in the repository): change from the input photo, SSIM with it, and change from the same seed's output at strength 1.0. Change is the mean absolute pixel difference (0 to 255) at 1024 pixels.

<table><thead><tr><th>Strength</th><th>0.1</th><th>0.2</th><th>0.3</th><th>0.4</th><th>0.5</th><th>0.6</th><th>0.7</th><th>0.8</th><th>0.9</th><th>1.0</th></tr></thead><tbody><tr><td>From input</td><td>4.3</td><td>6.2</td><td>8.1</td><td>10.5</td><td>14.1</td><td>18.6</td><td>23.9</td><td>30.1</td><td>42.6</td><td>51.4</td></tr><tr><td>SSIM</td><td>.944</td><td>.899</td><td>.852</td><td>.787</td><td>.697</td><td>.584</td><td>.467</td><td>.386</td><td>.326</td><td>.295</td></tr><tr><td>To 1.0</td><td>50.9</td><td>50.8</td><td>50.5</td><td>50.0</td><td>49.1</td><td>47.7</td><td>44.3</td><td>36.5</td><td>16.8</td><td>0.0</td></tr></tbody></table>

<!-- /github -->

With the toy-astronaut photo, the change from the photo grows from 4.3 at strength 0.1 to 51.4 at 1.0 (mean absolute pixel difference on the 0 to 255 scale). Similarity to the photo (SSIM) falls fastest between 0.4 and 0.7, from 0.787 to 0.467. By eye, that's where the photo's textures give way to the prompt's stylized look and a jungle background; the colder palette is there from the lowest strengths.

The layout lasts longer than the look. By eye, for the two seeds checked, the three toy figures stay in place through strength 0.6. At 0.7, one seed keeps all three and the other loses one, and a new composition appears at 0.8 or 0.9, depending on the seed. The outputs at 0.7 are still far from the strength-1.0 output (44.3); those at 0.9 are close to it (16.8).

Where img2img gives way depends on the input and the prompt. By eye, at seed 42: with a photo of a dog on a bench (run at a smaller size), the dog is already an astronaut at strength 0.5, and with the prompt "jungle scene," the toys turn into bird-like creatures by 0.7. So there's no general switch point, only this photo's.

Time grows in a straight line with the steps that run, 0.277 s plus 0.0535 s per step, from 0.54 s at strength 0.1 to 2.95 s at 1.0.

## Inpainting: the mask holds, the tiger doesn't always

As strength rises, the masked region changes more: the change inside the mask grows from 40.0 at strength 0.5 to 78.6 at 1.0. Outside the mask, the photo mostly survives, but not exactly: more than 24 pixels from the mask, each output of the strength sweep differs from the photo by about 7.0 levels. Across the ten default runs, 96.6% of the variance is inside the mask, which covers 13.2% of the image.

The tiger is the problem. By eye, four of the ten default runs are clearly broken (a tiger on a post, a white blob, horizontal bands, and a tiger lying in a block-shaped hole), and most of the rest have stray blocks below the seat. At one seed, strength 0.9 and 1.0 break too. A likely reading, not tested here: a text-to-image model at half its native size is a poor fit for this job. By eye, the number of steps (except that one seed broke at 100 steps) and the wording of the prompt made no visible difference, and one sub-experiment lost 8 of its 10 images to a file-name collision.

## Compel: emphasis, a bug, and a blend that swaps the subject

**Emphasis changes details, not the subject.** From `humanoid---` to `humanoid+++++` (word weights 0.73 to 1.61), by eye, the robot, table, and pasta stay at all three seeds; at one seed, the strongest levels add mechanical detail and a glass of milk. The change from the plain prompt's image is 8.02 to 19.24 at one seed and 5.34 to 15.65 at the other, against 62.10 on average between two seeds of the plain prompt. One catch: Compel builds SDXL's second, pooled embedding from the raw text, so the plus and minus signs themselves reach the model as characters. With SDXL's own encoders, the emphasis prompts move the token conditioning by only 0.004 to 0.040, but the pooled embedding by 0.116 to 0.261.

**The March blending runs never blended.** The blending prompts were written with square brackets, copied from the course's example script:

`["a humanoid robot eating pasta", "a van gogh painting"].and(0.8, 0.2)`

Compel only reads `.and()` and `.blend()` after a list in *parentheses*. It read each bracketed string as one plain prompt, so the "weights" were just digits in the text. The images agree. At each seed, all nine weights, from (1.0, 0.0) to (0.2, 0.8), give by eye the same van Gogh-like painting of the robot: each of the other eight differs from the (1.0, 0.0) image by only 4.13 to 5.15 at one seed and 5.81 to 7.80 at the other, not growing with the weight, and CLIP rates them about equally van Gogh-like (a spread of 0.006). The style shows up at "weight 0" because the text names it. Those runs say nothing about blending, and 37 of the 76 Compel images came from such strings.

<!-- [[figure (pop-out): ga17c_4b_bracket.png above ga17c_4b_blend.png, from hw12_experiments/exp4_ga17c_compel_rerun/analysis/figures/. Top: March, by eye, one painting per seed at every weight. Bottom: the rerun with the weights applied, a robot that turns, by eye, into a skeleton or a bust and then a portrait or a landscape. Suggested: a swipe or toggle between the two rows of one seed.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/ga17c_4b_bracket_blend.dark.webp"><img src="../figures/site/ga17c_4b_bracket_blend.light.webp" alt="Two blocks of generated images, each with rows for seeds 42 and 123 and nine weight columns. In the top block, each row repeats one painterly robot eating spaghetti, nearly unchanged. In the bottom block, a photographic white robot grays and turns skeletal toward the middle, and the rightmost columns become painted landscapes with trees." loading="lazy"></picture>

*Plate 1.* Compel sweep 4B, “a humanoid robot eating pasta” and “a van gogh painting” at nine (content, style) weights, seeds 42 and 123. Top: the March run, whose bracketed prompts Compel read as plain text, so the weights were never applied. Bottom: the November rerun, `blend` arm, with the weights applied to both the token conditioning and the pooled embedding. The rerun's (1.0, 0.0) image is the plain prompt's image.

<!-- /github -->

**The rerun, with the weights applied.** The blending sweep was rerun in November on an A10 GPU, with March's content and style prompts, seeds, model, and steps, and the torch, Diffusers, and Transformers versions that March's notebooks printed (that output isn't in the repository, and Compel's version wasn't printed). Compel 2.3.1, set up as in the course script with SDXL's two text encoders, can't apply `.blend()`, or `.and()` when a weight isn't 1, so the rerun applies Compel's arithmetic itself, in two arms: `blend`, which also mixes the two prompts' pooled embeddings by the weights (Compel doesn't), and `and`, Compel's conjunction. Before any image was made, the rerun checked that every new prompt parses to the intended weights and that the conditioning moves with them. Four check images, with March's prompt strings and seeds, differ from March's images by only 0.39 to 0.83 per pixel on average, so the rerun closely reproduces March, and the differences in the blending images come mostly from how the prompts were encoded.

The blend did move the image from the content prompt toward the style prompt as the style weight grew, with small reversals. The change from the plain image grows from 11.40 and 10.18 at style weight 0.1 to 43.55 and 45.40 at 0.8, and CLIP's van Gogh similarity rises from 0.091 and 0.107 at 0.0 to 0.265 and 0.282 (two seeds). But it did not paint the robot in the style. By eye, the robot turns gray and skeletal, becomes a skeleton or a skeletal bust at (0.5, 0.5), and from (0.4, 0.6) or (0.3, 0.7), the picture is a van Gogh-like landscape, or once a portrait of a bearded man, with no robot and no pasta. CLIP agrees: the similarity to "a humanoid robot eating pasta" stays near 0.337 to 0.380 up to style weight 0.3 and falls to 0.070 to 0.146 from 0.6. **By eye, at no weight is there a robot eating pasta painted like van Gogh.** With pencil and watercolor, by eye, the high-style images at both seeds show a subject the content prompt doesn't name: a pencil portrait of a young woman, watercolor flowers or houseplants, likely what each style prompt draws on its own (not generated here).

<!-- [[figure (pop-out): ga17c_4c_blend.png, the three styles at (0.8, 0.2), (0.5, 0.5), and (0.2, 0.8), two seeds each. By eye, the robot at the table, then gray robots and skeletons, then another subject.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/ga17c_4c_blend.dark.webp"><img src="../figures/site/ga17c_4c_blend.light.webp" alt="Grid of generated images: six rows (van Gogh, pencil, and watercolor, two seeds each) by three weight columns. The left column shows a white robot eating spaghetti in every row. In the right column, the van Gogh rows show painted landscapes with trees, the pencil rows gray portraits of women, and the watercolor rows flowers and potted plants." loading="lazy"></picture>

*Plate 2.* The rerun's blend of the robot prompt with each of three styles (van Gogh, pencil, and watercolor) at weights (0.8, 0.2), (0.5, 0.5), and (0.2, 0.8), two seeds each: the robot at the table, then gray robots and skeletons, then another subject.

*Plate 3, live:* [One robot prompt, three styles](https://ryanjosephkamp.github.io/generative-ai-studies/ldm-control-study/#plate-3), a live plate on the book's site.

<!-- /github -->

<!-- [[demo: a weight slider that snaps to the nine style weights the rerun ran (0.0 to 0.8, in steps of 0.1) and shows, for seed 42 or seed 123, the rerun's blend image at that weight from the committed contact sheet, beside the March image at the same nominal weight (from ga17c_4b_bracket.png; the March weights are digits in the text, never applied), with the measured change from the plain image and the two CLIP similarities from per_image.csv. Full-size images exist in the repository only for (1.0, 0.0), (0.7, 0.3), (0.5, 0.5), (0.4, 0.6), and (0.2, 0.8); label the others "contact-sheet size". No interpolation between weights.]] -->
<!-- github -->

*Plate 4, live:* [A bracketed prompt and a weighted blend](https://ryanjosephkamp.github.io/generative-ai-studies/ldm-control-study/#plate-4), a live plate on the book's site.

<!-- /github -->

One contrast stands out: by eye, the March strings, which named both prompts in one bracketed string, kept the robot at the table in the van Gogh and watercolor looks, and in a gray, loosely sketched look for pencil (the 4C bracket sheet in the repository). Mixing the two encodings traded one subject for another instead. This rests on two seeds, one content prompt, and three styles.

Compel's other operator, `.and()` (the `and` arm), also responds to the weights, but less cleanly. Its (1.0, 0.0) image is already not the plain image (a change of 23.79 and 19.72), because the conjunction appends an empty prompt's tokens and takes its pooled embedding from a string that names van Gogh. By eye, it also loses the robot by (0.4, 0.6), and at one seed, it breaks down into a collage of small fragments from (0.5, 0.5).

<!-- [[figure (pop-out): ga17c_4b_and.png, the conjunction arm at nine weights, two seeds.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/ga17c_4b_and.dark.webp"><img src="../figures/site/ga17c_4b_and.light.webp" alt="Grid of generated images, rows for seeds 42 and 123 by nine weight columns. Both rows start with a white robot eating spaghetti that grays and turns skeletal toward the middle. Rightward, the seed 42 row dissolves into a blurry patchwork texture, and the seed 123 row becomes a painted tree in front of a house." loading="lazy"></picture>

*Plate 5.* Compel sweep 4B in the rerun's `and` arm (Compel's conjunction, 154 tokens), seeds 42 and 123. The (1.0, 0.0) image is not the plain prompt's image.

<!-- /github -->

## SEGA: edits that grow, and a removal test with nothing to remove

SEGA's edits grow with edit guidance, and lower thresholds spread them over more of the image. Lowering the threshold from 0.99 to 0.75 raises the change from one seed's unedited face from 6.04 to 12.41. From edit guidance 2 to 20, the change grows from 3.05 to 16.12 (against each seed's image at guidance 1, mean of three seeds). By eye, the smile appears at different guidance for different seeds, one seed's face becomes a different man, and the largest guidance gives a wide grin without obvious artifacts. A second edit still works with the smile on: by eye, glasses appear, at one seed, at every pair of smile and glasses strengths tried, and beard and frown work, while "young, youthful" barely changes the face.

The removal test was meant to take glasses off a face, but by eye, neither face it used wears glasses. It says nothing about removal.

## LEDITS++: guidance and threshold decide; skip 0.0 to 0.6 did not, at the defaults

LEDITS++ removed the glasses from its photo reliably at its defaults. By eye, the glasses are gone in all ten default runs, at every skip from 0.0 to 0.6, and at every inversion-step count from 10 to 100, all at the default guidance and threshold. They stay at edit guidance 0.5 and at threshold 0.99, and at guidance 1.0 in one of two runs, so at that setting, run-to-run noise decides. Each swept edit setting had only two or three runs, and they were not seeded.

Skip changes little within 0.0 to 0.6: edited outputs differ from the photo by 5.59 to 5.98 across the seven skips tried (means of three runs), and the ten single runs at the default skip of 0.2 differ from it by 5.71 to 5.91. More inversion steps bring the output closer to the photo, with diminishing returns (7.49 at 10 steps, 5.39 at 100), while the time grows from 0.70 to 5.69 s.

## Ten runs at the defaults

<!-- [[table (pop-out): Table V of the paper, the five methods' run-to-run variation (RMS standard deviation, mean per-pixel standard deviation, MAD, and CV) and their time per image at the defaults. LEDITS++ marked as unseeded repeat runs. Keep the caption's note that the pixel statistics were measured on the March images, which aren't in the repository.]] -->
<!-- github -->

**Table V.** Ten runs of each method at its defaults (Experiment 7). Pixel statistics across the ten images (0 to 255 scale, except the ratio CV; variance divides by *n*), measured on the saved images, which are not in the repository, and typed. Time: mean (sample SD) per image on the H100; First: the first call in each group's full run. <sup>\*</sup>LEDITS++ runs were not seeded: repeat runs, not seeds.

<table><thead><tr><th>Method</th><th>RMS SD</th><th>Mean SD</th><th>MAD</th><th>CV</th><th>Time, s</th><th>First, s</th></tr></thead><tbody><tr><td>LEDITS++<sup>*</sup></td><td>4.77</td><td>3.63</td><td>2.97</td><td>0.0702</td><td>2.848 (0.031)</td><td>5.765</td></tr><tr><td>Img2img</td><td>15.91</td><td>12.96</td><td>10.55</td><td>0.1873</td><td>1.613 (0.002)</td><td>3.116</td></tr><tr><td>Inpainting</td><td>24.23</td><td>9.56</td><td>8.03</td><td>0.0810</td><td>1.796 (0.025)</td><td>3.317</td></tr><tr><td>Compel</td><td>53.39</td><td>52.42</td><td>44.91</td><td>0.4359</td><td>1.622 (0.002)</td><td>2.627</td></tr><tr><td>SEGA</td><td>60.26</td><td>59.35</td><td>50.68</td><td>0.5560</td><td>1.338 (0.064)</td><td>3.543</td></tr></tbody></table>

<!-- /github -->

In these five setups at their defaults, the methods that start from an image varied less across ten runs than those that start from text. By RMS pixel standard deviation (measured on the March images, which aren't in the repository): LEDITS++ 4.77, img2img 15.91, inpainting 24.23, Compel 53.39, and SEGA 60.26. Each text-only setup varied 2.2 to 12.6 times as much as each image-anchored one.

Three caveats keep this from being a law about methods. Each setup has its own combination of model, prompt, and image size, and the image-anchored numbers depend on the setting chosen (at strength 1.0, img2img is nearly text-to-image). The order of img2img and inpainting flips with the measure, because inpainting's variation sits in the small masked region. And the LEDITS++ runs were not seeded: their 4.77 is a fair measure of variation across fresh noise, but those runs cannot be reproduced.

At the defaults, SEGA took 1.34 s per image, img2img 1.61 s, Compel 1.62 s, inpainting 1.80 s, and LEDITS++ 2.85 s (Compel's time leaves out its prompt encoding, and LEDITS++'s includes the inversion), with first calls of 2.6 to 5.8 s. These times compare setups, too: SEGA is Stable Diffusion 1.4 at 512 pixels, img2img and Compel are SDXL at 1024, and the step counts differ.

## What this study does not show

- Anything about image quality or about which method is "best." The pixel measurements count how much images changed, and CLIP measures only how close an image is to a text.
- Interactions between settings: the sweeps mostly changed one setting at a time.
- Anything about SEGA removing an attribute, or about LEDITS++ skip above 0.6 (never run).
- A general rule for blending prompts: the rerun used two seeds, one content prompt, and three styles.
