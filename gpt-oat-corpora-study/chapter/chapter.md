# *Walking a tightrope*: hyperparameter sensitivity of a small GPT on held-out text

*Coursework for CS 6078 Generative AI, Spring 2026 (Assignment 10); Extended November 2026.*

The assignment behind this study trained a small GPT decoder from scratch on three texts, changed seven hyperparameters one at a time around a baseline, and ranked them by how much each moved the loss. The model is a decoder-only transformer in the style of nanoGPT, with the GPT-2 tokenizer; the course's textbook (*Hands-On Generative AI with Transformers and Diffusion Models*, by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, O'Reilly, 2024) covers transformers in chapter 2. The March submission measured its loss on one random batch of the training text, with one run per configuration. This chapter describes a rerun that trains the same 25 configurations on the first 90% of each text and scores them on the held-out rest, with three seeds.

*Limitations*: Every rerun result is for one training recipe (Adam at a constant learning rate, no warmup or decay), one held-out split, and three seeds per configuration. Losses are compared within a text, never across texts, because the texts and their held-out parts differ. "Best" means the lowest mean over the three seeds unless a sentence says otherwise.

## The model, the texts, and the split

- **Model:** a GPT decoder with 7,233,536 parameters at the baseline (4 layers, 4 heads, 128-dimensional embeddings, batch 32, a 64-token context, 1,000 steps, learning rate 0.001). Its input and output embeddings share one matrix, which alone holds 89% of the parameters.
- **Texts:** Tiny Shakespeare from the char-rnn repository (338,025 tokens), a King James Bible file (1,024,247 tokens), and The War of the Worlds from Project Gutenberg with the Project Gutenberg header and footer removed (84,996 tokens). Where the Bible file came from isn't recorded. The King James Version is in the public domain in the United States; in England, Wales, and Northern Ireland, Cambridge University Press administers the Crown's rights in it under royal letters patent.
- **Split:** the last 10% of each text's tokens is held out, and training batches come only from the rest. The held-out part differs in content from the training part (the Bible's runs from Acts 22 to the end of Revelation), and 441 to 656 of its distinct tokens per text never occur in training. That shift is the same for every configuration of a text.

## The design

- **25 configurations per text:** seven parameters swept one at a time, the baseline counted as a value of every sweep: iterations 500 to 10,000, layers and heads 1 to 8, embedding size 64 to 512, batch size 8 to 64, context length 32 to 256, and learning rate 0.0001 to 0.01.
- **Three seeds,** paired: within a seed, runs that share the baseline's parameter shapes start from the same weights, and runs that share its batch size and context draw the same batches, so differences are taken seed by seed.
- **Two held-out scores:** the native score tiles the held-out part with whole windows of the model's own context length, which gives longer-context models easier positions; the fixed-context score predicts the same tokens from exactly the previous 32 for every model. Training loss uses the native score's windows, on parts of the training text. Numbers below are native unless a sentence says otherwise.
- **189 training runs** in 1.9 hours on one NVIDIA A10 GPU. The five iteration settings come from one 10,000-step run per text and seed: with a constant learning rate and the same batches, a shorter run is the start of a longer one.
- **Statistics:** a parameter's range (largest minus smallest seed-mean loss over its values), the seed range of a statistic (a range over three seeds, not a confidence interval), and 95% t intervals with 2 degrees of freedom for seven contrasts named before the results.

## Training length and held-out loss

<!-- [[figure (pop-out): hw10_rerun/analysis/figures/fig1_learning_curves.png, held-out (native and fixed-context) and training loss of the 10,000-step run against steps and passes over the rerun's training part; hollow circles are the March runs' training-batch loss, a different measure, and the March Bible was a different file.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig1_learning_curves.dark.svg"><img src="../figures/site/fig1_learning_curves.light.svg" alt="Three line-chart panels, titled Tiny Shakespeare, King James Bible, and The War of the Worlds. In each, the dashed training curve falls steadily near the hollow circles. The two held-out curves nearly overlap; they turn up late for Shakespeare, keep falling for the Bible, and level off and then climb steeply for The War of the Worlds." loading="lazy"></picture>

*Plate 1.* Learning curves of the 10,000-step run (seed means): native held-out loss (solid, shaded over the seed range), fixed-context held-out loss (dotted), and training loss (dashed), against steps (bottom axis, log scale) and passes over the rerun's training part (top axis). Hollow circles are the March runs' training-batch loss at the five iteration settings, one run each; they measure a different quantity, and the March Bible was a different file.

<!-- /github -->

Training loss of the 10,000-step run falls at every scoring step on every text and in every seed. Held-out loss does not:

- **The War of the Worlds** (84,996 tokens): held-out loss is lowest at 750 steps (20.1 passes over the training part) in two seeds and 1,500 (40.2 passes) in the third. After 2,000 steps, it rises at every scoring step in every seed, to 9.272 at 10,000 steps, while training loss falls to 0.661. The gap between them grows from 1.201 at 1,000 steps to 8.611.
- **Tiny Shakespeare:** lowest at 5,000 steps (33.7 passes) in all three seeds; the seed mean at 10,000 steps is 0.241 higher.
- **King James Bible:** the seed mean still falls at 10,000 steps (4.608, 22.2 passes), though only a little after 8,000 (4.620), and one seed's lowest point is at 8,000.

So at the baseline's batch size and context length, held-out loss reached its lowest point at 20.1 to 40.2 passes on The War of the Worlds (depending on the seed) and 33.7 on Shakespeare, and the Bible's seed mean was still falling at 22.2. That fits a reading in which passes over the text decide where training stops helping, but three texts that differ in size, genre, era, and held-out content cannot test it. On The War of the Worlds, the batch and context runs that see two or four times the baseline's tokens per step (batch 64 and contexts 128 and 256) don't fit it: their seed means are lowest at 500 to 1,000 steps, at 40.2 to 53.5 passes, against 20.1 for the baseline shape's seed mean.

The samples do not show the memorization directly: the longest run of consecutive words from any 10,000-step sample (prompt excluded; words matched exactly, with punctuation and case) that appears anywhere in its own text is 3, 6, and 7 words for Shakespeare, the Bible, and The War of the Worlds. The evidence is the training loss, which falls to 0.661 on The War of the Worlds at 10,000 steps, while the growing gap between held-out and training loss shows overfitting.

<!-- [[figure (pop-out): hw10_rerun/analysis/figures/fig5_gap_vs_passes.png, held-out minus training loss against passes over the training part, for every run and scoring step.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig5_gap_vs_passes.dark.svg"><img src="../figures/site/fig5_gap_vs_passes.light.svg" alt="Scatter plot on a log horizontal axis, its points stacked in vertical columns and colored by text. Up to 10 passes, the points stay below 2, the King James Bible ones a little above the others. Beyond that the spread widens, and The War of the Worlds points climb steeply, the highest above 8." loading="lazy"></picture>

*Plate 2.* Native held-out loss minus training loss against passes over the training part (log scale), for every run and scoring step, colored by text.

*Plate 3, live:* [Where held-out and training loss part](https://ryanjosephkamp.github.io/generative-ai-studies/gpt-oat-corpora-study/#plate-3), a live plate on the book's site.

<!-- /github -->

## The seven sweeps

<!-- [[figure (pop-out): hw10_rerun/analysis/figures/fig2_sweeps.png, native held-out loss against each parameter's values, seed means with seed-range bars, baseline dotted.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig2_sweeps.dark.svg"><img src="../figures/site/fig2_sweeps.light.svg" alt="Seven line-chart panels in two rows: training iterations, layers, attention heads, embedding size, batch size, context length, and learning rate. Each has one line per text, with The War of the Worlds highest throughout. Learning rate traces a U, embedding size climbs steeply at 512, and The War of the Worlds shoots up at 10000 iterations." loading="lazy"></picture>

*Plate 4.* Native held-out loss against each parameter's values, baseline included (dotted line), seed means with bars over the seed range; the value axes are on a log scale except for layers and heads. The iteration panel is the learning curve of the paper's Fig. 1 at five steps; every other panel is at 1,000 steps. Absolute losses differ across texts with their content and are compared only within a text.

<!-- /github -->

**Learning rate.** The baseline's 0.001 has the lowest seed-mean held-out loss on all three texts, and 0.003 is not better on any; seed by seed, 0.001 is lowest in 8 of 9 text-seed pairs. The runs do not show 0.001 to be better than 0.003 either: the interval for their difference includes zero on every text under the native score, and excludes it only on The War of the Worlds under the fixed-context score. 0.0001 trains slowly in 1,000 steps, and 0.01 is the noisiest setting on Shakespeare and the Bible.

**Embedding size.** Wider than 128 is worse at 1,000 steps: 512 is worse than 128 by 1.267, 1.139, and 0.845, and 256 by 0.166, 0.208, and 0.325, all six with intervals that exclude zero under the native score. The 512-dimensional model (38.4 million parameters) also has high loss on its own training text (6.329, 6.001, 6.560) and a smaller held-out-minus-training gap than the baseline, so it underfits after 1,000 steps of this recipe rather than overfitting. Why was not tested. On The War of the Worlds, 64 is lower than 128 by 0.137, in a contrast chosen after the results were seen (its interval under the fixed-context score includes zero); on Shakespeare, 64 is worse than 128 by 0.186.

**Batch size.** Batch 64 has the lowest seed-mean loss on every text at 1,000 steps, but none of its intervals against 32 excludes zero, and it has seen twice the tokens. Compared with the baseline shape at the same number of tokens seen, the run that took more optimizer steps was lower in 8 of the 9 batch comparisons (and in 16 of 18 with the context runs), seed means without intervals. That comparison can't separate batch size from the number of steps.

<!-- [[figure (pop-out): hw10_rerun/analysis/figures/fig8_context_both_scores.png, the context-length sweep under the native and the fixed-context score, seed means.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig8_context_both_scores.dark.svg"><img src="../figures/site/fig8_context_both_scores.light.svg" alt="Line chart of six lines over four context lengths, a solid native and a dashed fixed-context line per text. The War of the Worlds pair runs high, the other two low, and all dip at 64. Each dashed line sits just below its solid partner until 256, where it ends slightly above for Shakespeare and The War of the Worlds and meets it for the Bible." loading="lazy"></picture>

*Plate 5.* The context-length sweep under the native score and the fixed-context score, seed means.

<!-- /github -->

**Context length.** The baseline's 64 has the lowest seed mean on every text, but seed by seed, it's lowest in only 3 of 9 text-seed pairs, and the sweep is near flat on the Bible and The War of the Worlds. Context 256 is worse than 32 on Shakespeare and The War of the Worlds under both scores. The fixed-context score, which removes the long-context models' easier positions, makes 256 look worse still on Shakespeare, so the native result does not come from those easier positions.

**Layers and heads.** One layer has the highest loss in every text and seed, and one head in 8 of 9 text-seed pairs. Otherwise, little changes from 4 layers and 4 heads up: the seed means of 4, 6, and 8 layers are within 0.039 of each other on each text, and of 4 and 8 heads within 0.028.

## Is the ranking the same on every text?

<!-- [[figure (pop-out): hw10_rerun/analysis/figures/fig3_sensitivity_native.png, each parameter's range on each text with seed-range bars; hollow circles are the March training-batch ranges with the baseline counted, a different measure (and for the Bible, a different file).]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig3_sensitivity_native.dark.svg"><img src="../figures/site/fig3_sensitivity_native.light.svg" alt="Dot plot with seven parameter rows, each with a filled dot and a hollow circle per text. Training iterations reaches farthest right, The War of the Worlds dots near 3 (filled) and 5 (hollow); layers, attention heads, and context length stay below 1. Nearly every hollow circle sits to the right of its filled dot." loading="lazy"></picture>

*Plate 6.* Range of native held-out loss per parameter and text (filled), with bars over the seed range of the same statistic. Hollow circles are the March runs' training-batch ranges with the baseline counted: a different measure, and for the Bible, a different file.

<!-- /github -->

With neighbors closer than twice the pooled seed SD joined by ≈:

- Shakespeare: embedding ≈ learning rate > iterations > batch ≈ layers > context ≈ heads
- Bible: embedding ≈ learning rate > iterations > batch > heads ≈ context ≈ layers
- The War of the Worlds: iterations > embedding > learning rate > layers ≈ batch ≈ context ≈ heads

Iterations, embedding size, and learning rate are the top three on every text, and heads and context length are in the bottom three on every text. Training length ranks first only on The War of the Worlds, the smallest text, where its range is the rise in held-out loss from 1,000 steps to 10,000: it matters most there by doing harm. Kendall's W over the three texts is 0.857 (0.848 without iterations); pairwise Kendall's τ_b is 0.714 for Shakespeare and the Bible, 0.714 for Shakespeare and The War of the Worlds, and 0.429 for the Bible and The War of the Worlds. 15 of the 21 pairs of parameters keep their order on all three texts, and 12 in every seed. These numbers describe agreement; no test was run on them. The ranges also depend on the grids: learning rate's is set by 0.0001 on Shakespeare and the Bible and by 0.01 on The War of the Worlds, and iterations' by a twenty-fold span of steps.

<!-- [[figure (pop-out): hw10_rerun/analysis/figures/fig4_rank_agreement_native.png, rank agreement between texts with seed ranges, and each parameter's strict rank on each text.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig4_rank_agreement_native.dark.svg"><img src="../figures/site/fig4_rank_agreement_native.light.svg" alt="Two panels. Left, a dot plot of twelve agreement scores with bars, rows alternating tau-b and rho, on an axis from −1.00 to 1.00; every dot lies between 0.25 and 1.00. Right, a slope chart of the seven parameters&#x27; ranks on the three texts: context length stays at 6, training iterations climbs from 3 to 1, and layers and attention heads cross twice." loading="lazy"></picture>

*Plate 7.* Left: Kendall's tau-b and Spearman's ρ between the texts' sensitivity ranges, with all seven parameters (circles) and without iterations (squares), bars over the seed range. Right: each parameter's strict rank on each text. Native held-out loss.

<!-- /github -->

<!-- [[figure (pop-out): hw10_rerun/analysis/figures/fig6_config_transfer.png, each configuration's seed-mean held-out loss on one text against another, with Spearman's ρ.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig6_config_transfer.dark.svg"><img src="../figures/site/fig6_config_transfer.light.svg" alt="Three scatter plots, one per pair of texts, titled Spearman ρ = 0.87, 0.40, and 0.40. In the Shakespeare-against-Bible panel, the points rise together along a diagonal. In both panels with The War of the Worlds on the vertical axis, most points lie in a low, flat cluster, with one far above, past 9.0, and a few off to the sides near 7.0." loading="lazy"></picture>

*Plate 8.* Each configuration's seed-mean held-out loss on one text against its loss on another, with Spearman's ρ.

<!-- /github -->

**Does a good setting carry over?** Across the 25 configurations, Shakespeare and the Bible rank alike (Spearman's ρ 0.875), and each agrees less with The War of the Worlds (0.402 and 0.402). Most of that difference is training length, which helps the first two texts and hurts the third: without the four non-baseline iteration settings, those two correlations are 0.749 and 0.771, and Shakespeare against the Bible is 0.801. Heads, batch size, context length, and learning rate have the same best seed-mean value on all three texts, though most of those bests are within noise of the runner-up. Iterations and embedding size do not carry over: the Bible's 10,000 steps cost The War of the Worlds 2.974, and The War of the Worlds' embedding of 64 costs Shakespeare 0.186.

<!-- github -->

*Plate 9, live:* [How far each setting moves held-out loss](https://ryanjosephkamp.github.io/generative-ai-studies/gpt-oat-corpora-study/#plate-9), a live plate on the book's site.

<!-- /github -->

## What the March study measured

<!-- [[figure (pop-out): hw10_rerun/analysis/figures/fig7_old_vs_new.png, each configuration's March training-batch loss against its held-out seed mean; the axes measure different things, and the March Bible was a different file.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig7_old_vs_new.dark.svg"><img src="../figures/site/fig7_old_vs_new.light.svg" alt="Scatter plot with a dotted diagonal and one dot per configuration, colored by text. All dots lie above the diagonal, most clustered between 4 and 6 on the horizontal axis, with The War of the Worlds dots highest. Two War of the Worlds dots sit far up and to the left, the topmost near the top of the vertical axis." loading="lazy"></picture>

*Plate 10.* March training-batch loss (one run, the whole text) against the rerun's native held-out loss (seed mean) for each configuration; dotted: equal values. The axes measure different things, and the March Bible was a different file.

<!-- /github -->

- **Its loss was a training-batch loss.** Each March model trained on the whole text, and the reported "final validation loss" was its loss on one more random batch of that text (`train_gpt` in `hw10_scripts/gpt_model.py`). At 10,000 steps, the March model had passed over The War of the Worlds about 241 times, and its training-batch loss was 0.914; the rerun's training loss there is 0.661 and its held-out loss 9.272. On every one of the 50 Shakespeare and War of the Worlds configurations, held-out loss is above the March training-batch loss, a different measure.
- **Its summaries left the baseline out of six sweeps.** Without the baseline, learning rate 0.003 has the lowest March training-batch loss on all three texts, which the report gave as the best rate everywhere; with it, 0.001 is lower on Shakespeare and the Bible, and 0.003 leads only on The War of the Worlds, by 0.018.
- **One run per configuration** gave no measure of noise, and the March study's ranking of learning rate over embedding size on Shakespeare rested on a difference of 0.005 between two ranges.
- **Its Bible was a different file,** one that kept chapter and verse numbers, so its Bible numbers describe another text.

The March training driver, summaries, report, and Bible file aren't in the repository; what's said about them here comes from the March submission.

What carries over is the model, the 25 configurations, the recipe, and the reading that the very low losses after many passes over The War of the Worlds were memorization.

## Limits

- Three seeds: the t intervals are wide (critical value 4.30), and the 42 intervals of the seven named contrasts and the two of the embedding contrast chosen afterward are not adjusted for multiplicity.
- One held-out block per text, at the end; a different block could reorder close neighbors.
- One recipe at 3.4 to 38.4 million parameters, one tokenizer, and a one-at-a-time design, so nothing here is about interactions or other recipes.
- Best values and regrets are picked on the same held-out set they report, so the best losses are optimistic and the regrets biased, by amounts not measured.
- The run used deterministic settings, but a repeat was not checked.

## Reproducing it

From the project folder, `python hw10_rerun/rerun.py --out DIR --device cuda` runs the study into a new folder (it fetches the GPT-2 tokenizer through tiktoken unless `--tokenizer-dir` is given), and `python hw10_rerun/analyze.py --results DIR --out OUT` writes the tables, figures, and summary. The run's records are in `hw10_rerun/results/`, from which `hw10_rerun/analysis/` regenerates byte for byte with the versions in `requirements.txt` (checked on macOS).
