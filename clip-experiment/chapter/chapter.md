# *Lost in the logits*: re-evaluating CLIP on specific vs. general captions

*Coursework for CS 6078 Generative AI, Spring 2026 (Assignment 6); Revised November 2026.*

CLIP (Contrastive Language–Image Pre-training) scores how well a caption matches a photo: it embeds both, takes the cosine similarity, and multiplies it by a learned constant, the logit scale (about 100 for every checkpoint here). A softmax over a set of captions turns those scores into probabilities. The assignment behind this study, written for Chapter 3 of the course textbook (*Hands-On Generative AI with Transformers and Diffusion Models*, by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, O'Reilly, 2024), asked whether CLIP gives a higher score to a more accurate caption. Its answer rested on the caption written as most accurate winning only 42 of its 100 trials. That count is right, but the conclusion drawn from it does not hold up. This chapter says why, and what a controlled rerun found instead.

*Limitations*: The scores are CLIP's similarity scores, not anyone's judgment of which caption is more accurate. The study uses 95 photos and one set of captions, approved by one person with no second rater, and its intervals are conditional on those photos and captions. Its main analysis was chosen after a pilot run.

## The original experiment and what went wrong

<!-- [[table (pop-out): Table I of the paper, the original run's mean probability, SD, wins, and words per caption by position.]] -->
<!-- github -->

**Table I.** The original run: mean probability and its SD over the 100 photos, wins, and mean words per caption, by position (`results/results.csv`).

<table><thead><tr><th>Position</th><th>Mean <i>p</i> (%)</th><th>SD (%)</th><th>Wins</th><th>Words</th></tr></thead><tbody><tr><td>1</td><td>37.09</td><td>31.20</td><td>42</td><td>6.0</td></tr><tr><td>2</td><td>29.16</td><td>25.53</td><td>26</td><td>4.6</td></tr><tr><td>3</td><td>25.72</td><td>27.29</td><td>25</td><td>4.3</td></tr><tr><td>4</td><td>5.64</td><td>15.25</td><td>5</td><td>3.9</td></tr><tr><td>5</td><td>1.98</td><td>8.06</td><td>2</td><td>3.9</td></tr><tr><td>6</td><td>0.41</td><td>1.73</td><td>0</td><td>3.9</td></tr></tbody></table>

<!-- /github -->

The script gave OpenAI's CLIP ViT-L/14 six captions per photo, written to run from "very accurate" (position 1) to "very inaccurate" (position 6), and put all six in one softmax. Position 1 won 42 of its 100 trials. Rerunning the experiment at the pinned checkpoint reproduces every logged probability, with a largest difference of 0.0000039, so the arithmetic was right. Three things were not:

- **Many "most accurate" captions did not fit.** The captions followed the labels in the photo URL list, not the photos. On one reader's look at each photo, made after the scores were known, 24 of the position-1 captions name a subject that is not there (the "zebra" is a red-eyed tree frog; the "rocket" is the Sun) and 16 more get a detail wrong. Where the caption fits, it won 38 of 60 rows; where the subject is wrong, 3 of 24; and where a detail is wrong, 1 of 16. Those are rows of the log, which holds two photos twice; on distinct photos, it's 38 of 59 against 3 of 23. The split is post hoc, but the gap is large (Fisher's exact test p = 0.000024 on rows, taking the labels as given).
- **True captions competed.** Positions 1 to 3 were all meant to be true, so where they fit the photo, a win by position 2 means CLIP scored a less specific true caption higher, not that it picked a wrong one. On the wrong-subject rows, all three followed the same wrong label (only position 1 was labeled), and 9 of the 26 position-2 wins are there. All three true-meant captions outscored all three false-meant ones in 77 rows.
- **Length grew with specificity.** Position 1 averaged 6.0 words against 4.6 to 3.9 for the others, and within a photo, word count and logit correlate at r = 0.43.

<!-- [[figure (pop-out): study/results/figures/fig7_temperature.png, the original run's mean probability by position at logit scales 100, 50, 25, and 10; the winners are the same at every scale.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig7_temperature.dark.svg"><img src="../figures/site/fig7_temperature.light.svg" alt="Line chart of mean probability against caption positions 1 to 6, one line for each logit scale: 100, 50, 25, and 10. All four drop sharply between positions 3 and 4; scale 100 is steepest, highest at position 1 and lowest at 6, while scale 10 is flattest, lowest at positions 1 to 3 and highest at 4 to 6." loading="lazy"></picture>

*Plate 1.* The original run's mean probability by position, recomputed from the logged probabilities at logit scales 100, 50, 25, and 10. The winner of each photo is the same at every scale, as it must be when the logits are only rescaled.

<!-- /github -->

The probabilities also carry the logit scale. Recomputing the logged run at smaller scales changes every mean probability, but not their order by position, and no winner (a rescaling cannot change one). The scale sets how far apart the position means are, so ranks and margins carry the comparison.

## The controlled study

<!-- [[figure (pop-out): study/results/figures/fig1_explainer.png, the red-eyed tree frog as CLIP's processor crops it (redrawn for the figure), its four captions, and one fixed set and its near-miss set at L3. Photo by Stephanie LeBlanc on Unsplash (https://unsplash.com/photos/JLMEZxBcXCU), used under the Unsplash License.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig1_explainer.dark.webp"><img src="../figures/site/fig1_explainer.light.webp" alt="A green frog with large red eyes and a blue flank grips an orange branch, beside four captions running from &#x27;a photo of an animal.&#x27; to &#x27;a photo of a red-eyed tree frog on a branch.&#x27; Below, two bar charts each give &#x27;a tree frog&#x27; 100% and every other option &lt;1%: nine unrelated captions on the left, four other kinds of frog on the right." loading="lazy"></picture>

*Plate 2.* One photo (`animals_img_7`) as CLIP's processor crops it (redrawn for the figure, whose resize can differ by a pixel), its four true captions, and two of its sets at L3, scored by ViT-L/14 (LAION-2B): one draw of the fixed arm, with the same nine L2 false captions it uses at every level, and the near arm's four near misses. Photo by Stephanie LeBlanc on Unsplash (`https://unsplash.com/photos/JLMEZxBcXCU`), used under the Unsplash License.

<!-- /github -->

- **Photos:** 95 of the 98 distinct original photos, from Unsplash under the Unsplash License. They ship with the repository, and each photographer is credited in `HW6_images/README.md` and `study/photos.csv`. They are public on the web, so they may be in any of the three models' training data; that was not checked.
- **Captions:** up to four true captions per photo in one template, "a photo of ...": L1 superordinate ("a photo of an animal."), L2 basic ("a photo of a frog."), L3 subordinate ("a photo of a tree frog."), and L4, the most specific plus a visible detail, a short phrase, or both ("a photo of a red-eyed tree frog on a branch."). Only 59 photos have an L3, 3 to 10 per category, so every comparison with L3 is over those photos (43 without the named captions below). 16 L3 captions name a particular place, product, or object, and 2 give a lion's sex rather than a kind.
- **The fixed arm (the main comparison):** each set holds the true caption and nine false captions from other categories, and the same nine serve all of the photo's levels. A change in score across levels can then come only from the true caption.
- **Other arms:** false captions drawn from the same level as the true one (the far arm), and four near misses drafted for each photo that are false for it (the near arm).
- **Length:** a padded version lengthens the true caption to the photo's L4 length with filler such as "a clear, sharp color photo of ...", and the false captions with the same filler (in the fixed arm, to the same length). The L4 caption itself is never padded.
- **Models:** ViT-B/32 and ViT-L/14 trained on LAION-2B (the size comparison), and OpenAI's ViT-L/14, the original checkpoint, reported beside them. LAION withdrew the LAION-5B data set, of which LAION-2B is the English part, in December 2023 after a report of links to child sexual abuse material, and released a cleaned version in 2024; the two LAION checkpoints were trained on the original data and remain published.
- **Measure:** the logit margin, the true caption's score minus the best false caption's, averaged over each photo's draws, with bootstrap intervals over photos.

## The true caption's mean score rises with specificity

<!-- [[figure (pop-out): study/results/figures/fig4_level_differences.png, the paired level differences with 95% intervals in the fixed, far, and near arms, for margin and top-1; the top-left panel is the main result.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig4_level_differences.dark.webp"><img src="../figures/site/fig4_level_differences.light.webp" alt="Six forest-plot panels in three rows: level contrasts per model as markers on interval bars beside a zero line, plus size-contrast rows. In the top two rows, the per-model left-panel points sit right of zero and right-panel points hug zero except the first group; in the bottom row most sit left of zero. Asterisks appear only top left." loading="lazy"></picture>

*Plate 3.* Every paired difference between levels, with 95% intervals, by arm and measure. The top-left panel is the main result.

<!-- /github -->

In the fixed arm, ViT-L/14's mean margin rose by +4.83 logits from L1 to L2, +1.49 from L2 to L3, and +2.49 from L3 to L4; ViT-B/32's by +4.82, +1.52, and +2.40. All 12 of these level tests for the two LAION models, plain and padded, have p < 0.01 after Holm adjustment, on 95 photos for the first step and 59 for the other two. OpenAI's checkpoint moves the same way (not tested). Most of the rise is from superordinate to basic.

**Not length, for the first two steps.** Padded to one length, the first two steps keep their sign and similar size (ViT-L/14: +5.10 and +1.42). The padded third step isn't a fair check, because the filler alone lowers a caption's score on average and the L4 caption is never padded.

**Without named things, the subordinate step halves.** Without the 16 L3 captions that name a place, product, or object, ViT-L/14's L2-to-L3 step falls from +1.49 to +0.75 on 43 photos, and its interval still excludes zero. Most of the named captions are in three categories (space, architecture, and technology), so the drop is not shown to come from naming alone.

**A check without false captions agrees.** A caption's cosine to its own photo, minus its mean cosine over all 95 photos, rises on average at every step for all three models; for ViT-L/14, it rises from L3 to L4 in 59 of 59 photos.

<!-- github -->

*Plate 4, live:* [Each photo's true captions, set at CLIP's score](https://ryanjosephkamp.github.io/generative-ai-studies/clip-experiment/#plate-4), a live plate on the book's site.

<!-- /github -->

## Level-matched false captions overstate the effect

<!-- [[figure (pop-out): study/results/figures/fig3_margin_decomposition.png, the true caption's mean logit against the best false caption's in the fixed, far, and near arms, by level, for the three models.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig3_margin_decomposition.dark.svg"><img src="../figures/site/fig3_margin_decomposition.light.svg" alt="Three line-chart panels, one per model, levels L1 to L4 across and mean logit up the side. In each, the true-caption line climbs steadily, sitting lowest in the OpenAI panel; below it, the solid fixed-arm line stays flat near 15, the dashed far-arm line ends lowest at L4, and the dotted near-arm line starts at L2 and climbs steeply toward it." loading="lazy"></picture>

*Plate 5.* Mean logit of the true caption (colored) and of the best false caption in the fixed, far, and near arms (gray), plain captions, with 95% bootstrap intervals. The margin is the gap between them. L3 points are over 59 photos, so read level changes from the paired contrasts, not from these means.

<!-- /github -->

When the false captions come from the same level as the true one, they get easier from L1 to L4 (on average, at every step for the two LAION models). In that design, 44% of ViT-L/14's margin increase from L1 to L4 comes from the false captions, not the true one (42% for ViT-B/32 and 28% for OpenAI's). Any comparison across levels with level-matched false captions needs to split the margin into its two parts.

<!-- github -->

*Plate 6, live:* [The margin change, split between the true caption and the false captions](https://ryanjosephkamp.github.io/generative-ai-studies/clip-experiment/#plate-6), a live plate on the book's site.

<!-- /github -->

## Against unrelated captions, top-1 accuracy barely moves

<!-- [[figure (pop-out): study/results/figures/fig2_top1_by_level.png, top-1 rate by level in each arm for the three models, with chance marked.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig2_top1_by_level.dark.svg"><img src="../figures/site/fig2_top1_by_level.light.svg" alt="Four line-chart panels, top-1 rate from 0 to 1.0 against levels, each with three model lines and a dashed chance line near the bottom. In three panels the lines rise slightly from L1 to L2, then run flat along the top; in the bottom-right one they slope down toward L4, OpenAI&#x27;s ViT-L/14 furthest, ending between the 0.6 and 0.8 gridlines." loading="lazy"></picture>

*Plate 7.* Top-1 rate by level for the three models in each of the four arms, plain captions, with 95% bootstrap intervals; the dashed line is chance. L3 points are over 59 photos.

<!-- /github -->

Against unrelated false captions, the true caption ranks first almost always: 0.975 to 0.995 at L1 and at least 0.998 at L2 to L4 (plain captions). Top-1 rises a little from L1 to L2 and then sits near the ceiling; those sets are too easy for top-1 to answer the question, so the evidence is in the margin.

## CLIP can miss one changed detail

Against its four near misses, ViT-L/14 ranked the true L4 caption first in 84 of 95 photos. All 11 losses went to a near miss with one changed attribute or phrase (by the per-draw scores, which the pipeline rebuilds but the repository doesn't keep): "a tuskless African elephant on dry grassland" over the tusked one, a black MacBook over a silver one, "the Chicago skyline beside the Pacific Ocean" over "beside Lake Michigan". OpenAI's checkpoint ranked the true caption first in 67. The near misses are closer to the true caption at higher levels by construction, so the falling near-arm margin does not show that specificity hurts.

## Confidence

<!-- [[figure (pop-out): study/results/figures/fig5_calibration.png, reliability diagrams for the 5 near-arm cells where calibration was measured (filled circles at the model's own scale, open squares after temperature scaling), and the true margin against the null gap at five candidates.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig5_calibration.dark.svg"><img src="../figures/site/fig5_calibration.light.svg" alt="Grid of twelve panels: three rows, one per model, by four columns. The first column and one more panel are blank but for a &#x27;too easy to measure&#x27; note; the rest of the first three columns show jagged lines around a dashed diagonal. In the right column, a solid true-margin line climbs steeply and a dashed one falls toward the low null gaps by L4." loading="lazy"></picture>

*Plate 8.* Reliability diagrams for the near-arm cells, at the model's own scale (filled circles) and after temperature scaling (hollow squares); a cell where accuracy is above 0.95 is too easy to measure and left empty. Right: the true caption's margin (circles) against the null gap (crosses, with intervals) at five candidates, far arm solid and near arm dashed.

<!-- /github -->

A softmax always picks a winner. With no true caption among ten false ones, the top caption still got 0.64 of the probability on average (ViT-L/14, fixed arm). That's how a closed set works, not a calibration failure. By the study's rule, calibration was measured only where accuracy was 0.95 or below: 5 near-arm cells of 45. In all 5, mean confidence was below accuracy: ViT-L/14 at L4 was right 0.884 of the time at a mean confidence of 0.786. No interval was computed for that gap.

## Model size

No size difference was detected in plain captions, between two LAION models that also differ in patch size and training run (ViT-L/14 minus ViT-B/32: +0.00, −0.03, and +0.09). Two padded differences pass the test, but they come mostly from how the two models score the filler, so they don't show a size effect of specificity. With two sizes from one family and 59 photos for the L3 steps, "not detected" is not "no difference".

## The six-position design, redone

<!-- [[figure (pop-out): study/results/figures/fig6_replication.png, wins and mean probability by position for OpenAI's ViT-L/14, original captions against rewritten ones.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/fig6_replication.dark.svg"><img src="../figures/site/fig6_replication.light.svg" alt="Two grouped bar charts side by side, caption positions 1 to 6 across, an original and a rewritten caption bar at each. In both, the rewritten bar at 1 towers over the rest, above the 80 gridline for wins and at 0.8 for probability, with a short one at 2 and little after; the original bars fall from 1 to 3 and shrink to little or nothing by 6." loading="lazy"></picture>

*Plate 9.* Wins and mean probability by position for OpenAI's ViT-L/14: the original captions (100 photos, logged run) and the rewritten ones (95 photos; positions 1 to 3 true, 4 to 6 false).

<!-- /github -->

With the rewritten captions in the original six-position design (positions 1 to 3 the photo's L4, L2, and L1 captions), the most specific true caption won 84 to 87 of 95 photos for the three models, against 42 of 100 originally. That design still has no length control, and its photos and false captions differ from the original's, so it shows that the original reading does not hold, but not how large the effect is.

## What this study does not show

- That CLIP judges accuracy as people do: no human ratings were collected.
- That top-1 accuracy rises with specificity beyond the first step: it's near the ceiling.
- That bigger models gain more, or less, from specific captions.
- That specificity hurts against near misses: they get closer by construction.
- Anything about categories (7 to 11 photos each), other templates, other languages, or photos with many subjects.
