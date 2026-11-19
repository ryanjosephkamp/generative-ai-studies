# Rerun summary

- Units: 675 answers (3 seeds, 3 documents, 25 settings, 3 queries).
- Generator window 2048 tokens; answer budget 768 tokens outside the max_new_tokens sweep; decoding {'do_sample': True, 'temperature': 0.7, 'top_k': 50, 'top_p': 1.0}; dtype bfloat16.
- Device: NVIDIA A10 (cuda); torch 2.9.1+cu128, transformers 5.3.0, sentence-transformers 5.3.0; git 5a1c57b.
- Generation time, all answers: 135.9 minutes; 265,343 answer tokens (30.7 ms per generated token).

## Retrieval against the March runs
- Logged rows matched to a rerun setting: 432 of 432. Context length in characters equal: 432 of 432 (100%); chunk count equal: 432 of 432 (100%); largest score difference 2.4e-07.

## The March rows: prompt length and the window
- Prompt tokens with every retrieved chunk, by top_k (min to max over documents, queries, and sweeps): 1: 141 to 191; 2: 106 to 747; 3: 299 to 455; 5: 428 to 644; 7: 650 to 819; 10: 939 to 1108; 15: 1410 to 1600; 20: 1845 to 2140.
- colab: prompt alone over 2048 tokens in 2 rows (Council text top_k 20); prompt plus logged answer over the window in 9 rows (top_k values [20]); prompt plus the answer budget over the window in 9 rows.
- local: prompt alone over 2048 tokens in 2 rows (Council text top_k 20); prompt plus logged answer over the window in 8 rows (top_k values [20]); prompt plus the answer budget over the window in 9 rows.

## The March answers at their budget (re-encoded length within 2 tokens of max_new_tokens)
- colab: 50 tokens 8/9, 100 tokens 7/9, 200 tokens 9/9, 300 tokens 127/180, 500 tokens 3/9.
- local: 50 tokens 8/9, 100 tokens 9/9, 200 tokens 7/9, 300 tokens 133/180, 500 tokens 2/9.

## Packing in the rerun
- Answers with at least one chunk dropped: 54 of 675 (8%); by sweep: chunk_overlap 0/135, chunk_size 0/162, max_new_tokens 0/162, top_k 54/216.
- Chunks kept by top_k (mean, range): 1: 1.0 (1 to 1); 2: 2.0 (2 to 2); 3: 3.0 (3 to 3); 5: 5.0 (5 to 5); 7: 7.0 (7 to 7); 10: 10.0 (10 to 10); 15: 12.6 (12 to 13); 20: 12.6 (12 to 13).
- Largest packed prompt: 1275 tokens; budget left for prompts at the cap: 1280.

## Where answers stopped
- Budget 50: 27 answers; ended at end-of-text 1 of 27 (4%), at the budget 26; median 50 tokens (39 words), 90th percentile 50.
- Budget 100: 27 answers; ended at end-of-text 3 of 27 (11%), at the budget 24; median 100 tokens (74 words), 90th percentile 100.
- Budget 200: 27 answers; ended at end-of-text 6 of 27 (22%), at the budget 21; median 200 tokens (152 words), 90th percentile 200.
- Budget 300: 27 answers; ended at end-of-text 4 of 27 (15%), at the budget 23; median 300 tokens (222 words), 90th percentile 300.
- Budget 500: 27 answers; ended at end-of-text 17 of 27 (63%), at the budget 10; median 440 tokens (357 words), 90th percentile 500.
- Budget 768: 540 answers; ended at end-of-text 507 of 540 (94%), at the budget 33; median 464 tokens (354 words), 90th percentile 687.
- Answers that ended on their own at budget 768: median 452 tokens, longest 764.

## Answer length against the retrieval settings (budget 768, all seeds)
- top_k: Spearman rho +0.09 (p 0.18, n 216); ended at end-of-text only: +0.08 (p 0.27, n 200). Median tokens by value: 1: 411, 2: 500, 3: 487, 5: 502, 7: 451, 10: 528, 15: 541, 20: 508; share at the budget: 1: 4%, 2: 7%, 3: 4%, 5: 11%, 7: 0%, 10: 22%, 15: 4%, 20: 7%.
- chunk_size: Spearman rho +0.05 (p 0.55, n 162); ended at end-of-text only: +0.06 (p 0.48, n 149). Median tokens by value: 200: 421, 300: 502, 500: 459, 750: 452, 1000: 495, 1500: 476; share at the budget: 200: 0%, 300: 11%, 500: 15%, 750: 11%, 1000: 11%, 1500: 0%.
- chunk_overlap: Spearman rho +0.02 (p 0.78, n 135); ended at end-of-text only: +0.01 (p 0.94, n 131). Median tokens by value: 0: 375, 50: 441, 100: 395, 150: 467, 200: 430; share at the budget: 0: 0%, 50: 4%, 100: 4%, 150: 4%, 200: 4%.
- Three tests on the same answers; p values are unadjusted.

## Spread between identical settings
- Baseline setting (top_k 2, chunk 500, overlap 100, budget 768): 108 answers in 9 document-query cells (12 per cell); within-cell SD of answer tokens 176 on average (sample SD; 100 to 252).
- Same setting, different seeds: SD of answer tokens 136 on average over 225 seed groups, one per document, query, and sweep value (a setting in more than one sweep, such as the baseline, is counted in each). At the 768-token budget: 160 over 180 groups (11 to 384); at the smaller budgets: 38 over 45.

## Answer words, March (300-token budget) against the rerun (budget 768)
- Mean words over these sweeps: March 202, rerun 336.
