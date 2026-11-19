# Held-out rerun: analysis

Seeds: 0, 1, 2. Every sweep counts the baseline. Losses are nats per token. Two held-out scores: **native** (windows of the model's own context length, so the average context per scored token is about half the context length and differs across the context-length sweep) and **fixed context** (the same tokens for every model, each predicted from exactly the previous 32 tokens).

**Seed ranges, not confidence intervals.** Each statistic is also computed from each seed's own losses (every configuration runs with every seed; two runs of one seed start from the same weights when their parameter shapes match, and see the same batches when their batch size and context match); `seed_min` and `seed_max` are the smallest and largest of those 3 values. With 3 seeds a percentile bootstrap covers far less than its nominal level, so none is reported. The named contrasts give t intervals on seed-paired differences (2 degrees of freedom, 95%, not adjusted for the number of contrasts).

**Ranges near the noise are biased upward.** The maximum minus the minimum of noisy means can't be negative, so a nearly flat sweep still shows a positive range. `flat_sweep_range` is the range a flat sweep would show from seed noise alone (d2 for the number of values × pooled SD / √seeds); `near_flat` marks ranges under twice it. The best-value and regret tables pick the minimum on the same held-out set they report, so those minima are slightly optimistic and regret slightly high.

## Native held-out loss (windows of the model's own context length)

### Noise floor

| text | seeds | pooled_sd | max_sd | max_sd_config | threshold_2sd |
|---|---|---|---|---|---|
| shakespeare | 3 | 0.082 | 0.258 | learning_rate=0.01 | 0.165 |
| bible | 3 | 0.076 | 0.273 | learning_rate=0.01 | 0.152 |
| war_of_the_worlds | 3 | 0.075 | 0.269 | max_iters=10000 | 0.151 |

### Sensitivity rankings

- **Tiny Shakespeare** (range): Embedding size ≈ Learning rate > Training iterations > Batch size ≈ Layers > Context length ≈ Attention heads
- **King James Bible** (range): Embedding size ≈ Learning rate > Training iterations > Batch size > Attention heads ≈ Context length ≈ Layers
- **The War of the Worlds** (range): Training iterations > Embedding size > Learning rate > Layers ≈ Batch size ≈ Context length ≈ Attention heads

Neighbors closer than twice the pooled seed SD are joined by ≈ (not ranked).

| text | param | rank | range | range_seed_min | range_seed_max | flat_sweep_range | near_flat | drop_from_baseline | best_value | best_within_noise | march_range_baseline_counted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| shakespeare | max_iters | 3 | 0.816 | 0.757 | 0.882 | 0.111 | False | 0.377 | 5000 | False | 2.710 |
| shakespeare | n_layer | 5 | 0.521 | 0.490 | 0.559 | 0.111 | False | 0.017 | 8 | True | 0.548 |
| shakespeare | n_head | 7 | 0.238 | 0.142 | 0.402 | 0.098 | False | 0.009 | 8 | True | 0.192 |
| shakespeare | n_embd | 1 | 1.267 | 1.251 | 1.286 | 0.098 | False | 0.000 | 128 | False | 1.504 |
| shakespeare | batch_size | 4 | 0.569 | 0.545 | 0.582 | 0.098 | False | 0.064 | 64 | True | 0.671 |
| shakespeare | block_size | 6 | 0.275 | 0.262 | 0.319 | 0.098 | False | 0.000 | 64 | True | 0.285 |
| shakespeare | learning_rate | 2 | 1.171 | 1.155 | 1.368 | 0.111 | False | 0.000 | 0.001 | True | 1.358 |
| bible | max_iters | 3 | 0.920 | 0.871 | 0.958 | 0.102 | False | 0.624 | 10000 | True | 2.326 |
| bible | n_layer | 7 | 0.082 | 0.046 | 0.123 | 0.102 | True | 0.006 | 2 | True | 0.250 |
| bible | n_head | 5 | 0.137 | 0.114 | 0.221 | 0.090 | True | 0.014 | 8 | True | 0.226 |
| bible | n_embd | 1 | 1.139 | 1.063 | 1.187 | 0.090 | False | 0.000 | 128 | True | 1.457 |
| bible | batch_size | 4 | 0.377 | 0.325 | 0.436 | 0.090 | False | 0.074 | 64 | True | 0.962 |
| bible | block_size | 6 | 0.088 | 0.135 | 0.172 | 0.090 | True | 0.000 | 64 | True | 0.235 |
| bible | learning_rate | 2 | 1.090 | 1.022 | 1.227 | 0.102 | False | 0.000 | 0.001 | True | 1.467 |
| war_of_the_worlds | max_iters | 1 | 2.974 | 2.804 | 3.297 | 0.101 | False | 0.000 | 1000 | True | 5.037 |
| war_of_the_worlds | n_layer | 4 | 0.227 | 0.191 | 0.263 | 0.101 | False | 0.025 | 6 | True | 0.597 |
| war_of_the_worlds | n_head | 7 | 0.108 | 0.038 | 0.156 | 0.090 | True | 0.027 | 8 | True | 0.215 |
| war_of_the_worlds | n_embd | 2 | 0.982 | 0.965 | 0.994 | 0.090 | False | 0.137 | 64 | True | 1.200 |
| war_of_the_worlds | batch_size | 5 | 0.187 | 0.125 | 0.304 | 0.090 | False | 0.022 | 64 | True | 0.630 |
| war_of_the_worlds | block_size | 6 | 0.138 | 0.119 | 0.193 | 0.090 | True | 0.000 | 64 | True | 0.376 |
| war_of_the_worlds | learning_rate | 3 | 0.643 | 0.628 | 0.671 | 0.101 | False | 0.000 | 0.001 | False | 1.357 |

`march_range_baseline_counted` is the March training-batch range with the baseline counted; the March Bible was Project Gutenberg #10 with verse numbers, not the committed `bible.txt`.

### Named contrasts (t intervals, seed-paired)

| text | contrast | question | mean_difference | t_lo | t_hi | df | seed_differences | excludes_zero |
|---|---|---|---|---|---|---|---|---|
| shakespeare | learning_rate=0.003 minus max_iters=1000 | Learning rate 0.003 against the baseline's 0.001 | 0.0830 | -0.2781 | 0.4441 | 2 | 0.196105 -0.080928 0.133874 | False |
| shakespeare | n_embd=256 minus max_iters=1000 | Embedding size 256 against the baseline's 128 | 0.1665 | 0.0876 | 0.2454 | 2 | 0.198793 0.135329 0.165354 | True |
| shakespeare | n_embd=512 minus max_iters=1000 | Embedding size 512 against the baseline's 128 | 1.2670 | 1.2231 | 1.3108 | 2 | 1.263794 1.251132 1.285991 | True |
| shakespeare | max_iters=2000 minus max_iters=1000 | 2,000 steps against the baseline's 1,000 | -0.1505 | -0.3310 | 0.0300 | 2 | -0.219417 -0.157408 -0.074593 | False |
| shakespeare | max_iters=10000 minus max_iters=1000 | 10,000 steps against the baseline's 1,000 | -0.1361 | -0.1652 | -0.1070 | 2 | -0.132792 -0.126397 -0.149091 | True |
| shakespeare | batch_size=64 minus max_iters=1000 | Batch 64 against the baseline's 32 | -0.0638 | -0.1950 | 0.0674 | 2 | -0.092389 -0.096205 -0.002865 | False |
| shakespeare | block_size=256 minus block_size=32 | Context 256 against context 32 | 0.1819 | 0.1443 | 0.2196 | 2 | 0.166475 0.182609 0.196760 | True |
| bible | learning_rate=0.003 minus max_iters=1000 | Learning rate 0.003 against the baseline's 0.001 | 0.0881 | -0.0950 | 0.2711 | 2 | 0.008880 0.154606 0.100767 | False |
| bible | n_embd=256 minus max_iters=1000 | Embedding size 256 against the baseline's 128 | 0.2084 | 0.1509 | 0.2659 | 2 | 0.231438 0.208501 0.185155 | True |
| bible | n_embd=512 minus max_iters=1000 | Embedding size 512 against the baseline's 128 | 1.1387 | 0.9333 | 1.3442 | 2 | 1.043248 1.186310 1.186649 | True |
| bible | max_iters=2000 minus max_iters=1000 | 2,000 steps against the baseline's 1,000 | -0.2778 | -0.3516 | -0.2041 | 2 | -0.259877 -0.261540 -0.312098 | True |
| bible | max_iters=10000 minus max_iters=1000 | 10,000 steps against the baseline's 1,000 | -0.6245 | -0.7714 | -0.4776 | 2 | -0.691994 -0.599527 -0.581894 | True |
| bible | batch_size=64 minus max_iters=1000 | Batch 64 against the baseline's 32 | -0.0738 | -0.2237 | 0.0760 | 2 | -0.111994 -0.105214 -0.004298 | False |
| bible | block_size=256 minus block_size=32 | Context 256 against context 32 | -0.0739 | -0.2937 | 0.1459 | 2 | 0.000099 -0.049897 -0.171934 | False |
| war_of_the_worlds | learning_rate=0.003 minus max_iters=1000 | Learning rate 0.003 against the baseline's 0.001 | 0.2257 | -0.0329 | 0.4843 | 2 | 0.114188 0.320334 0.242513 | False |
| war_of_the_worlds | n_embd=256 minus max_iters=1000 | Embedding size 256 against the baseline's 128 | 0.3252 | 0.1333 | 0.5171 | 2 | 0.348632 0.388015 0.238937 | True |
| war_of_the_worlds | n_embd=512 minus max_iters=1000 | Embedding size 512 against the baseline's 128 | 0.8454 | 0.7853 | 0.9055 | 2 | 0.824474 0.871886 0.839820 | True |
| war_of_the_worlds | max_iters=2000 minus max_iters=1000 | 2,000 steps against the baseline's 1,000 | 0.0123 | -0.0202 | 0.0449 | 2 | 0.020310 -0.002807 0.019446 | False |
| war_of_the_worlds | max_iters=10000 minus max_iters=1000 | 10,000 steps against the baseline's 1,000 | 2.9737 | 2.2845 | 3.6628 | 2 | 2.822724 3.293836 2.804481 | True |
| war_of_the_worlds | batch_size=64 minus max_iters=1000 | Batch 64 against the baseline's 32 | -0.0223 | -0.1790 | 0.1344 | 2 | -0.000370 -0.093464 0.026817 | False |
| war_of_the_worlds | block_size=256 minus block_size=32 | Context 256 against context 32 | 0.1062 | 0.0752 | 0.1371 | 2 | 0.096887 0.120346 0.101339 | True |

### Rank agreement

| parameters | texts | statistic | value | seed_min | seed_max |
|---|---|---|---|---|---|
| 7 | shakespeare vs bible | Kendall tau-b | 0.714 | 0.619 | 0.810 |
| 7 | shakespeare vs bible | Spearman rho | 0.857 | 0.821 | 0.893 |
| 7 | shakespeare vs war_of_the_worlds | Kendall tau-b | 0.714 | 0.429 | 0.714 |
| 7 | shakespeare vs war_of_the_worlds | Spearman rho | 0.857 | 0.643 | 0.857 |
| 7 | bible vs war_of_the_worlds | Kendall tau-b | 0.429 | 0.238 | 0.524 |
| 7 | bible vs war_of_the_worlds | Spearman rho | 0.643 | 0.536 | 0.750 |
| 7 | all three | Kendall W | 0.857 | 0.794 | 0.873 |
| 6 | shakespeare vs bible | Kendall tau-b | 0.600 | 0.467 | 0.733 |
| 6 | shakespeare vs bible | Spearman rho | 0.771 | 0.714 | 0.829 |
| 6 | shakespeare vs war_of_the_worlds | Kendall tau-b | 0.867 | 0.467 | 0.867 |
| 6 | shakespeare vs war_of_the_worlds | Spearman rho | 0.943 | 0.600 | 0.943 |
| 6 | bible vs war_of_the_worlds | Kendall tau-b | 0.467 | 0.200 | 0.600 |
| 6 | bible vs war_of_the_worlds | Spearman rho | 0.600 | 0.429 | 0.771 |
| 6 | all three | Kendall W | 0.848 | 0.746 | 0.873 |

### Parameter pairs: same order on all three texts

| param_a | param_b | order_per_text | same_order_all_texts | seeds_same_order_all_texts | seeds |
|---|---|---|---|---|---|
| max_iters | n_layer | > / > / > | True | 3 | 3 |
| max_iters | n_head | > / > / > | True | 3 | 3 |
| max_iters | n_embd | < / < / > | False | 0 | 3 |
| max_iters | batch_size | > / > / > | True | 3 | 3 |
| max_iters | block_size | > / > / > | True | 3 | 3 |
| max_iters | learning_rate | < / < / > | False | 0 | 3 |
| n_layer | n_head | > / < / > | False | 1 | 3 |
| n_layer | n_embd | < / < / < | True | 3 | 3 |
| n_layer | batch_size | < / < / > | False | 1 | 3 |
| n_layer | block_size | > / < / > | False | 0 | 3 |
| n_layer | learning_rate | < / < / < | True | 3 | 3 |
| n_head | n_embd | < / < / < | True | 3 | 3 |
| n_head | batch_size | < / < / < | True | 2 | 3 |
| n_head | block_size | < / > / < | False | 0 | 3 |
| n_head | learning_rate | < / < / < | True | 3 | 3 |
| n_embd | batch_size | > / > / > | True | 3 | 3 |
| n_embd | block_size | > / > / > | True | 3 | 3 |
| n_embd | learning_rate | > / > / > | True | 1 | 3 |
| batch_size | block_size | > / > / > | True | 2 | 3 |
| batch_size | learning_rate | < / < / < | True | 3 | 3 |
| block_size | learning_rate | < / < / < | True | 3 | 3 |

### Configuration transfer

| texts | spearman_rho_25 | seed_min | seed_max |
|---|---|---|---|
| shakespeare vs bible | 0.875 | 0.805 | 0.852 |
| shakespeare vs war_of_the_worlds | 0.402 | 0.346 | 0.465 |
| bible vs war_of_the_worlds | 0.402 | 0.328 | 0.429 |

### Regret of using one text's best value on another

| param | best_on | used_on | value_from | best_value_on_target | regret | seed_min | seed_max | regret_within_noise |
|---|---|---|---|---|---|---|---|---|
| max_iters | shakespeare | bible | 5000 | 10000 | 0.082 | 0.060 | 0.103 | True |
| max_iters | shakespeare | war_of_the_worlds | 5000 | 1000 | 0.677 | 0.558 | 0.841 | False |
| max_iters | bible | shakespeare | 10000 | 5000 | 0.241 | 0.206 | 0.294 | False |
| max_iters | bible | war_of_the_worlds | 10000 | 1000 | 2.974 | 2.804 | 3.297 | False |
| max_iters | war_of_the_worlds | shakespeare | 1000 | 5000 | 0.377 | 0.192 | 0.427 | False |
| max_iters | war_of_the_worlds | bible | 1000 | 10000 | 0.624 | 0.338 | 0.692 | False |
| n_layer | shakespeare | bible | 8 | 2 | 0.003 | 0.013 | 0.045 | True |
| n_layer | shakespeare | war_of_the_worlds | 8 | 6 | 0.022 | 0.018 | 0.070 | True |
| n_layer | bible | shakespeare | 2 | 8 | 0.179 | 0.009 | 0.266 | False |
| n_layer | bible | war_of_the_worlds | 2 | 6 | 0.143 | 0.023 | 0.195 | True |
| n_layer | war_of_the_worlds | shakespeare | 6 | 8 | 0.021 | 0.015 | 0.056 | True |
| n_layer | war_of_the_worlds | bible | 6 | 2 | 0.042 | 0.009 | 0.087 | True |
| n_head | shakespeare | bible | 8 | 8 | 0.000 | 0.000 | 0.050 | True |
| n_head | shakespeare | war_of_the_worlds | 8 | 8 | 0.000 | 0.000 | 0.045 | True |
| n_head | bible | shakespeare | 8 | 8 | 0.000 | 0.000 | 0.031 | True |
| n_head | bible | war_of_the_worlds | 8 | 8 | 0.000 | 0.000 | 0.022 | True |
| n_head | war_of_the_worlds | shakespeare | 8 | 8 | 0.000 | 0.000 | 0.007 | True |
| n_head | war_of_the_worlds | bible | 8 | 8 | 0.000 | 0.000 | 0.050 | True |
| n_embd | shakespeare | bible | 128 | 128 | 0.000 | 0.000 | 0.020 | True |
| n_embd | shakespeare | war_of_the_worlds | 128 | 64 | 0.137 | 0.093 | 0.170 | True |
| n_embd | bible | shakespeare | 128 | 128 | 0.000 | 0.000 | 0.170 | True |
| n_embd | bible | war_of_the_worlds | 128 | 64 | 0.137 | 0.000 | 0.147 | True |
| n_embd | war_of_the_worlds | shakespeare | 64 | 128 | 0.186 | 0.170 | 0.199 | False |
| n_embd | war_of_the_worlds | bible | 64 | 128 | 0.059 | 0.000 | 0.111 | True |
| batch_size | shakespeare | bible | 64 | 64 | 0.000 | 0.000 | 0.000 | True |
| batch_size | shakespeare | war_of_the_worlds | 64 | 64 | 0.000 | 0.000 | 0.027 | True |
| batch_size | bible | shakespeare | 64 | 64 | 0.000 | 0.000 | 0.000 | True |
| batch_size | bible | war_of_the_worlds | 64 | 64 | 0.000 | 0.000 | 0.027 | True |
| batch_size | war_of_the_worlds | shakespeare | 64 | 64 | 0.000 | 0.000 | 0.003 | True |
| batch_size | war_of_the_worlds | bible | 64 | 64 | 0.000 | 0.000 | 0.004 | True |
| block_size | shakespeare | bible | 64 | 64 | 0.000 | 0.000 | 0.135 | True |
| block_size | shakespeare | war_of_the_worlds | 64 | 64 | 0.000 | 0.000 | 0.071 | True |
| block_size | bible | shakespeare | 64 | 64 | 0.000 | 0.000 | 0.314 | True |
| block_size | bible | war_of_the_worlds | 64 | 64 | 0.000 | 0.056 | 0.113 | True |
| block_size | war_of_the_worlds | shakespeare | 64 | 64 | 0.000 | 0.000 | 0.029 | True |
| block_size | war_of_the_worlds | bible | 64 | 64 | 0.000 | 0.032 | 0.135 | True |
| learning_rate | shakespeare | bible | 0.001 | 0.001 | 0.000 | 0.000 | 0.155 | True |
| learning_rate | shakespeare | war_of_the_worlds | 0.001 | 0.001 | 0.000 | 0.000 | 0.320 | True |
| learning_rate | bible | shakespeare | 0.001 | 0.001 | 0.000 | 0.000 | 0.081 | True |
| learning_rate | bible | war_of_the_worlds | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 | True |
| learning_rate | war_of_the_worlds | shakespeare | 0.001 | 0.001 | 0.000 | 0.000 | 0.081 | True |
| learning_rate | war_of_the_worlds | bible | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 | True |

### Batch and context at matched tokens

| text | label | tokens_seen | passes | loss_mean | baseline_shape_step | baseline_shape_loss | difference |
|---|---|---|---|---|---|---|---|
| shakespeare | batch_size=8 | 512000 | 1.683 | 5.789 | 250 | 6.230 | -0.441 |
| shakespeare | batch_size=16 | 1024000 | 3.366 | 5.465 | 500 | 5.722 | -0.257 |
| shakespeare | batch_size=64 | 4096000 | 13.464 | 5.220 | 2000 | 5.133 | 0.087 |
| shakespeare | block_size=32 | 1024000 | 3.366 | 5.376 | 500 | 5.722 | -0.346 |
| shakespeare | block_size=128 | 4096000 | 13.464 | 5.379 | 2000 | 5.133 | 0.246 |
| shakespeare | block_size=256 | 8192000 | 26.928 | 5.558 | 4000 | 4.938 | 0.620 |
| bible | batch_size=8 | 512000 | 0.555 | 5.535 | 250 | 6.234 | -0.699 |
| bible | batch_size=16 | 1024000 | 1.111 | 5.382 | 500 | 5.528 | -0.146 |
| bible | batch_size=64 | 4096000 | 4.443 | 5.158 | 2000 | 4.954 | 0.204 |
| bible | block_size=32 | 1024000 | 1.111 | 5.320 | 500 | 5.528 | -0.207 |
| bible | block_size=128 | 4096000 | 4.443 | 5.285 | 2000 | 4.954 | 0.331 |
| bible | block_size=256 | 8192000 | 8.887 | 5.247 | 4000 | 4.740 | 0.506 |
| war_of_the_worlds | batch_size=8 | 512000 | 6.693 | 6.462 | 250 | 6.951 | -0.489 |
| war_of_the_worlds | batch_size=16 | 1024000 | 13.386 | 6.418 | 500 | 6.472 | -0.054 |
| war_of_the_worlds | batch_size=64 | 4096000 | 53.545 | 6.276 | 2000 | 6.310 | -0.035 |
| war_of_the_worlds | block_size=32 | 1024000 | 13.386 | 6.330 | 500 | 6.472 | -0.142 |
| war_of_the_worlds | block_size=128 | 4096000 | 53.545 | 6.347 | 2000 | 6.310 | 0.036 |
| war_of_the_worlds | block_size=256 | 8192000 | 107.091 | 6.436 | 4000 | 6.653 | -0.217 |

## Fixed-context held-out loss (the same tokens for every model, previous 32 tokens)

### Noise floor

| text | seeds | pooled_sd | max_sd | max_sd_config | threshold_2sd |
|---|---|---|---|---|---|
| shakespeare | 3 | 0.078 | 0.249 | learning_rate=0.01 | 0.156 |
| bible | 3 | 0.079 | 0.290 | learning_rate=0.01 | 0.159 |
| war_of_the_worlds | 3 | 0.100 | 0.281 | max_iters=10000 | 0.200 |

### Sensitivity rankings

- **Tiny Shakespeare** (range): Embedding size ≈ Learning rate > Training iterations > Layers ≈ Batch size > Context length ≈ Attention heads
- **King James Bible** (range): Embedding size ≈ Learning rate > Training iterations > Batch size > Attention heads ≈ Context length ≈ Layers
- **The War of the Worlds** (range): Training iterations > Embedding size > Learning rate > Batch size ≈ Layers ≈ Context length ≈ Attention heads

Neighbors closer than twice the pooled seed SD are joined by ≈ (not ranked).

| text | param | rank | range | range_seed_min | range_seed_max | flat_sweep_range | near_flat | drop_from_baseline | best_value | best_within_noise |
|---|---|---|---|---|---|---|---|---|---|---|
| shakespeare | max_iters | 3 | 0.896 | 0.873 | 0.920 | 0.105 | False | 0.381 | 5000 | False |
| shakespeare | n_layer | 4 | 0.559 | 0.517 | 0.611 | 0.105 | False | 0.029 | 8 | True |
| shakespeare | n_head | 7 | 0.230 | 0.094 | 0.364 | 0.093 | False | 0.017 | 8 | True |
| shakespeare | n_embd | 1 | 1.294 | 1.262 | 1.319 | 0.093 | False | 0.000 | 128 | False |
| shakespeare | batch_size | 5 | 0.549 | 0.510 | 0.591 | 0.093 | False | 0.063 | 64 | True |
| shakespeare | block_size | 6 | 0.345 | 0.307 | 0.392 | 0.093 | False | 0.000 | 64 | True |
| shakespeare | learning_rate | 2 | 1.198 | 1.191 | 1.416 | 0.105 | False | 0.000 | 0.001 | True |
| bible | max_iters | 3 | 0.936 | 0.884 | 0.973 | 0.106 | False | 0.640 | 10000 | True |
| bible | n_layer | 7 | 0.079 | 0.043 | 0.135 | 0.106 | True | 0.000 | 4 | True |
| bible | n_head | 5 | 0.096 | 0.047 | 0.171 | 0.094 | True | 0.000 | 4 | True |
| bible | n_embd | 1 | 1.175 | 1.104 | 1.234 | 0.094 | False | 0.000 | 128 | True |
| bible | batch_size | 4 | 0.373 | 0.316 | 0.438 | 0.094 | False | 0.080 | 64 | True |
| bible | block_size | 6 | 0.091 | 0.100 | 0.174 | 0.094 | True | 0.000 | 64 | True |
| bible | learning_rate | 2 | 1.119 | 1.069 | 1.237 | 0.106 | False | 0.000 | 0.001 | True |
| war_of_the_worlds | max_iters | 1 | 3.157 | 2.956 | 3.513 | 0.135 | False | 0.000 | 2000 | True |
| war_of_the_worlds | n_layer | 5 | 0.242 | 0.187 | 0.309 | 0.135 | True | 0.034 | 6 | True |
| war_of_the_worlds | n_head | 7 | 0.072 | 0.070 | 0.133 | 0.119 | True | 0.010 | 8 | True |
| war_of_the_worlds | n_embd | 2 | 0.990 | 0.970 | 1.009 | 0.119 | False | 0.123 | 64 | True |
| war_of_the_worlds | batch_size | 4 | 0.305 | 0.141 | 0.616 | 0.119 | False | 0.032 | 64 | True |
| war_of_the_worlds | block_size | 6 | 0.187 | 0.128 | 0.285 | 0.119 | True | 0.000 | 64 | True |
| war_of_the_worlds | learning_rate | 3 | 0.658 | 0.624 | 0.685 | 0.135 | False | 0.000 | 0.001 | True |

### Named contrasts (t intervals, seed-paired)

| text | contrast | question | mean_difference | t_lo | t_hi | df | seed_differences | excludes_zero |
|---|---|---|---|---|---|---|---|---|
| shakespeare | learning_rate=0.003 minus max_iters=1000 | Learning rate 0.003 against the baseline's 0.001 | 0.0433 | -0.3032 | 0.3897 | 2 | 0.134226 -0.117319 0.112888 | False |
| shakespeare | n_embd=256 minus max_iters=1000 | Embedding size 256 against the baseline's 128 | 0.1593 | 0.0990 | 0.2195 | 2 | 0.187165 0.143176 0.147441 | True |
| shakespeare | n_embd=512 minus max_iters=1000 | Embedding size 512 against the baseline's 128 | 1.2944 | 1.2226 | 1.3662 | 2 | 1.302312 1.262333 1.318505 | True |
| shakespeare | max_iters=2000 minus max_iters=1000 | 2,000 steps against the baseline's 1,000 | -0.1454 | -0.2937 | 0.0028 | 2 | -0.190122 -0.168512 -0.077649 | False |
| shakespeare | max_iters=10000 minus max_iters=1000 | 10,000 steps against the baseline's 1,000 | -0.1280 | -0.1568 | -0.0992 | 2 | -0.114760 -0.132784 -0.136445 | True |
| shakespeare | batch_size=64 minus max_iters=1000 | Batch 64 against the baseline's 32 | -0.0633 | -0.2232 | 0.0966 | 2 | -0.093903 -0.106690 0.010644 | False |
| shakespeare | block_size=256 minus block_size=32 | Context 256 against context 32 | 0.2506 | 0.1903 | 0.3109 | 2 | 0.271786 0.224131 0.255911 | True |
| bible | learning_rate=0.003 minus max_iters=1000 | Learning rate 0.003 against the baseline's 0.001 | 0.0944 | -0.1229 | 0.3117 | 2 | 0.029339 0.193816 0.059993 | False |
| bible | n_embd=256 minus max_iters=1000 | Embedding size 256 against the baseline's 128 | 0.1857 | 0.0537 | 0.3177 | 2 | 0.245714 0.144565 0.166824 | True |
| bible | n_embd=512 minus max_iters=1000 | Embedding size 512 against the baseline's 128 | 1.1750 | 1.0115 | 1.3385 | 2 | 1.103810 1.233613 1.187571 | True |
| bible | max_iters=2000 minus max_iters=1000 | 2,000 steps against the baseline's 1,000 | -0.2863 | -0.3994 | -0.1732 | 2 | -0.248701 -0.273336 -0.336943 | True |
| bible | max_iters=10000 minus max_iters=1000 | 10,000 steps against the baseline's 1,000 | -0.6401 | -0.7338 | -0.5465 | 2 | -0.683010 -0.612248 -0.625141 | True |
| bible | batch_size=64 minus max_iters=1000 | Batch 64 against the baseline's 32 | -0.0802 | -0.1701 | 0.0096 | 2 | -0.091165 -0.109645 -0.039840 | False |
| bible | block_size=256 minus block_size=32 | Context 256 against context 32 | -0.0492 | -0.3710 | 0.2727 | 2 | 0.084828 -0.058488 -0.173791 | False |
| war_of_the_worlds | learning_rate=0.003 minus max_iters=1000 | Learning rate 0.003 against the baseline's 0.001 | 0.1829 | 0.0883 | 0.2775 | 2 | 0.161142 0.226838 0.160650 | True |
| war_of_the_worlds | n_embd=256 minus max_iters=1000 | Embedding size 256 against the baseline's 128 | 0.3921 | -0.2391 | 1.0234 | 2 | 0.359283 0.661039 0.156010 | False |
| war_of_the_worlds | n_embd=512 minus max_iters=1000 | Embedding size 512 against the baseline's 128 | 0.8676 | 0.7636 | 0.9716 | 2 | 0.881428 0.900731 0.820519 | True |
| war_of_the_worlds | max_iters=2000 minus max_iters=1000 | 2,000 steps against the baseline's 1,000 | -0.0003 | -0.0952 | 0.0945 | 2 | 0.043322 -0.016997 -0.027361 | False |
| war_of_the_worlds | max_iters=10000 minus max_iters=1000 | 10,000 steps against the baseline's 1,000 | 3.1570 | 2.4122 | 3.9019 | 2 | 3.046392 3.496501 2.928254 | True |
| war_of_the_worlds | batch_size=64 minus max_iters=1000 | Batch 64 against the baseline's 32 | -0.0322 | -0.2030 | 0.1386 | 2 | 0.027230 -0.107530 -0.016333 | False |
| war_of_the_worlds | block_size=256 minus block_size=32 | Context 256 against context 32 | 0.1389 | 0.0530 | 0.2247 | 2 | 0.128365 0.177447 0.110745 | True |

### Rank agreement

| parameters | texts | statistic | value | seed_min | seed_max |
|---|---|---|---|---|---|
| 7 | shakespeare vs bible | Kendall tau-b | 0.619 | 0.524 | 0.714 |
| 7 | shakespeare vs bible | Spearman rho | 0.750 | 0.714 | 0.857 |
| 7 | shakespeare vs war_of_the_worlds | Kendall tau-b | 0.714 | 0.524 | 0.810 |
| 7 | shakespeare vs war_of_the_worlds | Spearman rho | 0.857 | 0.750 | 0.893 |
| 7 | bible vs war_of_the_worlds | Kendall tau-b | 0.524 | 0.524 | 0.619 |
| 7 | bible vs war_of_the_worlds | Spearman rho | 0.750 | 0.750 | 0.821 |
| 7 | all three | Kendall W | 0.857 | 0.833 | 0.889 |
| 6 | shakespeare vs bible | Kendall tau-b | 0.467 | 0.333 | 0.600 |
| 6 | shakespeare vs bible | Spearman rho | 0.600 | 0.543 | 0.771 |
| 6 | shakespeare vs war_of_the_worlds | Kendall tau-b | 0.867 | 0.600 | 1.000 |
| 6 | shakespeare vs war_of_the_worlds | Spearman rho | 0.943 | 0.771 | 1.000 |
| 6 | bible vs war_of_the_worlds | Kendall tau-b | 0.600 | 0.600 | 0.733 |
| 6 | bible vs war_of_the_worlds | Spearman rho | 0.771 | 0.771 | 0.886 |
| 6 | all three | Kendall W | 0.848 | 0.810 | 0.898 |

### Parameter pairs: same order on all three texts

| param_a | param_b | order_per_text | same_order_all_texts | seeds_same_order_all_texts | seeds |
|---|---|---|---|---|---|
| max_iters | n_layer | > / > / > | True | 3 | 3 |
| max_iters | n_head | > / > / > | True | 3 | 3 |
| max_iters | n_embd | < / < / > | False | 0 | 3 |
| max_iters | batch_size | > / > / > | True | 3 | 3 |
| max_iters | block_size | > / > / > | True | 3 | 3 |
| max_iters | learning_rate | < / < / > | False | 0 | 3 |
| n_layer | n_head | > / < / > | False | 1 | 3 |
| n_layer | n_embd | < / < / < | True | 3 | 3 |
| n_layer | batch_size | > / < / < | False | 0 | 3 |
| n_layer | block_size | > / < / > | False | 0 | 3 |
| n_layer | learning_rate | < / < / < | True | 3 | 3 |
| n_head | n_embd | < / < / < | True | 3 | 3 |
| n_head | batch_size | < / < / < | True | 3 | 3 |
| n_head | block_size | < / > / < | False | 2 | 3 |
| n_head | learning_rate | < / < / < | True | 3 | 3 |
| n_embd | batch_size | > / > / > | True | 3 | 3 |
| n_embd | block_size | > / > / > | True | 3 | 3 |
| n_embd | learning_rate | > / > / > | True | 1 | 3 |
| batch_size | block_size | > / > / > | True | 2 | 3 |
| batch_size | learning_rate | < / < / < | True | 3 | 3 |
| block_size | learning_rate | < / < / < | True | 3 | 3 |

### Configuration transfer

| texts | spearman_rho_25 | seed_min | seed_max |
|---|---|---|---|
| shakespeare vs bible | 0.870 | 0.795 | 0.888 |
| shakespeare vs war_of_the_worlds | 0.421 | 0.348 | 0.446 |
| bible vs war_of_the_worlds | 0.391 | 0.292 | 0.411 |

### Regret of using one text's best value on another

| param | best_on | used_on | value_from | best_value_on_target | regret | seed_min | seed_max | regret_within_noise |
|---|---|---|---|---|---|---|---|---|
| max_iters | shakespeare | bible | 5000 | 10000 | 0.081 | 0.059 | 0.106 | True |
| max_iters | shakespeare | war_of_the_worlds | 5000 | 2000 | 0.699 | 0.548 | 0.895 | False |
| max_iters | bible | shakespeare | 10000 | 5000 | 0.253 | 0.212 | 0.310 | False |
| max_iters | bible | war_of_the_worlds | 10000 | 2000 | 3.157 | 2.956 | 3.513 | False |
| max_iters | war_of_the_worlds | shakespeare | 2000 | 5000 | 0.236 | 0.201 | 0.425 | False |
| max_iters | war_of_the_worlds | bible | 2000 | 10000 | 0.354 | 0.288 | 0.683 | False |
| n_layer | shakespeare | bible | 8 | 4 | 0.022 | 0.000 | 0.093 | True |
| n_layer | shakespeare | war_of_the_worlds | 8 | 6 | 0.041 | 0.028 | 0.080 | True |
| n_layer | bible | shakespeare | 4 | 8 | 0.029 | 0.000 | 0.133 | True |
| n_layer | bible | war_of_the_worlds | 4 | 6 | 0.034 | 0.024 | 0.208 | True |
| n_layer | war_of_the_worlds | shakespeare | 6 | 8 | 0.027 | 0.014 | 0.099 | True |
| n_layer | war_of_the_worlds | bible | 6 | 4 | 0.047 | 0.029 | 0.114 | True |
| n_head | shakespeare | bible | 8 | 4 | 0.023 | 0.018 | 0.057 | True |
| n_head | shakespeare | war_of_the_worlds | 8 | 8 | 0.000 | 0.000 | 0.049 | True |
| n_head | bible | shakespeare | 4 | 8 | 0.017 | 0.009 | 0.094 | True |
| n_head | bible | war_of_the_worlds | 4 | 8 | 0.010 | 0.009 | 0.070 | True |
| n_head | war_of_the_worlds | shakespeare | 8 | 8 | 0.000 | 0.000 | 0.016 | True |
| n_head | war_of_the_worlds | bible | 8 | 4 | 0.023 | 0.020 | 0.057 | True |
| n_embd | shakespeare | bible | 128 | 128 | 0.000 | 0.000 | 0.000 | True |
| n_embd | shakespeare | war_of_the_worlds | 128 | 64 | 0.123 | 0.069 | 0.189 | True |
| n_embd | bible | shakespeare | 128 | 128 | 0.000 | 0.000 | 0.000 | True |
| n_embd | bible | war_of_the_worlds | 128 | 64 | 0.123 | 0.069 | 0.189 | True |
| n_embd | war_of_the_worlds | shakespeare | 64 | 128 | 0.194 | 0.165 | 0.209 | False |
| n_embd | war_of_the_worlds | bible | 64 | 128 | 0.087 | 0.036 | 0.150 | True |
| batch_size | shakespeare | bible | 64 | 64 | 0.000 | 0.000 | 0.040 | True |
| batch_size | shakespeare | war_of_the_worlds | 64 | 64 | 0.000 | 0.000 | 0.027 | True |
| batch_size | bible | shakespeare | 64 | 64 | 0.000 | 0.000 | 0.011 | True |
| batch_size | bible | war_of_the_worlds | 64 | 64 | 0.000 | 0.000 | 0.027 | True |
| batch_size | war_of_the_worlds | shakespeare | 64 | 64 | 0.000 | 0.000 | 0.094 | True |
| batch_size | war_of_the_worlds | bible | 64 | 64 | 0.000 | 0.000 | 0.091 | True |
| block_size | shakespeare | bible | 64 | 64 | 0.000 | 0.000 | 0.070 | True |
| block_size | shakespeare | war_of_the_worlds | 64 | 64 | 0.000 | 0.018 | 0.086 | True |
| block_size | bible | shakespeare | 64 | 64 | 0.000 | 0.000 | 0.392 | True |
| block_size | bible | war_of_the_worlds | 64 | 64 | 0.000 | 0.000 | 0.111 | True |
| block_size | war_of_the_worlds | shakespeare | 64 | 64 | 0.000 | 0.025 | 0.136 | True |
| block_size | war_of_the_worlds | bible | 64 | 64 | 0.000 | 0.000 | 0.174 | True |
| learning_rate | shakespeare | bible | 0.001 | 0.001 | 0.000 | 0.000 | 0.194 | True |
| learning_rate | shakespeare | war_of_the_worlds | 0.001 | 0.001 | 0.000 | 0.000 | 0.227 | True |
| learning_rate | bible | shakespeare | 0.001 | 0.001 | 0.000 | 0.000 | 0.117 | True |
| learning_rate | bible | war_of_the_worlds | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 | True |
| learning_rate | war_of_the_worlds | shakespeare | 0.001 | 0.001 | 0.000 | 0.000 | 0.117 | True |
| learning_rate | war_of_the_worlds | bible | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 | True |

### Batch and context at matched tokens

| text | label | tokens_seen | passes | loss_mean | baseline_shape_step | baseline_shape_loss | difference |
|---|---|---|---|---|---|---|---|
| shakespeare | batch_size=8 | 512000 | 1.683 | 5.744 | 250 | 6.220 | -0.476 |
| shakespeare | batch_size=16 | 1024000 | 3.366 | 5.419 | 500 | 5.773 | -0.355 |
| shakespeare | batch_size=64 | 4096000 | 13.464 | 5.194 | 2000 | 5.112 | 0.082 |
| shakespeare | block_size=32 | 1024000 | 3.366 | 5.352 | 500 | 5.773 | -0.421 |
| shakespeare | block_size=128 | 4096000 | 13.464 | 5.349 | 2000 | 5.112 | 0.237 |
| shakespeare | block_size=256 | 8192000 | 26.928 | 5.603 | 4000 | 4.921 | 0.682 |
| bible | batch_size=8 | 512000 | 0.555 | 5.496 | 250 | 6.290 | -0.795 |
| bible | batch_size=16 | 1024000 | 1.111 | 5.359 | 500 | 5.499 | -0.140 |
| bible | batch_size=64 | 4096000 | 4.443 | 5.123 | 2000 | 4.917 | 0.206 |
| bible | block_size=32 | 1024000 | 1.111 | 5.295 | 500 | 5.499 | -0.204 |
| bible | block_size=128 | 4096000 | 4.443 | 5.242 | 2000 | 4.917 | 0.324 |
| bible | block_size=256 | 8192000 | 8.887 | 5.245 | 4000 | 4.702 | 0.543 |
| war_of_the_worlds | batch_size=8 | 512000 | 6.693 | 6.449 | 250 | 6.945 | -0.496 |
| war_of_the_worlds | batch_size=16 | 1024000 | 13.386 | 6.540 | 500 | 6.449 | 0.091 |
| war_of_the_worlds | batch_size=64 | 4096000 | 53.545 | 6.235 | 2000 | 6.267 | -0.032 |
| war_of_the_worlds | block_size=32 | 1024000 | 13.386 | 6.316 | 500 | 6.449 | -0.133 |
| war_of_the_worlds | block_size=128 | 4096000 | 53.545 | 6.314 | 2000 | 6.267 | 0.047 |
| war_of_the_worlds | block_size=256 | 8192000 | 107.091 | 6.455 | 4000 | 6.638 | -0.183 |

## March training-batch loss against the new losses

The March Bible was Project Gutenberg #10 with verse numbers; the rerun uses the committed `bible.txt`, so its Bible rows compare different texts.

| text | row | label | march_training_batch_loss | train_mean | heldout_mean | fixed_context_mean |
|---|---|---|---|---|---|---|
| shakespeare | 1 | max_iters=500 | 5.683 | 5.485 | 5.722 | 5.773 |
| shakespeare | 2 | max_iters=1000 | 4.898 | 4.827 | 5.283 | 5.258 |
| shakespeare | 3 | max_iters=2000 | 4.448 | 4.440 | 5.133 | 5.112 |
| shakespeare | 4 | max_iters=5000 | 3.869 | 3.674 | 4.906 | 4.877 |
| shakespeare | 5 | max_iters=10000 | 2.973 | 2.927 | 5.147 | 5.130 |
| shakespeare | 6 | n_layer=1 | 5.226 | 5.363 | 5.787 | 5.788 |
| shakespeare | 7 | n_layer=2 | 5.322 | 5.053 | 5.445 | 5.405 |
| shakespeare | 8 | n_layer=6 | 4.774 | 4.849 | 5.288 | 5.256 |
| shakespeare | 9 | n_layer=8 | 4.844 | 4.800 | 5.266 | 5.229 |
| shakespeare | 10 | n_head=1 | 4.939 | 5.070 | 5.512 | 5.471 |
| shakespeare | 11 | n_head=2 | 4.889 | 4.980 | 5.394 | 5.342 |
| shakespeare | 12 | n_head=8 | 4.747 | 4.811 | 5.275 | 5.241 |
| shakespeare | 13 | n_embd=64 | 5.156 | 5.174 | 5.469 | 5.451 |
| shakespeare | 14 | n_embd=256 | 5.103 | 4.953 | 5.450 | 5.417 |
| shakespeare | 15 | n_embd=512 | 6.401 | 6.329 | 6.550 | 6.552 |
| shakespeare | 16 | batch_size=8 | 5.445 | 5.503 | 5.789 | 5.744 |
| shakespeare | 17 | batch_size=16 | 5.273 | 5.108 | 5.465 | 5.419 |
| shakespeare | 18 | batch_size=64 | 4.774 | 4.652 | 5.220 | 5.194 |
| shakespeare | 19 | block_size=32 | 5.182 | 5.014 | 5.376 | 5.352 |
| shakespeare | 20 | block_size=128 | 4.897 | 4.886 | 5.379 | 5.349 |
| shakespeare | 21 | block_size=256 | 5.012 | 5.039 | 5.558 | 5.603 |
| shakespeare | 22 | learning_rate=0.0001 | 6.255 | 6.324 | 6.455 | 6.455 |
| shakespeare | 23 | learning_rate=0.0003 | 5.548 | 5.557 | 5.770 | 5.745 |
| shakespeare | 24 | learning_rate=0.003 | 4.952 | 4.821 | 5.366 | 5.301 |
| shakespeare | 25 | learning_rate=0.01 | 5.764 | 5.959 | 6.279 | 6.293 |
| bible | 1 | max_iters=500 | 5.430 | 5.029 | 5.528 | 5.499 |
| bible | 2 | max_iters=1000 | 4.598 | 4.536 | 5.232 | 5.203 |
| bible | 3 | max_iters=2000 | 4.143 | 4.036 | 4.954 | 4.917 |
| bible | 4 | max_iters=5000 | 3.561 | 3.421 | 4.689 | 4.644 |
| bible | 5 | max_iters=10000 | 3.104 | 2.960 | 4.608 | 4.563 |
| bible | 6 | n_layer=1 | 4.706 | 4.650 | 5.309 | 5.283 |
| bible | 7 | n_layer=2 | 4.693 | 4.536 | 5.227 | 5.217 |
| bible | 8 | n_layer=6 | 4.555 | 4.560 | 5.268 | 5.251 |
| bible | 9 | n_layer=8 | 4.455 | 4.524 | 5.230 | 5.225 |
| bible | 10 | n_head=1 | 4.700 | 4.714 | 5.354 | 5.300 |
| bible | 11 | n_head=2 | 4.628 | 4.579 | 5.266 | 5.227 |
| bible | 12 | n_head=8 | 4.473 | 4.487 | 5.218 | 5.227 |
| bible | 13 | n_embd=64 | 4.582 | 4.678 | 5.291 | 5.290 |
| bible | 14 | n_embd=256 | 5.031 | 4.821 | 5.441 | 5.389 |
| bible | 15 | n_embd=512 | 6.039 | 6.001 | 6.371 | 6.378 |
| bible | 16 | batch_size=8 | 5.279 | 4.994 | 5.535 | 5.496 |
| bible | 17 | batch_size=16 | 5.003 | 4.781 | 5.382 | 5.359 |
| bible | 18 | batch_size=64 | 4.317 | 4.389 | 5.158 | 5.123 |
| bible | 19 | block_size=32 | 4.704 | 4.664 | 5.320 | 5.295 |
| bible | 20 | block_size=128 | 4.469 | 4.574 | 5.285 | 5.242 |
| bible | 21 | block_size=256 | 4.669 | 4.538 | 5.247 | 5.245 |
| bible | 22 | learning_rate=0.0001 | 6.042 | 6.019 | 6.323 | 6.323 |
| bible | 23 | learning_rate=0.0003 | 5.307 | 5.103 | 5.551 | 5.538 |
| bible | 24 | learning_rate=0.003 | 4.631 | 4.633 | 5.320 | 5.298 |
| bible | 25 | learning_rate=0.01 | 6.065 | 5.637 | 6.100 | 6.088 |
| war_of_the_worlds | 1 | max_iters=500 | 5.951 | 5.989 | 6.472 | 6.449 |
| war_of_the_worlds | 2 | max_iters=1000 | 5.309 | 5.098 | 6.298 | 6.267 |
| war_of_the_worlds | 3 | max_iters=2000 | 4.619 | 4.188 | 6.310 | 6.267 |
| war_of_the_worlds | 4 | max_iters=5000 | 2.928 | 2.267 | 6.975 | 6.966 |
| war_of_the_worlds | 5 | max_iters=10000 | 0.914 | 0.661 | 9.272 | 9.424 |
| war_of_the_worlds | 6 | n_layer=1 | 5.556 | 5.503 | 6.500 | 6.476 |
| war_of_the_worlds | 7 | n_layer=2 | 5.190 | 5.230 | 6.416 | 6.384 |
| war_of_the_worlds | 8 | n_layer=6 | 5.147 | 5.103 | 6.273 | 6.234 |
| war_of_the_worlds | 9 | n_layer=8 | 4.959 | 5.110 | 6.295 | 6.275 |
| war_of_the_worlds | 10 | n_head=1 | 5.427 | 5.263 | 6.378 | 6.329 |
| war_of_the_worlds | 11 | n_head=2 | 5.354 | 5.231 | 6.337 | 6.304 |
| war_of_the_worlds | 12 | n_head=8 | 5.212 | 5.041 | 6.271 | 6.257 |
| war_of_the_worlds | 13 | n_embd=64 | 5.386 | 5.331 | 6.161 | 6.144 |
| war_of_the_worlds | 14 | n_embd=256 | 5.588 | 5.406 | 6.623 | 6.660 |
| war_of_the_worlds | 15 | n_embd=512 | 6.509 | 6.560 | 7.144 | 7.135 |
| war_of_the_worlds | 16 | batch_size=8 | 5.668 | 5.847 | 6.462 | 6.449 |
| war_of_the_worlds | 17 | batch_size=16 | 5.495 | 5.507 | 6.418 | 6.540 |
| war_of_the_worlds | 18 | batch_size=64 | 5.038 | 4.816 | 6.276 | 6.235 |
| war_of_the_worlds | 19 | block_size=32 | 5.287 | 5.324 | 6.330 | 6.316 |
| war_of_the_worlds | 20 | block_size=128 | 4.933 | 5.002 | 6.347 | 6.314 |
| war_of_the_worlds | 21 | block_size=256 | 5.151 | 5.025 | 6.436 | 6.455 |
| war_of_the_worlds | 22 | learning_rate=0.0001 | 6.648 | 6.561 | 6.858 | 6.852 |
| war_of_the_worlds | 23 | learning_rate=0.0003 | 6.212 | 6.102 | 6.504 | 6.486 |
| war_of_the_worlds | 24 | learning_rate=0.003 | 5.291 | 5.190 | 6.524 | 6.450 |
| war_of_the_worlds | 25 | learning_rate=0.01 | 6.275 | 6.120 | 6.941 | 6.925 |

## Figures

- `figures/fig1_learning_curves.png`
- `figures/fig2_sweeps.png`
- `figures/fig3_sensitivity_native.png`
- `figures/fig4_rank_agreement_native.png`
- `figures/fig3_sensitivity_fixed_context.png`
- `figures/fig4_rank_agreement_fixed_context.png`
- `figures/fig5_gap_vs_passes.png`
- `figures/fig6_config_transfer.png`
- `figures/fig7_old_vs_new.png`
- `figures/fig8_context_both_scores.png`
