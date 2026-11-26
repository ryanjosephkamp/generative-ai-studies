# Hyperparameter sensitivity of a small GPT on held-out text: seven parameters, three texts, three seeds

The study trains a small GPT decoder from scratch on three texts, varies seven hyperparameters one at a time around a baseline, and scores every run on held-out text (the last 10% of each text), with three seeds per configuration. On the smallest text, held-out loss is lowest at 750 to 1,500 steps and then rises while training loss keeps falling, so training length ranks first there by doing harm; on the other two, embedding size and learning rate move held-out loss most. The seven parameters rank in a similar order on the three texts (Kendall's W 0.857), and many neighbors in each ranking are within seed noise.
Coursework for CS 6078 Generative AI, University of Cincinnati, spring 2026; held-out rerun November 2026.

## Question

The study measures which of seven hyperparameters (training iterations, layers, attention heads, embedding size, batch size, context length, and learning rate) moves a small GPT's held-out loss most, and whether that ranking, and the best value of each parameter, carries over from one text to another.

## Setup

- Model: [`hw10_scripts/gpt_model.py`](hw10_scripts/gpt_model.py), the model code of the March runs: a GPT decoder in the style of nanoGPT, with the GPT-2 tokenizer (tiktoken), no bias terms, and one matrix shared by the input and output embeddings. The baseline has 4 layers, 4 heads, 128-dimensional embeddings, batch size 32, a 64-token context, 1,000 steps, and learning rate 0.001, for 7,233,536 parameters.
- Texts, in [`hw10_training_texts/`](hw10_training_texts/): Tiny Shakespeare (338,025 tokens), a King James Bible file without book titles or chapter and verse numbers (1,024,247 tokens), and H. G. Wells' The War of the Worlds (84,996 tokens).
- Split: the last 10% of each text's tokens is held out, and training batches come only from the first 90%. The held-out part differs in content from the training part (the Bible's runs from Acts 22 to the end of Revelation), so losses are compared within a text, never across texts.
- Sweeps: 25 configurations per text, with the baseline counted as a value of every sweep: iterations 500 to 10,000, layers and heads 1 to 8, embedding size 64 to 512, batch size 8 to 64, context length 32 to 256, and learning rate 0.0001 to 0.01. Every run uses Adam at a constant learning rate, with no warmup, decay, gradient clipping, or weight decay, in 32-bit floating point.
- Seeds: 0, 1, and 2 for every configuration. Within a seed, runs with the baseline's parameter shapes start from the same weights, and runs with its batch size and context length draw the same batches. The five iteration settings are read from one 10,000-step run per text and seed, for 189 training runs in 1.9 hours on one NVIDIA A10 GPU, finished on November 11, 2026.
- Scores, in nats per token: native held-out loss (the primary score, over whole windows of the model's own context length), fixed-context held-out loss (every held-out token from position 32 on, predicted from exactly the 32 tokens before it, the same tokens for every model), and training loss on parts of the training text. Training length is also counted in passes over the training part (tokens seen in training divided by the training part's length). Each configuration and seed also writes a text sample: the fixed prompt "enemy to the people" followed by 200 generated tokens.
- Statistics: a parameter's range is the largest minus the smallest seed-mean loss over its values. Seven contrasts named before the results get 95% t intervals with 2 degrees of freedom.

## Results

- The War of the Worlds: held-out loss is lowest at 750 steps (20.1 passes over the training part) in two seeds and at 1,500 (40.2 passes) in the third. After 2,000 steps, it rises at every scoring step in every seed, to 9.272 at 10,000 steps, while training loss falls to 0.661.
- Tiny Shakespeare: held-out loss is lowest at 5,000 steps (33.7 passes) in all three seeds. On the King James Bible, the seed mean is still falling at 10,000 steps (4.608, at 22.2 passes).
- Against the baseline's 1,000 steps, 10,000 steps lower held-out loss by 0.624 on the Bible and 0.136 on Shakespeare and raise it by 2.974 on The War of the Worlds; all three intervals exclude zero.
- At 1,000 steps, the baseline's learning rate of 0.001 has the lowest seed-mean held-out loss on all three texts, but on none does the native interval separate it from 0.003. Embeddings wider than 128 are worse on every text: 512 is worse than 128 by 1.267 on Shakespeare, 1.139 on the Bible, and 0.845 on The War of the Worlds. The 512-dimensional model also fits its own training text poorly, so it underfits after 1,000 steps rather than overfitting.
- With neighbors closer than twice the pooled seed standard deviation joined by ≈, the native rankings are:
  - Shakespeare: embedding ≈ learning rate > iterations > batch ≈ layers > context ≈ heads
  - Bible: embedding ≈ learning rate > iterations > batch > heads ≈ context ≈ layers
  - The War of the Worlds: iterations > embedding > learning rate > layers ≈ batch ≈ context ≈ heads
- Kendall's W over the seven ranges on the three texts is 0.857 (0.794 to 0.873 across the seeds' own losses). The fixed-context score puts the same three parameters on top on every text, with the same W.
- The samples do not recite long passages: the longest run of words from a 10,000-step sample that appears in its own text is 3 words for Shakespeare, 6 for the Bible, and 7 for The War of the Worlds. The evidence for memorization is the training loss, which on The War of the Worlds falls to 0.661 at 10,000 steps; the gap between held-out and training loss, which grows from 1.201 at 1,000 steps to 8.611 at 10,000, shows overfitting.

Limits: three seeds give wide intervals (critical value 4.30), and the intervals are not adjusted for multiplicity. Each text has one held-out block, at its end. The results are for one recipe at 3.4 to 38.4 million parameters with one tokenizer, and the one-at-a-time design cannot show interactions between parameters. Best values are picked on the same held-out set they report. The run used deterministic settings, but a repeat was not checked.

## The March run

The original run, submitted in March 2026, trained the same model on the same 25 configurations per text, one run each, and used a different King James Bible file, one that kept chapter and verse numbers, so its Bible numbers describe another text. The loss its report called the final validation loss was the loss on one random batch of the training text (`train_gpt` in `gpt_model.py`), so it rewarded memorization: after about 241 passes over The War of the Worlds at 10,000 steps, it was 0.914, where the rerun's held-out loss is 9.272. Its summaries also left the baseline out of six of the seven sweeps, which made learning rate 0.003 look best on every text; with the baseline counted, 0.001 is lower on Shakespeare and the Bible on the March loss. Its ranges put training length first on every text, with rank agreement between texts of Kendall's τ of at least 0.904 (computed as its summaries computed it); on held-out text, training length ranks first only on The War of the Worlds.

[`hw10_rerun/march/`](hw10_rerun/march/) keeps the March results tables for the three texts. The March training driver, summaries, report, Bible file, and run folders are not in this repository; `hw10_scripts/gpt_model.py` is the March model and training code.

## Run it

```bash
pip install -r requirements.txt
python hw10_rerun/test_rerun.py                                  # checks on CPU
python hw10_rerun/rerun.py --out RESULTS --device cuda           # the held-out study: three texts, seeds 0, 1, and 2
python hw10_rerun/analyze.py --results RESULTS --out ANALYSIS    # tables, figures, and summary.md
```

`python hw10_rerun/rerun.py --out SMOKE_RESULTS --smoke --device cpu` runs a small version on a CPU. The checks and the study tokenize the texts with tiktoken, which downloads the GPT-2 tokenizer files on first use unless they are already in its cache or `--tokenizer-dir` names a folder that holds them. `hw10_rerun/results/` holds the November 2026 run's per-run records, and `hw10_rerun/analysis/` the tables, figures, and summary that `analyze.py` made from them. Give `rerun.py` a new folder: run into `hw10_rerun/results/`, it skips every finished run but still adds a session record to `env/` and rewrites `DONE.json`. `hw10_scripts/gpt_model.py` differs from the copy that run hashed (`code_sha256` in its session record) by one header comment line, so its SHA-256 no longer matches.

## Credits

- The model code in `hw10_scripts/gpt_model.py` is adapted from Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT), under the MIT License; its notice is below.
- Tiny Shakespeare (`tinyshakespeare.txt`) is the excerpt of Shakespeare's plays in Andrej Karpathy's [char-rnn](https://github.com/karpathy/char-rnn) repository (`data/tinyshakespeare/input.txt`).
- The War of the Worlds (`gutenberg_36.txt`) is [Project Gutenberg eBook #36](https://www.gutenberg.org/ebooks/36), with the Project Gutenberg header and footer removed.
- The course's textbook, which covers transformers in chapter 2, is *Hands-On Generative AI with Transformers and Diffusion Models* by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker (O'Reilly). Copyright 2025 Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, 978-1-098-14924-6.

nanoGPT's notice:

```text
MIT License

Copyright (c) 2022 Andrej Karpathy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## License

The code is under the MIT License; the model code adapted from nanoGPT also carries nanoGPT's notice, above. The training texts in [`hw10_training_texts/`](hw10_training_texts/) are not covered by it. The War of the Worlds was published as a book in 1898, and its author died in 1946. The King James Version is in the public domain in the United States; in England, Wales, and Northern Ireland, Cambridge University Press administers the Crown's rights in it under royal letters patent. Where the committed Bible file came from is not recorded.

## Known issues

Known issues for this study are listed in the repository's [`KNOWN-ISSUES.md`](../KNOWN-ISSUES.md#xi-hyperparameter-sensitivity-of-a-small-gpt-on-held-out-text).
