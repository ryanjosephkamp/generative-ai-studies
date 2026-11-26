# *Rags, revisited*: chunking and retrieval in a small RAG pipeline

*Coursework for CS 6078 Generative AI, Spring 2026 (Assignment 11); Revised November 2026.*

Retrieval-augmented generation (RAG) answers a question in two steps: it finds the passages of a document whose embeddings are closest to the question's, and it hands them to a language model as context. The course's GA14A script does this for the European Commission's 2021 AI Act proposal, following Appendix C of the course textbook (*Hands-On Generative AI with Transformers and Diffusion Models*, by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, O'Reilly, 2024). This study extended the script to a sweep: it changed one setting at a time and logged what happened to the retrieval scores, the answers, and the time.

*Limitations*: A retrieval score is the cosine similarity between the query's embedding and a chunk's embedding. It says how close the two are in the embedding model's space, not whether the chunk answers the question; nobody judged that, and no answer was scored either. There are three queries and three documents, one of them off-topic.

## The pipeline and the sweep

- **Pipeline:** LangChain's PyPDF loader reads the PDF one page at a time, and its recursive character splitter cuts each page into chunks of at most a given number of characters, with a target overlap. BAAI/bge-small-en-v1.5 embeds every chunk and the query, the pipeline keeps the `top_k` chunks closest to the query, and SmolLM-135M-Instruct writes the answer from them. The generator samples (by the library's defaults, which the original runs didn't log: temperature 0.7, top-k sampling over 50 tokens), with no seed in the original runs, and its window is 2,048 tokens.
- **Settings:** from a baseline of `top_k` 2, 500-character chunks, 100 characters of overlap, and 300 answer tokens, each sweep varies one setting: `top_k` 1 to 20, chunk size 200 to 1,500 characters, overlap 0 to 200 characters, and the answer budget 50 to 500 tokens.
- **Queries:** prohibited AI practices (GA14A's own query), requirements for high-risk systems, and transparency obligations.
- **Runs:** 216 runs on a Colab NVIDIA H100 and 216 on a MacBook Pro CPU, both on March 14, 2026, and a rerun on November 12, 2026 (below).

## Three documents, one of them off-topic

<!-- [[table (pop-out): Table I of the paper, each document's pages, words, chunks at the baseline, and baseline score for each query.]] -->
<!-- github -->

**Table I.** The documents and their baseline scores: the mean similarity of the top 2 chunks (500 characters, overlap 100) for each query, and the mean over the three. Chunks are at the baseline chunking. H100 run.

<table><thead><tr><th>Document</th><th>Pages</th><th>Words</th><th>Chunks</th><th>Q1</th><th>Q2</th><th>Q3</th><th>Mean</th></tr></thead><tbody><tr><td>2021 proposal</td><td>108</td><td>46,355</td><td>851</td><td>0.8418</td><td>0.8604</td><td>0.8504</td><td>0.8509</td></tr><tr><td>Council text</td><td>272</td><td>93,496</td><td>1,687</td><td>0.8462</td><td>0.8629</td><td>0.8094</td><td>0.8395</td></tr><tr><td>KYC paper</td><td>25</td><td>12,495</td><td>232</td><td>0.7547</td><td>0.7685</td><td>0.7312</td><td>0.7515</td></tr></tbody></table>

<!-- /github -->

- **The 2021 proposal:** the Commission's proposal for the AI Act, COM(2021) 206 final, 108 pages.
- **The Council text:** a January 2024 Council text of the AI Act (document 5662/24), 272 pages. It's marked LIMITE and isn't public, so its PDF is not in the repository and the March answers about it (144, 72 in each run) are blank there, as are 6 answers about the 2021 proposal that each contain a run of eight or more words found in the Council text but not in the proposal: 150 blank answers in all. Its runs are described here only by their scores, lengths, token counts, and times.
- **The KYC paper:** Janet Egan and Lennart Heim's proposal that the US government require compute providers to run know-your-customer checks (arXiv 2310.13625), 25 pages. Its most frequent words other than stop words are "AI" (260), "compute" (189), "scheme" (76), and "KYC" (76). The script drew it at random from five arXiv IDs whose labels in the code match none of the five papers, and that label, which calls it a paper on foundation models and the EU AI Act, is still in the repository's folder and file names.

## Retrieving more chunks only adds lower-scoring ones

<!-- [[figure (pop-out): hw11_experiments/full_exp_colab/exp_20260314_184951/The-AI-Act/topk_vs_similarity.png, the mean score of the retrieved chunks against top_k for the three queries on the 2021 proposal, with bands from the lowest to the highest chunk score; the band's flat top is the top-ranked chunk, which never changes.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/topk_vs_similarity.dark.svg"><img src="../figures/site/topk_vs_similarity.light.svg" alt="Line chart of cosine similarity against top_k, one line per query with a shaded band: Q1 (prohibited practices), Q2 (high-risk requirements), and Q3 (transparency). All three start near the top of the axis and fall, steeply at first and then slowly. Q2 stays highest; Q1 starts above Q3 but ends lowest, its band reaching down to about 0.72." loading="lazy"></picture>

*Plate 1.* The mean score of the retrieved chunks against top_k for the three queries on the 2021 proposal, with bands from the lowest to the highest chunk score. The band's flat top is the top-ranked chunk, which never changes.

<!-- /github -->

Each added chunk ranks below those already retrieved, so the mean score of the top k can only fall as k grows. On the 2021 proposal, averaged over the three queries, the chunks ranked 1, 2, 5, 10, and 20 score 0.866, 0.836, 0.783, 0.766, and 0.755, and the mean of the top k falls from 0.866 to 0.777. About half of each document's fall (49% to 55%) comes by `top_k` 5. The fall is arithmetic on a ranked list: it shows how fast scores drop with rank, not that more chunks retrieve worse passages.

## The shortest chunks score highest, among many more candidates

<!-- [[table (pop-out): Table II of the paper, chunk counts and the mean score of the top 2 chunks by chunk size for the three documents.]] -->
<!-- github -->

**Table II.** Chunk count and the mean score of the top 2 chunks by chunk size (overlap 100 characters), averaged over the three queries. H100 run.

<table><thead><tr><th></th><th colspan=3>Chunks</th><th colspan=3>Mean score of top 2</th></tr><tr><th>Size</th><th>2021</th><th>Council</th><th>KYC</th><th>2021</th><th>Council</th><th>KYC</th></tr></thead><tbody><tr><td>200</td><td>3,458</td><td>6,521</td><td>855</td><td>0.8724</td><td>0.8637</td><td>0.7747</td></tr><tr><td>300</td><td>1,724</td><td>3,252</td><td>450</td><td>0.8461</td><td>0.8374</td><td>0.7678</td></tr><tr><td>500</td><td>851</td><td>1,687</td><td>232</td><td>0.8509</td><td>0.8395</td><td>0.7515</td></tr><tr><td>750</td><td>536</td><td>1,078</td><td>144</td><td>0.8158</td><td>0.8228</td><td>0.7418</td></tr><tr><td>1,000</td><td>399</td><td>824</td><td>106</td><td>0.8153</td><td>0.8297</td><td>0.7446</td></tr><tr><td>1,500</td><td>261</td><td>584</td><td>75</td><td>0.7958</td><td>0.8165</td><td>0.7385</td></tr></tbody></table>

<!-- /github -->

Chunks of 200 characters gave the highest mean score of the top 2 for every document and query: 0.872 on the 2021 proposal, against 0.796 at 1,500 characters. But the 200-character chunking cuts the proposal into 3,458 chunks instead of 261, 13.2 times as many, and each is a much shorter text. The best of many short candidates can score higher whether or not it says more about the question, so the scores cannot show that short chunks retrieve better passages. Short chunks also hand the generator less: 289 characters of context at `top_k` 2 instead of 2,608.

<!-- github -->

*Plate 2, live:* [Many short candidates, a few long ones](https://ryanjosephkamp.github.io/generative-ai-studies/rag-oat-study/#plate-2), a live plate on the book's site.

<!-- /github -->

## Overlap moves the average scores less than chunk size, and not in one direction

<!-- [[table (pop-out): Table III of the paper, the change in score from overlap 0 and the realized overlap at each nominal overlap.]] -->
<!-- github -->

**Table III.** Overlap: the change in the mean score of the top 2 from overlap 0 (the score at 0 in parentheses), and the realized overlap, the mean number of characters a chunk shares with the next one on its page. Chunks of 500 characters. H100 run; realized overlap from a check outside this repository.

<table><thead><tr><th></th><th colspan=3>Change in mean score from 0</th><th colspan=3>Realized overlap (chars)</th></tr><tr><th>Overlap</th><th>2021</th><th>Council</th><th>KYC</th><th>2021</th><th>Council</th><th>KYC</th></tr></thead><tbody><tr><td>0</td><td>(0.8317)</td><td>(0.8278)</td><td>(0.7333)</td><td>0</td><td>0</td><td>0</td></tr><tr><td>50</td><td>+0.004</td><td>+0.008</td><td>+0.010</td><td>4</td><td>11</td><td>3</td></tr><tr><td>100</td><td>+0.019</td><td>+0.012</td><td>+0.018</td><td>76</td><td>75</td><td>68</td></tr><tr><td>150</td><td>+0.005</td><td>−0.002</td><td>+0.017</td><td>96</td><td>107</td><td>103</td></tr><tr><td>200</td><td>+0.014</td><td>+0.011</td><td>+0.026</td><td>165</td><td>171</td><td>162</td></tr></tbody></table>

<!-- /github -->

Across 0 to 200 characters of overlap, the mean score of the top 2, averaged over the three queries, spanned 0.026 on the KYC paper and less on the other two (chunk size moved it by 0.036 on the KYC paper and 0.077 and 0.047 on the 2021 proposal and the Council text), and not in one direction: 150 scored below 100 on all three documents. One possible reason, not tested: the splitter carries whole pieces of text into the next chunk, so the overlap it actually produces comes in steps. At a nominal 50 characters, 48% to 89% of chunk boundaries share no text at all, and a chunk shares only 3 to 11 characters with the next on average. Those realized values come from a check that isn't in the repository.

## The off-topic paper scores lowest everywhere

The KYC paper scored 0.751 at the baseline, against 0.851 and 0.840 for the two AI Act texts, and below both at every setting. An off-topic document shows up clearly in the scores. With one off-topic document, though, topic cannot be separated from genre, length, or layout.

## The original answers hit two limits

<!-- [[table (pop-out): Table IV of the paper, where answers stopped at each budget in the March runs and in the rerun.]] -->
<!-- github -->

**Table IV.** Where answers stopped, by answer-token budget. March: answers within two tokens of the budget or longer, re-encoded, out of all answers at that budget (the 300-token rows include the `top_k`, chunk-size, and overlap sweeps). Rerun: answers that ended at the end token, answers stopped at the budget, and the median length in tokens.

<table><thead><tr><th></th><th colspan=2>March: at budget</th><th colspan=3>Rerun</th></tr><tr><th>Budget</th><th>H100</th><th>CPU</th><th>Ended</th><th>At budget</th><th>Median</th></tr></thead><tbody><tr><td>50</td><td>8/9</td><td>8/9</td><td>1/27</td><td>26</td><td>50</td></tr><tr><td>100</td><td>7/9</td><td>9/9</td><td>3/27</td><td>24</td><td>100</td></tr><tr><td>200</td><td>9/9</td><td>7/9</td><td>6/27</td><td>21</td><td>200</td></tr><tr><td>300</td><td>127/180</td><td>133/180</td><td>4/27</td><td>23</td><td>300</td></tr><tr><td>500</td><td>3/9</td><td>2/9</td><td>17/27</td><td>10</td><td>440</td></tr><tr><td>768</td><td>—</td><td>—</td><td>507/540</td><td>33</td><td>464</td></tr></tbody></table>

<!-- /github -->

- **The budget.** Counted with the generator's own tokenizer (within two tokens of the budget or longer), 260 of the 360 March answers at 300 tokens (72%) stopped at the budget, and most did at every budget but 500. So the March answer lengths are censored by the budget.
- **The window.** At `top_k` 20, the prompts alone, as the rerun rebuilt them, were 1,845 to 2,140 tokens, and on those counts, 17 of the 18 `top_k` 20 answers ran past the generator's 2,048-token window. The library raised no error.
- **The noise.** With no seed, four identical baseline runs gave answers whose lengths differ by 95 words on average.

## With room to finish, no pooled trend in answer length

<!-- [[figure (pop-out): Fig. 2 of the paper, every rerun answer's length in the top_k sweep, marked by whether it ended on its own, with the median at each top_k.]] -->
<!-- github -->

*Plate 3, live:* [Rerun answer lengths in the top_k sweep, against a 768-token budget](https://ryanjosephkamp.github.io/generative-ai-studies/rag-oat-study/#plate-3), a live plate on the book's site.

<!-- /github -->

The rerun used the same documents, retrieval, and prompt format, and the decoding settings above, on an NVIDIA A10 with a direct call to the generator, and changed three things in the design: chunks went into the prompt in rank order only while the whole answer budget still fit in the window; answers outside the budget sweep could run to 768 tokens; and every answer had a logged seed, 3 per setting (675 answers). Its retrieval matched all 432 March rows in context length and chunk count, with scores within a millionth.

- **94% of the answers at a 768-token budget ended on their own.** The median length at that budget was 464 tokens (354 in words), well past the old 300-token budget.
- **No detectable pooled trend with the settings.** Spearman's rank correlation of answer length with `top_k`, chunk size, and overlap was +0.09, +0.05, and +0.02 (p = 0.18, 0.55, and 0.78; three unadjusted tests). Packing kept only 12 or 13 chunks at `top_k` 15 and 20, so the sweep covers at most 13 chunks of context.
- **Large spread between seeds.** At one setting and the 768-token budget, length varied between seeds with an SD of 160 tokens on average.

The pooled tests detect no relation with this many answers, but that is not evidence that there's none (they could miss one that differs by document or query or doesn't run in one direction). And length is not quality: nobody read the rerun's answers.

## What the answers say, by reading

In a reading of ten March answers about the 2021 proposal and the KYC paper (none was scored), some copy wording from the proposal's Article 5, and some add claims that are false. One answer about the KYC paper calls the Act "a federal legislation created by the United States Congress in 2010"; another, about the 2021 proposal, places the prohibited practices "in Article 5 of the United Nations Convention on International Trade in Endangered Species (CITES)."

## Generation is the time, and by a fit, the H100 helps this small model mainly with long prompts

<!-- [[table (pop-out): Table V of the paper, generation and retrieval times, generation's share, and summed query time on the H100 and the CPU.]] -->
<!-- github -->

**Table V.** Query times in the March runs, H100 / CPU, over each document's 72 runs (all four sweeps). Summed query time is retrieval plus generation, summed over the runs; it leaves out model loading, chunking, and embedding the chunks.

<table><thead><tr><th>H100 / CPU</th><th>2021</th><th>Council</th><th>KYC</th></tr></thead><tbody><tr><td>Generation, mean (s)</td><td>3.86 / 4.71</td><td>3.91 / 5.12</td><td>3.82 / 5.04</td></tr><tr><td>CPU ÷ H100</td><td>1.22</td><td>1.31</td><td>1.32</td></tr><tr><td>Retrieval, mean (ms)</td><td>6.2 / 14.4</td><td>6.1 / 15.6</td><td>6.1 / 15.9</td></tr><tr><td>Generation share (%)</td><td>99.84 / 99.70</td><td>99.84 / 99.70</td><td>99.84 / 99.68</td></tr><tr><td>Summed query time (s)</td><td>278.5 / 340.1</td><td>282.1 / 370.1</td><td>275.7 / 364.0</td></tr></tbody></table>

<!-- /github -->

<!-- [[figure (pop-out): Fig. 3 of the paper, mean generation time by top_k on the H100 and the CPU, nine runs per point; at top_k 20, 17 of the 18 answers ran past the window.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/paper-fig3.dark.svg"><img src="../figures/site/paper-fig3.light.svg" alt="Line chart of generation time in seconds against top_k, with highlighted CPU squares and H100 circles. The H100 line stays nearly flat, under 5 seconds throughout. The CPU line starts just below it at top_k 1, crosses above it by 3, and climbs past 10 seconds at top_k 20, with its biggest jump between 10 and 15." loading="lazy"></picture>

*Plate 4.* Mean generation time per query in the March `top_k` sweep (300-token budget; nine runs per point: three documents and three queries; the `top_k` values are equally spaced). At `top_k` 20, 17 of the 18 answers ran past the generator's window.

<!-- /github -->

Retrieval averaged 6.1 to 6.2 ms per query on the H100 and 14.4 to 15.9 ms on the CPU; generation took over 99.6% of the summed query time on both. By a fit to the one sweep on each machine, both took about the same time per generated token (15.5 and 15.0 ms), but the CPU also slowed by about 0.77 s for every 1,000 characters of context, and the H100 didn't. So in mean generation time, the H100 was only 1.04 times as fast at the baseline (the 36 baseline runs in each machine's sweep), and at `top_k` 20, where 17 of the 18 answers ran past the window, it was 2.70 times as fast.

Summed over all queries, retrieval and generation took 13.9 minutes on the H100 and 17.9 on the CPU. Those are not run times: the H100 run's notebook logs the whole run at 17.0 minutes, with model loading, text statistics, and chunking, and the CPU run's whole time was not logged.

## What this shows

In this pipeline, retrieving more chunks only added lower-scoring ones; the shortest chunks scored highest, but the scores cannot say they retrieve better; overlap moved the average scores less than chunk size did; and an off-topic document stood out. The small generator's answers, given room, ran to a median of 464 tokens, with no detectable pooled trend across the retrieval settings, and nothing here says whether any of them was right. A natural next step would be to judge the chunks the rerun saved (kept outside the repository) against the proposal's articles, so that the scores can be compared with relevance.
