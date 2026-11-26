# Chunking and retrieval settings in a small RAG pipeline: similarity scores on two AI Act texts and an off-topic paper

The study sweeps four settings of a retrieval-augmented generation (RAG) pipeline on three PDFs and records the embedding similarity between each query and its retrieved chunks, the length of each answer, and the time per query. Each added chunk ranks below those already retrieved, so the mean similarity falls as more chunks are retrieved; the shortest chunks scored highest; overlap moved the scores less than chunk size did; the off-topic paper scored lowest; and in the March runs, generation took over 99.6% of the summed query time. The scores are cosine similarities, not judgments of relevance, and no answer was scored.
Coursework for CS 6078 Generative AI, University of Cincinnati, spring 2026; revised November 2026.

## Question

The study measures how the number of retrieved chunks (top_k), chunk size, chunk overlap, and the answer-token budget (max_new_tokens) change the cosine similarity between a query and its retrieved chunks, the length of the answers, and the time per query, on documents of different topic and length. It cannot say whether a setting retrieves better passages or gives better answers: nobody judged whether a retrieved chunk answers its query, and no answer was scored.

## Setup

- Documents: the European Commission's 2021 AI Act proposal, COM(2021) 206 final (108 pages, in [`hw11_texts/`](hw11_texts/)); a January 2024 Council text of the AI Act (document 5662/24, 272 pages), marked LIMITE and not in this repository; and arXiv 2310.13625 (25 pages), Egan and Heim's proposal that compute providers run know-your-customer (KYC) checks, the paper the March runs used from the download script's list of five arXiv IDs. The script's label for the KYC paper calls it a paper on foundation models and the EU AI Act, and that label stays in the folder names, file names, and `doc_label` column; the paper is not about the AI Act text, and the original report wrongly called all three documents AI Act texts.
- Pipeline: LangChain's PyPDF loader and recursive character splitter, BAAI/bge-small-en-v1.5 embeddings (queries encoded without the instruction its model card suggests), cosine-similarity top-k retrieval, and answers from SmolLM-135M-Instruct, whose window is 2,048 tokens. The March runs sampled the answers without a seed.
- Sweeps: one setting at a time from a baseline of top_k 2, 500-character chunks, 100-character overlap, and 300 answer tokens: top_k 1 to 20 (8 values), chunk size 200 to 1,500 characters (6), overlap 0 to 200 characters (5), and 50 to 500 answer tokens (5).
- Queries: prohibited AI practices, requirements for high-risk AI systems, and transparency obligations, for 72 runs per document and 216 per machine. Both March runs were on March 14, 2026, one on a Colab NVIDIA H100 and one on a MacBook Pro CPU.
- Rerun ([`hw11_rerun/`](hw11_rerun/)): on November 12, 2026, the sweep ran again on an NVIDIA A10, with the same documents, retrieval, and prompt format and three logged seeds per setting (675 answers). Retrieved chunks went into the prompt in rank order only while the whole answer budget still fit in the 2,048-token window, and the top_k, chunk-size, and overlap sweeps allowed 768 answer tokens.

## Results

- Retrieving more chunks only adds lower-ranked ones, so the mean similarity of the top k falls as k grows: from 0.866 at top_k 1 to 0.777 at top_k 20 on the 2021 proposal (0.855 to 0.781 on the Council text, and 0.760 to 0.718 on the KYC paper). The top-ranked chunk's score is the same at every top_k.
- The shortest chunks scored highest: 200-character chunks gave the highest mean similarity of the top 2 for every document and query (0.872 on the 2021 proposal, against 0.796 at 1,500 characters). They also cut the proposal into 3,458 chunks instead of 261, and the best of many short candidates can score higher whether or not it says more about the query.
- Overlap moved the scores less than chunk size did, and not in one direction: across 0 to 200 characters, the mean of the top 2 spanned 0.026 on the KYC paper, 0.019 on the 2021 proposal, and 0.014 on the Council text.
- The KYC paper scored lowest: 0.751 at the baseline, against 0.851 and 0.840 for the 2021 proposal and the Council text, and below both at every setting.
- In the March runs, most answers stopped at the token budget (at every budget but 500). Using the rebuilt prompts, the rerun found that 17 of the 18 March top_k 20 answers ran past the generator's 2,048-token window. In the rerun, 507 of the 540 answers at the 768-token budget (94%) ended on their own, and the median length of all 540 was 464 tokens. Their length showed no detectable pooled rank correlation with top_k, chunk size, or overlap (all p > 0.17). At that budget, packing kept 12 or 13 chunks at top_k 15 and 20, so that sweep covers at most 13 chunks of context.
- In the March runs, generation took over 99.6% of the summed query time on both machines (retrieval plus generation, summed over the queries, which leaves out model loading, chunking, and embedding the chunks): 3.82 to 3.91 s per query on the H100 and 4.71 to 5.12 s on the CPU, averaged over each document's 72 runs, against 6.1 to 6.2 ms for retrieval on the H100. By a fit, the two took about the same time per generated token, and only the CPU slowed with longer prompts (the H100's context term is negligible), so in mean generation time, the H100 was 1.04 times as fast as the CPU at the baseline and 2.70 times as fast at top_k 20.

![Mean cosine similarity of retrieved chunks against top_k for three queries on the 2021 proposal, with bands from lowest to highest chunk score](hw11_experiments/full_exp_colab/exp_20260314_184951/The-AI-Act/topk_vs_similarity.png)

Each line is one query; the flat top of each band shows that the top-ranked chunk never changes as top_k grows.

Limits: there are three queries and three documents, which differ in topic, genre, length, and layout at once. No query has relevance labels, and the March runs did not save the retrieved chunks. The March answers were sampled without a seed, with decoding settings that were not logged, so identical runs gave answers of very different length; the rerun's answers were not scored either. The answer column in the March result CSVs is raw model output, not a reliable account of the AI Act. Timing is one run per machine.

## Run it

```bash
pip install -r requirements.txt
python hw11_scripts/kamp_hw11.py                                 # the full sweep: 216 runs with all three PDFs
python hw11_scripts/kamp_hw11.py --original --random             # the 2021 proposal and the arXiv paper
python hw11_scripts/kamp_hw11.py --original --quick --no-stats   # reduced grid on the 2021 proposal only
```

The full sweep also needs the Council text, which is not in this repository, saved as `hw11_texts/AIA-Trilogue-Coreper.pdf`; without it, the script stops. If `hw11_texts/The-AI-Act.pdf` is missing, the script downloads it from artificialintelligenceact.eu, a third-party site (the official text is on [EUR-Lex](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:52021PC0206)). For its third document, the script shuffles its five arXiv IDs and reuses the first of those papers it finds in `hw11_texts/`. If none is there, it tries to download them in that order until one succeeds, and if every download fails, the run continues without a third document, so the 216-run count needs all three PDFs. To repeat the reported run, save arXiv 2310.13625 as `hw11_texts/Foundation_Models_EU_AI_Act_arxiv_2310.13625.pdf` and keep the other four out of that folder. A run writes its results to a new `hw11_experiments/exp_<time>/` folder and its console log to `hw11_printouts/`, but it rewrites the committed text statistics in `hw11_text_stats/` in place (unless `--no-stats`), so run it in a fresh copy of this folder. Summed over the sweep's queries, retrieval and generation took 13.9 minutes on the H100 and 17.9 minutes on the CPU. The H100 run's notebook logs its whole run at 1,022.4 s (17.0 minutes), which also covers model loading, text statistics, chunking and embedding the documents, and extra baseline answers; the CPU run's whole time was not logged.

[`kamp_hw11_colab.ipynb`](hw11_scripts/kamp_hw11_colab.ipynb) runs the sweep on Colab. The notebook reads the project folder from `PROJECT_DIR`: set that environment variable, or edit its default at the top of the notebook (`/content/drive/MyDrive/rag-oat-study-colab`). The saved outputs still show the original Drive paths, and the three answers they print about the Council text are blank. It writes its own March copies of the scripts there, so keep that folder apart from this one. Its copy of `text_stats.py` predates the skip in `hw11_scripts/text_stats.py` (below) and still writes word lists for every document it reads.

```bash
python hw11_rerun/rerun.py --out NEW_FOLDER --device cuda --texts PDFS   # the rerun; NEW_FOLDER new and empty, PDFS holds all three PDFs
python hw11_rerun/analyze.py --results NEW_FOLDER --out NEW_FOLDER/analysis
python hw11_rerun/rerun.py --out SMOKE_RESULTS --smoke --device cpu      # a tiny version on the committed 2021 proposal
```

The rerun needs the packages in [`hw11_rerun/requirements.txt`](hw11_rerun/requirements.txt) and PyTorch, the three PDFs (checked by SHA-256), and the two models at their pinned revisions, which download from Hugging Face. The smoke run reads the study PDFs it finds in `hw11_texts/` (its default `--texts`), where the 2021 proposal is enough, and uses randomly initialized models, with no downloads. Give `--out` a new, empty folder: when every answer is done, a run writes `units.csv`, `original_rows.csv`, and `DONE.json` there, replacing any already in it. A run's `original_rows.csv` re-encodes the March answers from the committed CSVs, where the blank answers (below) count as zero tokens, so the committed `hw11_experiments/rerun_20261112/original_rows.csv`, written before those answers were blanked, is the record of the March token counts the paper uses.

Results from all three runs are in [`hw11_experiments/`](hw11_experiments/): one sweep CSV per document, with figures, for the H100 run (`full_exp_colab/`) and the CPU run (`full_exp_local/`), and the rerun's records in `rerun_20261112/`. Its `units.csv` has one row per answer and no answer or document text, `original_rows.csv` holds every March row's prompt length as the rerun rebuilt it, and `analysis/` is what `analyze.py` wrote from those files. In the March result CSVs, all 144 answers about the Council text are blank, as are 6 answers about the 2021 proposal that each contain a run of eight or more words found in the Council text but not in the proposal; their lengths, scores, and times remain. The Council text's statistics in `hw11_text_stats/` keep its counts and length charts but no word lists, and `text_stats.py` writes none for it. `hw11_scripts/rag_pipeline.py` and `experiment_runner.py` each lack one header comment line that the rerun's copies had, so their SHA-256 no longer matches `code_sha256` in the rerun's session record (`env/`).

## Credits

The pipeline follows Appendix C of *Hands-On Generative AI with Transformers and Diffusion Models* by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker (O'Reilly). Copyright 2025 Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, 978-1-098-14924-6.

`hw11_texts/The-AI-Act.pdf` is the European Commission's proposal COM(2021) 206 final. © European Union, 2021. It is shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), unmodified.

By their model cards, BAAI/bge-small-en-v1.5 is under the MIT License and SmolLM-135M-Instruct is under the Apache License 2.0. The arXiv paper 2310.13625 (J. Egan and L. Heim) downloads from arXiv at run time and is not in this repository.

## License

The code is under the MIT License. The 2021 proposal in `hw11_texts/` is not covered by it; see Credits. Model weights download from Hugging Face under their own licenses.

## Known issues

Known issues for this study are listed in the repository's [`KNOWN-ISSUES.md`](../KNOWN-ISSUES.md#xii-chunking-and-retrieval-settings-in-a-small-rag-pipeline).
