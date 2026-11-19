# Speech recognition and synthesis with Hugging Face models

Two course assignments (13 and 14) ran the speech recognition scripts of a textbook chapter on the same spoken Australian English banking requests from MINDS-14. This study combines those recognition runs, computes every word and character error rate (WER and CER) with one text rule, and adds assignment 14's long-form recognition and text-to-speech (TTS) tests. It compares recognizers, measures what happens when audio is handed to a model at the wrong sampling rate, and checks three TTS systems by transcribing their output; the TTS tests synthesize short texts of their own, not the banking recordings.
Coursework for CS 6078 Generative AI, University of Cincinnati, spring 2026 (assignments 13 and 14); combined and revised November 2026.

## Questions

- How much do the recognizer and its size change the WER on spoken Australian English banking requests: wav2vec 2.0, Whisper tiny, small, and medium, and SpeechT5 ASR? And do two interfaces to the same Whisper model, `pipeline()` and `generate()`, differ?
- What does declaring the wrong sampling rate do? A model told that audio is 16 kHz plays it faster or slower than it was recorded.
- How does the chunk length of Whisper's long-form pipeline change a transcript?
- How do the controls of SpeechT5 (speaker embedding), MMS-TTS (seed, speaking rate), and Bark (prompt cues, voice presets, export rate) change the audio and Whisper's reading of it?

## Setup

- Recognition: MINDS-14 (`PolyAI/minds14`, en-AU, train split), 654 Australian English banking requests, some phoned in to a voice assistant and the rest recorded online, distributed at 8 kHz and resampled to 16 kHz. Its references are machine-made (its authors transcribed the audio with Google's speech recognizer). Both assignments drew clips with `random.Random(42)`. The model comparison uses the 20 clips both assignments scored, assignment 13's 20, which are the first 20 of assignment 14's 24 (373 reference words). Each assignment's sampling-rate test used 10 clips, and the analysis uses the 9 both used, with arrays at 8, 16, 22.05, 24, and 48 kHz all declared as 16 kHz (2x, 1x, 0.726x, 0.667x, and 0.333x playback speed).
- Scoring: `jiwer` WER and CER after lowercasing, deleting apostrophes, and turning other punctuation into spaces; mean and corpus WER, 95% bootstrap intervals, and exact Wilcoxon signed-rank tests with a Holm correction.
- Long-form: Whisper-small `pipeline()` with timestamps on the first 60 s of LibriSpeech `train.clean.360`, chunks of 5, 10, and 15 s, batch sizes 4 and 8. There is no reference text, so the runs are scored by agreement with the 5-second, batch-8 transcript: one minus the character edit distance over the longer length, after the assignment's own text rule.
- Synthesis: SpeechT5 with a CMU ARCTIC x-vector or a zero vector, MMS-TTS (VITS) with three seeds and three speaking rates, and Bark (`suno/bark-small`) with three prompt styles and two voice presets. Whisper-small transcribed the Bark clips and the cross-system clips, and round-trip WER scores Whisper's transcript against the words to be spoken. No one listened to any clip.
- Hardware: Google Colab (GPU type not logged). Assignment 13's device was not logged; its code and times point to the GPU, with Whisper in float16. In assignment 14, only the models run through Transformers' `pipeline()` used the GPU; wav2vec 2.0, Whisper `generate()`, SpeechT5, MMS-TTS, and Bark ran on the CPU, so its timings compare workflows only within one device. Library versions were not logged.

## Results

- On the 20 clips, Whisper-medium and Whisper-small had the lowest mean WER (0.172 and 0.180), then Whisper-small through `pipeline()` 0.201, Whisper-tiny 0.259, wav2vec 2.0 0.407, and SpeechT5 ASR 0.610. Whisper-small was lower than wav2vec 2.0 on 15 clips and higher on 1 (Holm-adjusted p 0.0026); medium and small had the same WER on 17 of the 20 clips and cannot be separated. SpeechT5's output is capped by the course script's `max_new_tokens=70`: 13 of its 20 transcripts stop at 68 or 69 characters, some mid-word, so its WER describes this capped run.
- Whisper-small through `pipeline()` and `generate()` gave the same WER on 18 of 20 clips and the same words on 16; no difference between the interfaces is detectable here.
- Seven of the 20 references read as faulty transcripts (a reading of the text, made with the outputs in view, not a check against the audio). They hold 61% of the reference words and 86% to 88% of the word errors of Whisper-small, Whisper-medium, and the Whisper-small pipeline.
- On the 9 shared clips, wav2vec 2.0 got worse on every clip at every wrong speed (mean WER 0.341 at 1x; 0.686 to 0.981 otherwise). Whisper-small rose less in absolute WER at the moderate speeds: through `generate()`, from 0.135 to 0.344 at 2x, and through the pipeline, from 0.128 to 0.329. At 2x, 0.726x, and 0.667x, it was worse on 5 of the 9 clips and the same on the rest (Holm p 0.25, not significant). At 0.333x, it returned "Thank you.", one word, or nothing on every clip (mean 0.976).
- On the 60-second passage, 5- and 10-second chunks gave nearly the same transcript (similarity 0.993), and batch size never changed the text. With 15-second chunks, Whisper repeated "the president of the United States" 55 times in a row (56 in all) and returned 498 words, against 151 with 5-second chunks, with no error raised. Agreement is not accuracy: no transcript was checked against the LibriSpeech text.
- With a zero speaker vector, SpeechT5's clips had 2.3 to 2.9 times lower RMS than with the x-vector and a flatter spectrum (median spectral flatness 0.059 to 0.071 against 0.001 to 0.002), and pYIN found a pitch in 0% to 43% of their frames against 78% to 95% with the x-vector. Whether the zero-vector speech can be understood was not measured.
- At seed 555, MMS-TTS speaking rate 0.8 made clips 14% to 16% longer and rate 1.2 made them 11% to 15% shorter. Across three seeds, the seed alone moved the length by 5.4% and 9.7% for the two sentences.
- On three sentences, Whisper's transcripts of SpeechT5, MMS-TTS, and Bark had 1, 3, and 5 word errors against 20 reference words, all five of Bark's on one sentence. One clip per sentence cannot rank the systems. Scored against the words to be spoken, rather than the prompt's "[laughs]" and "[gasps]", Bark's expressive prompts averaged 0.196 and 0.095 WER against 0.024 for the plain prompt (two seeds each, which differ widely).
- In the seeded pairs compared (on output files the repository does not keep), all three TTS models repeated byte for byte. On the CPU, Bark took 5.6 to 8.8 s per second of audio, 9.5 to 18.8 times as long as SpeechT5 and 22.5 to 67.5 times as long as MMS-TTS; Bark was not run on a GPU.

![Mean WER with 95% bootstrap intervals and corpus WER for six recognition systems on 20 MINDS-14 clips; the GPU labels for assignment 13 are inferred, not logged](analysis/figures/asr_models_wer.png)

`analysis/results/tables.md` holds the analysis script's tables. Its device column, like the figure's labels, reads "GPU" for assignment 13, which is inferred, not logged. The paper's numbers come from `paper/make_numbers.py`, which ranks the model tests' differences exactly; for Whisper-small against wav2vec 2.0, it gives Holm p 0.0026, where `tables.md` and `asr_paired_tests.csv` give 0.0035.

## Layout

- `analysis/speech_analysis.py`: recomputes every table and figure in `analysis/results/` and `analysis/figures/` from the logged results and the kept SpeechT5 and MMS-TTS clips (CPU, under a minute, no model downloads).
- `paper/`: the paper's LaTeX source. `paper/make_numbers.py` writes every number and table in it (`numbers.tex` and `table_*.tex`) from the analysis results, the logs, and a few kept clips, except two checks made on output files the repository does not keep, which are typed into it: the counts of byte-identical TTS repeats and the sample identity of the four Bark header pairs. `chapter/chapter.md` is the book chapter.
- `hw13_experiments/exp5_ga19b_asr/`: assignment 13's logged transcripts (wav2vec 2.0 and Whisper tiny, small, and medium; four declared rates), produced by [`kamp_hw13.py`](../ip-adapter-study/hw13_scripts/kamp_hw13.py) (Experiment 5, its Group B) in the IP-Adapter study's folder.
- `hw14_experiments/`: assignment 14's logged results by group (`group_a_asr`, `group_b_structured_tts`, `group_c_bark_cross`), the shared clip manifests and text bank, and 18 example clips (WAV). The other clips and the MINDS-14 and LibriSpeech audio are not in the repository.
- `hw14_scripts/`: the experiment code (`kamp_hw14.py` and its modules), the Colab notebooks that ran it, and per-group checks in `verification_scripts/`. `verify_group_a.py` and `verify_group_c.py` pass on the repository as committed. `verify_group_b.py` passes only when the Exp 5 spectrogram images and the Exp 6 MMS-TTS clips are present, as after a full Group B run; the repository does not keep them.
- `hw14_printouts/`: the console logs of the three April 4 runs.

## Run it

```bash
pip install -r requirements.txt
python analysis/speech_analysis.py
python paper/make_numbers.py
```

To rerun the experiments (a GPU helps):

```bash
pip install -r requirements-experiments.txt
python hw14_scripts/kamp_hw14.py --group group_a_asr --mode full
python hw14_scripts/kamp_hw14.py --group group_c_bark_cross --mode full
python hw14_scripts/kamp_hw14.py --group group_b_structured_tts --mode full
```

The models, MINDS-14, and the CMU ARCTIC x-vectors download at run time. The first run also streams the LibriSpeech passage and caches it as `hw14_experiments/shared_assets/long_audio_cache/long_audio.wav`, which the repository does not keep. `--mode full` writes into `hw14_experiments/` and overwrites the committed logs and clips there; copy the folder first to keep the logged run. `--mode dry_run` runs a small subset into each group's `dry_run/` folder.

The logged runs went in the order A, C, B, so the cross-system comparison (Group C) generated its own SpeechT5 and MMS-TTS clips; its logged SpeechT5 clips were unseeded and cannot be regenerated exactly. In this repository, Group B's SpeechT5 clips (Exp 5) are committed, so Group C reuses them whichever group runs first, and its SpeechT5 rows would differ from the logged ones; it reuses the two matching MMS-TTS clips (hello_dog and banking, from Group B's Exp 6) only when they are present, as after a Group B run in the same copy, and makes the llamas clip itself.

The Colab notebooks in `hw14_scripts/notebooks/` are the ones that ran, and they write their own copies of the scripts before running. The Group B notebooks write an older `hw14_experiment_runner.py`, which swaps SpeechT5's logged frame and mel-bin counts; the committed logs hold them corrected. The Group C notebooks write an earlier version of the scripts and then patch in the repository's x-vector loader. To use the repository's code, run `kamp_hw14.py` directly. The notebooks read the project folder from `PROJECT_DIR`: set that environment variable, or edit its default at the top of each notebook (`/content/drive/MyDrive/generative-ai-studies/asr-tts-generativeaudio-study`). Their saved outputs show the April runs' Drive folder.

## Data and credits

- MINDS-14: D. Gerz et al., "Multilingual and Cross-Lingual Intent Detection from Spoken Data," 2021 (`PolyAI/minds14`), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The logged CSVs include its English reference transcripts.
- LibriSpeech: V. Panayotov et al., ICASSP 2015 (first 60 s of `train.clean.360`, streamed at run time), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Models: `facebook/wav2vec2-base-960h`, `openai/whisper-tiny`, `-small`, and `-medium`, `microsoft/speecht5_asr`, `microsoft/speecht5_tts` with `microsoft/speecht5_hifigan` and a CMU ARCTIC x-vector, `facebook/mms-tts-eng`, and `suno/bark-small`. The example clips were made with these models. By their model cards, `microsoft/speecht5_tts`, `microsoft/speecht5_hifigan`, and `suno/bark-small` are under the MIT License, and `facebook/mms-tts-eng` is under CC BY-NC 4.0; the three MMS-TTS clips are shared under CC BY-NC 4.0 to match.
- The experiments follow chapter 9 of *Hands-On Generative AI with Transformers and Diffusion Models* by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker (O'Reilly). Copyright 2025 Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, 978-1-098-14924-6. The book's helper package, `genaibook`, is used under the Apache License 2.0.
