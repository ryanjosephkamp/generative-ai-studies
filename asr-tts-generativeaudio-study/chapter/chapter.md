# *Lost in transcription*: ASR quirks on banking requests, and TTS controls

*Coursework for CS 6078 Generative AI, Spring 2026 (Assignments 13 and 14); Combined and Revised November 2026.*

Chapter 9 of the course textbook (*Hands-On Generative AI with Transformers and Diffusion Models*, by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, O'Reilly, 2024) turns speech into text and text into speech with Hugging Face models. Two assignments ran the course's speech recognition scripts for that chapter on the same recordings of Australian banking requests from the MINDS-14 data set, so this study puts those runs together and scores every transcript with one text rule. It asks four things: how much the recognizer matters, what happens when a model is told the wrong sampling rate, what chunk length does to a long transcript, and how three text-to-speech (TTS) systems respond to their controls, measured in the audio files and, for some clips, in what Whisper hears.

*Limitations*: The samples are small: 20 clips for the model comparison, 9 for the sampling-rate test, one 60-second passage for long-form recognition, and one clip per TTS setting. Several of the data set's reference transcripts look wrong (its authors transcribed the audio with Google's speech recognizer). SpeechT5's recognition output was cut off at about 69 characters by the course script. Most of assignment 14's models ran on a CPU, so speeds compare only within one device. And no one listened to the audio: every statement about speech rests on transcripts, files, and signal measures, not on anyone's ears.

## The systems

<!-- [[table (pop-out): Table I of the paper, the systems as run: Hub model, how the code called it, device, and assignment.]] -->
<!-- github -->

**Table I.** The systems as run. “13” and “14” are the assignments. Device as run: no script in assignment 14 moves a model to the GPU, and only Transformers' `pipeline()` picks it on its own. Assignment 13's device was not logged (the paper's Section II-F).

<table><thead><tr><th>System</th><th>Hub model</th><th>Call as run</th><th>Device</th></tr></thead><tbody><tr><td>wav2vec 2.0</td><td><code>facebook/wav2vec2-base-960h</code></td><td>13: ASR <code>pipeline()</code>; 14: processor and greedy CTC</td><td>13 GPU; 14 CPU</td></tr><tr><td>Whisper tiny, small, medium</td><td><code>openai/whisper-{tiny,small,medium}</code></td><td><code>generate()</code>, English forced, float16</td><td>GPU (13)</td></tr><tr><td>Whisper-small <code>generate()</code></td><td><code>openai/whisper-small</code></td><td><code>generate()</code>, language detected, float32</td><td>CPU (14)</td></tr><tr><td>Whisper-small <code>pipeline()</code></td><td><code>openai/whisper-small</code></td><td>ASR <code>pipeline()</code>, bare 16 kHz array</td><td>GPU (14)</td></tr><tr><td>Whisper-small long-form</td><td><code>openai/whisper-small</code></td><td><code>pipeline()</code> with chunks, batches, and timestamps</td><td>GPU (14)</td></tr><tr><td>SpeechT5 ASR</td><td><code>microsoft/speecht5_asr</code></td><td><code>generate(max_new_tokens=70)</code></td><td>CPU (14)</td></tr><tr><td>SpeechT5 TTS</td><td><code>microsoft/speecht5_tts, speecht5_hifigan</code></td><td>x-vector or zero vector; 16 kHz</td><td>CPU (14)</td></tr><tr><td>MMS-TTS (VITS)</td><td><code>facebook/mms-tts-eng</code></td><td>seed, <code>speaking_rate</code>; 16 kHz</td><td>CPU (14)</td></tr><tr><td>Bark</td><td><code>suno/bark-small</code></td><td>sampling on; prompt cues or presets; 24 kHz</td><td>CPU (14)</td></tr></tbody></table>

<!-- /github -->

- **Recognition:** wav2vec 2.0 (`facebook/wav2vec2-base-960h`); Whisper tiny, small, and medium; Whisper-small through two interfaces, `generate()` and the speech recognition (ASR) `pipeline()`; and SpeechT5's recognizer.
- **Text to speech:** SpeechT5 with a speaker embedding (an x-vector from the CMU ARCTIC voices) or a zero vector; MMS-TTS for English, a VITS model, with three seeds and three speaking rates; and Bark (`suno/bark-small`) with three prompt styles and two voice presets.
- **Scoring:** word error rate (WER) after lowercasing, deleting apostrophes, and turning other punctuation into spaces. Deleting apostrophes matters here: 3 references write "ID" where Whisper wrote "I'd". The Bark clips and the cross-system clips were transcribed by Whisper-small and scored against the words they were meant to say; the SpeechT5 and MMS-TTS control tests were measured in the audio files only.

## Whisper's word error rate is well below wav2vec 2.0's on these recordings

<!-- [[figure (pop-out): analysis/figures/asr_models_wer.png, mean WER with 95% bootstrap intervals and corpus WER for the six systems on the 20 clips. The GPU labels for assignment 13's systems are inferred, not logged.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/asr_models_wer.dark.svg"><img src="../figures/site/asr_models_wer.light.svg" alt="Horizontal dot plot with six model rows and word error rate from 0 to 1.0 across, each dot on a wide interval bar. The four whisper rows sit furthest left, SpeechT5 ASR furthest right, and wav2vec2-base-960h between them; in the SpeechT5 row the corpus WER cross lies clearly right of the mean WER dot, while elsewhere cross and dot nearly overlap." loading="lazy"></picture>

*Plate 1.* Mean WER with 95% bootstrap intervals (dots and bars) and corpus WER (crosses) on the 20 clips. Labels give each device (13's inferred).

<!-- /github -->

Every Whisper size had a lower mean WER than wav2vec 2.0 (0.407): Whisper-medium 0.172, Whisper-small 0.180, and Whisper-tiny 0.259. Whisper-small was lower than wav2vec 2.0 on 15 of the 20 clips and higher on 1 (Holm-adjusted p 0.0026). These few checkpoints cannot show whether that comes from Whisper's design or its training data.

Medium and small could not be separated: they gave the same score on 17 of the 20 clips. Small was lower than tiny on 10 clips and higher on 2, a tendency that the test does not confirm (Holm p 0.16).

The two ways of calling Whisper-small gave the same score on 18 of 20 clips (the same words on 16), with one clip better each way. The submitted report ranked them and called one faster; the faster one ran on the GPU and the other on the CPU, with different timer windows, so that gap does not measure the interface.

SpeechT5 came last (0.610), but 13 of its 20 transcripts stop at 68 or 69 characters, some mid-word. On the 7 clips it finished, which were shorter on average, it and wav2vec 2.0 could not be separated; every clip longer than 8.12 seconds hit the cap, so its uncapped error rate on long clips is unknown.

**The references.** 7 of the 20 reference transcripts read as faulty, for example "I'm on lock my cardos lost my card so I need the freezer". They hold 61% of the reference words and 86% to 88% of the word errors of Whisper-small, Whisper-medium, and the pipeline (72% of Whisper-tiny's). That's a reading of the text, made with the models' outputs in view, not a check against the audio.

## A wrong sampling rate is a speed change

A model told that an array is 16 kHz audio plays it at 16 kHz. MINDS-14 is 8 kHz audio, so handing it over unconverted plays it at double speed, an octave higher; an array resampled to 24 kHz plays at two-thirds speed, 7.02 semitones lower. Nothing aliases, because every version carries the same 8 kHz recording. The test is about a wrong declaration, not about audio recorded at other rates.

<!-- [[figure (pop-out): analysis/figures/asr_speed_mismatch.png, mean WER against the speed each model heard, on the 9 clips both assignments used, five series.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/asr_speed_mismatch.dark.svg"><img src="../figures/site/asr_speed_mismatch.light.svg" alt="Line chart of five model runs, mean WER up the side and speed ticks from 0.33x to 2x across, each paired with a semitone shift. Every line is lowest at 1x and rises on both sides; the whisper-small lines stay lowest at most speeds, and at 0.33x solid whisper-small and wav2vec2 nearly overlap near the top. Dashed SpeechT5 sits highest where plotted." loading="lazy"></picture>

*Plate 2.* Mean WER against the playback speed heard by the model (log scale), on the same 9 clips. Solid lines: assignment 13; dotted and dashed: assignment 14.

<!-- /github -->

On the 9 clips both assignments used:

- **wav2vec 2.0** got worse on every clip at every wrong speed, in both assignments' runs. Its mean WER went from 0.341 at the true speed to 0.981 at double speed and 0.981 at one-third speed.
- **Whisper-small** rose less in absolute WER: from 0.135 to 0.344 at double speed, with 5 of 9 clips worse and the rest unchanged, which is not a significant change on 9 clips (Holm p 0.25). At one-third speed, it returned "Thank you.", one word, or nothing on every clip (mean 0.976), even on clips short enough to fit its 30-second window.
- **SpeechT5**, capped, went from 0.591 to 1.079 at double speed.

Which model "suffers least" depends on the measure. In absolute WER, Whisper rose least at double speed; as a ratio to its own starting point, SpeechT5 did, likely in part because it started high (0.591) and its output is capped. The faster and slower speeds tested are not matched in size, so they cannot show whether too fast is worse than too slow.

## Long-form Whisper looped at one chunk length

<!-- [[table (pop-out): Table IV of the paper, the six long-form runs: chunk length, batch size, segments, words, similarity to the 5-second transcript, the repeated-phrase count, and time.]] -->
<!-- github -->

**Table IV.** Whisper-small's long-form pipeline on one 60 s LibriSpeech passage: segments, words, similarity to the 5 s, batch-8 transcript, count of “the president of the United States”, and time on the GPU. One run per setting.

<table><thead><tr><th>Chunk, s</th><th>Batch</th><th>Segm.</th><th>Words</th><th>Similarity</th><th>“President”</th><th>Time, s</th></tr></thead><tbody><tr><td>5</td><td>8</td><td>6</td><td>151</td><td>1.000</td><td>1</td><td>13.5</td></tr><tr><td>5</td><td>4</td><td>6</td><td>151</td><td>1.000</td><td>1</td><td>14.1</td></tr><tr><td>10</td><td>4</td><td>7</td><td>150</td><td>0.993</td><td>1</td><td>3.8</td></tr><tr><td>10</td><td>8</td><td>7</td><td>150</td><td>0.993</td><td>1</td><td>3.0</td></tr><tr><td>15</td><td>4</td><td>17</td><td>498</td><td>0.289</td><td>56</td><td>12.4</td></tr><tr><td>15</td><td>8</td><td>17</td><td>498</td><td>0.289</td><td>56</td><td>14.3</td></tr></tbody></table>

<!-- /github -->

Whisper's long-form pipeline cuts audio into chunks. On one 60-second LibriSpeech passage, 5- and 10-second chunks gave nearly the same transcript (similarity 0.993), and batch size never changed the text. With 15-second chunks, the transcript repeats "the president of the United States" 55 times in a row and runs to 498 words, with timestamps up to 64.76 seconds on 60 seconds of audio. Nothing raised an error; the library printed only its general warning that this chunking is experimental, for every chunk length.

Agreement is not accuracy: the 5- and 10-second transcripts both lack a clause that the 15-second one has before its loop, and none was checked against the passage's text. One passage cannot pick a chunk length; it shows that a setting can fail quietly, so a long transcript needs a look before it is trusted.

## SpeechT5 with a zero speaker vector: lower RMS, flatter spectrum, fewer frames with a pitch

<!-- [[figure (pop-out): analysis/figures/speecht5_speaker_spectrograms.png, "Hello, my dog is cute." with the x-vector and with a zero vector, time on the x axis.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/speecht5_speaker_spectrograms.dark.webp"><img src="../figures/site/speecht5_speaker_spectrograms.light.webp" alt="Two stacked spectrograms, frequency up to 4000 Hz against time, bright yellow and orange on purple and black. The top one shows crisp, evenly spaced harmonic stripes in the low band, with dark gaps between sounds, and runs nearly to 1.2 s; the bottom one stops just past 1.0 s, its energy smeared into blotches with few clear stripes." loading="lazy"></picture>

*Plate 3.* Spectrograms of SpeechT5's hello_dog clip with the x-vector (top) and with a zero vector (bottom), up to 4 kHz, on the same time axis.

<!-- /github -->

<!-- [[audio: the six SpeechT5 clips in hw14_experiments/group_b_structured_tts/exp5_speecht5_tts/, x-vector beside zero vector for each sentence.]] -->
<!-- github -->

*Plate 4, live:* [Two voices, one proof](https://ryanjosephkamp.github.io/generative-ai-studies/asr-tts-generativeaudio-study/#plate-4), a live plate on the book's site.

<!-- /github -->

With the x-vector, each clip ran 22% to 35% longer than with a zero vector and had 2.3 to 2.9 times the RMS. By eye in the spectrogram of "Hello, my dog is cute.", the x-vector clip shows the stacked harmonic lines of voiced speech and the zero-vector clip shows the formant bands without them. The measures agree: the zero-vector clips have a flatter spectrum (higher spectral flatness), and a pitch tracker finds a pitch in 0% to 43% of their frames against 78% to 95% with the x-vector. The tracker may be a weak check on these voices, though: it finds a pitch in only 20% of an MMS-TTS clip that Whisper transcribed with one error. Whether the zero-vector speech can be understood was not measured.

## MMS-TTS: rate and seed both change length

<!-- [[figure (pop-out): analysis/figures/mms_speaking_rate.png, duration against speaking rate for two sentences, with the line exact inverse scaling would give.]] -->
<!-- github -->

<picture><source media="(prefers-color-scheme: dark)" srcset="../figures/site/mms_speaking_rate.dark.svg"><img src="../figures/site/mms_speaking_rate.light.svg" alt="Line chart of duration in seconds against speaking rate at 0.8, 1.0, and 1.2. The highlighted banking request line runs well above the gray dog sentence line; both fall gently, and each is flatter than its dotted reference, meeting it at 1.0, below it at 0.8, and above it at 1.2." loading="lazy"></picture>

*Plate 5.* MMS-TTS clip duration against speaking rate (seed 555, one clip per point). Dotted: the duration at rate 1.0 divided by the rate.

<!-- /github -->

At seed 555, a speaking rate of 0.8 made clips 14% to 16% longer and 1.2 made them 11% to 15% shorter, less than exact inverse scaling (25% and 17%). The seed alone moved the length by 5.4% for one sentence and 9.7% for the other, between the shortest and longest of three clips, and the rate test ran one clip per rate at one seed, so how the rate effect varies across seeds is unknown.

## Bark: stage directions were scored as words

<!-- [[audio: hw14_experiments/group_c_bark_cross/exp7_bark/7a_prompt_styles/ga20h_exp7a_strong_expr_seed42.wav, the prompt with "[laughs]" and "[gasps]". Whether Bark laughed or gasped was never checked; listeners can judge.]] -->
<!-- github -->

*Plate 6, live:* [Stage directions, scored as words](https://ryanjosephkamp.github.io/generative-ai-studies/asr-tts-generativeaudio-study/#plate-6), a live plate on the book's site.

<!-- /github -->

The submitted report scored Bark's expressive prompts against the prompt as written, so "[laughs]" and "[gasps]" counted as words Bark should have said. Scored against the words to be spoken, the plain prompt averaged 0.024 over two seeds, the prompt with "uh" and "[laughs]" 0.196 (not 0.229), and the prompt with "[laughs]" and "[gasps]" 0.095 (not 0.174). Some of what remains may be Whisper's rather than Bark's: one clip came back without its "uh" and a repeated "and", and a transcript alone cannot tell which of the two left them out. Two seeds per style, which differ widely, cannot rank the styles. On "Hello, my dog is cute.", 5 of 6 preset and no-preset clips came back exact; one came back as "Hello, my God, this queue."

**The export header.** The course scripts save Bark's 24 kHz audio with a 16 kHz header. The samples are the same, so the file plays at two-thirds speed, 7.02 semitones lower. Whisper did worse on 2 of 4 such clips, better on 1, and the same on 1: no clear effect on recognition, and no one listened.

<!-- [[audio: the plain-prompt pair in hw14_experiments/group_c_bark_cross/exp7_bark/7c_export_audit/, the same samples with a 24 kHz and a 16 kHz header.]] -->
<!-- github -->

*Plate 7, live:* [Same samples, two headers](https://ryanjosephkamp.github.io/generative-ai-studies/asr-tts-generativeaudio-study/#plate-7), a live plate on the book's site.

<!-- /github -->

## Three systems on three sentences

<!-- [[table (pop-out): Table VIII of the paper, each system's clip of each sentence, its length, time, WER, and what Whisper heard.]] -->
<!-- github -->

**Table VIII.** The three TTS systems on the three sentences, one clip each, on the CPU, transcribed by Whisper-small. Bark's hello_dog clip is the preset-test clip; the SpeechT5 clips are unseeded and were made by the older code.

<table><thead><tr><th>System</th><th>Text</th><th>Dur., s</th><th>Time, s</th><th>WER</th><th>Heard (errors only)</th></tr></thead><tbody><tr><td>SpeechT5</td><td>hello_dog</td><td>1.248</td><td>0.71</td><td>0.000</td><td></td></tr><tr><td><span>SpeechT5</span></td><td>llamas</td><td>1.536</td><td>0.84</td><td>0.200</td><td>“There are Lamas all around.”</td></tr><tr><td><span>SpeechT5</span></td><td>banking</td><td>3.136</td><td>1.47</td><td>0.000</td><td></td></tr><tr><td>MMS-TTS</td><td>hello_dog</td><td>2.080</td><td>0.45</td><td>0.200</td><td>“Tella my dog is cute.”</td></tr><tr><td><span>MMS-TTS</span></td><td>llamas</td><td>2.736</td><td>0.43</td><td>0.400</td><td>“There are little emiss all around.”</td></tr><tr><td><span>MMS-TTS</span></td><td>banking</td><td>4.064</td><td>0.57</td><td>0.000</td><td></td></tr><tr><td>Bark</td><td>hello_dog</td><td>4.640</td><td>35.24</td><td>0.000</td><td></td></tr><tr><td><span>Bark</span></td><td>llamas</td><td>2.000</td><td>17.61</td><td>1.000</td><td>“Error, I'm sorry.”</td></tr><tr><td><span>Bark</span></td><td>banking</td><td>4.760</td><td>35.25</td><td>0.000</td><td></td></tr></tbody></table>

<!-- /github -->

<!-- [[audio: the eight clips in hw14_experiments/group_c_bark_cross/exp8_cross_tts/ and Bark's hello_dog clip in hw14_experiments/group_c_bark_cross/exp7_bark/7b_voice_conditions/, one row per sentence. Mark the three MMS-TTS clips as in this study's repository, shared under CC BY-NC 4.0 to match the model's license.]] -->
<!-- github -->

*Plate 8, live:* [One sentence, three voices](https://ryanjosephkamp.github.io/generative-ai-studies/asr-tts-generativeaudio-study/#plate-8), a live plate on the book's site.

<!-- /github -->

Against 20 reference words, Whisper's transcripts had 1 word error for SpeechT5 ("Lamas"), 3 for MMS-TTS, and 5 for Bark, all 5 on one clip: "There are llamas all around." came back as "Error, I'm sorry." One clip per sentence cannot rank the systems, and round-trip WER is what Whisper transcribed, not how natural the voice sounds.

In the seeded pairs compared (original output files the repository doesn't keep), all three models repeated byte for byte; the submitted report said Bark could not. On the CPU, Bark took 5.6 to 8.8 seconds per second of audio, against 0.47 to 0.59 for SpeechT5 and 0.13 to 0.25 for MMS-TTS, and its time followed the length of its output. Bark was not run on a GPU here.

## What this study does not show

- A ranking of TTS systems, a naturalness or audio-quality score, or anything about how the clips sound.
- SpeechT5's recognition without the cap, or a general chunk length for Whisper.
- Whether "too fast" hurts more than "too slow", or anything about audio recorded at 24 or 48 kHz.
- A cleanup of Whisper's special tokens: the test meant for it decoded no such tokens, so it compared identical texts.
- Speed comparisons across devices.

## Data and credits

The recognition clips come from MINDS-14 (Gerz et al., 2021; `PolyAI/minds14`) and the long-form passage from LibriSpeech (Panayotov et al., 2015), both under CC BY 4.0. The audio clips are outputs of the models named above; the three MMS-TTS clips are in this study's repository, shared under CC BY-NC 4.0 to match the license of the `facebook/mms-tts-eng` model that made them. SpeechT5 (`microsoft/speecht5_tts`, with its vocoder `microsoft/speecht5_hifigan`) and Bark (`suno/bark-small`) are under the MIT License.
