"""Tables and figures for the speech study, computed from the logged results of assignments 13 and 14.

Reads the logged transcripts and measurements in `hw13_experiments/` (assignment 13's speech recognition
runs) and `hw14_experiments/` (assignment 14's recognition and synthesis runs), scores every recognition
transcript with one text rule, and writes:

- `analysis/results/*.csv`: the tables, one row per system and condition, plus per-clip scores;
- `analysis/results/tables.md`: the same tables as Markdown;
- `analysis/figures/*.png`: the recognition comparison, the speed-mismatch curve, the SpeechT5 speaker
  spectrograms, and the MMS-TTS speaking-rate plot.

No model is loaded; it runs on a CPU in under a minute (most of it pYIN pitch tracking).

Text rule for every WER and CER computed here: lowercase, delete apostrophes ("I'd" becomes "id", which
matches the MINDS-14 references that write "ID"), turn every other character that is not a letter or digit
into a space ("tic-tac-toe" becomes "tic tac toe"), and collapse spaces. On the recognition transcripts this
gives the same scores as assignment 13's rule (delete all punctuation); on the synthesis round trips it gives
the same scores as assignment 14's rule (punctuation to spaces) except where an apostrophe appears. The
logged `wer` and `cer` columns in `hw14_experiments/` use assignment 14's rule, which the per-clip table
keeps beside the study's.

Usage: python analysis/speech_analysis.py [--repo PATH]
"""
from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import jiwer

SEVEN_FAULTY_REFERENCES = [574, 223, 89, 95, 604, 558, 114]
TEXTS = {
    "hello_dog": "Hello, my dog is cute.",
    "llamas": "There are llamas all around.",
    "banking_request": "I need to transfer money from savings to checking today.",
}


# ---------------------------------------------------------------- text rules and scores
def norm(text: object) -> str:
    """The study's rule: lowercase, delete apostrophes, other non-alphanumerics to spaces, collapse spaces."""
    t = str(text if isinstance(text, str) else "").lower().replace("\u2019", "'").replace("'", "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", t)).strip()


def norm_code(text: object) -> str:
    """Assignment 14's logged rule: lowercase, non-alphanumerics to spaces, collapse spaces."""
    t = str(text if isinstance(text, str) else "").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", t)).strip()


def score(ref: str, hyp: str, rule=norm) -> dict:
    r, h = rule(ref), rule(hyp)
    n_w, n_c = len(r.split()), len(r)
    if not h:
        return dict(wer=1.0, cer=1.0, word_errors=n_w, ref_words=n_w, char_errors=n_c, ref_chars=n_c)
    w = jiwer.process_words(r, h)
    c = jiwer.process_characters(r, h)
    we = w.substitutions + w.deletions + w.insertions
    ce = c.substitutions + c.deletions + c.insertions
    return dict(wer=we / n_w, cer=ce / n_c, word_errors=we, ref_words=n_w, char_errors=ce, ref_chars=n_c)


def strip_cues(text: str, drop_uh: bool = False) -> str:
    """Remove bracketed stage directions such as "[laughs]" (and optionally the filler "uh")."""
    t = re.sub(r"\[[^\]]*\]", " ", text)
    if drop_uh:
        t = re.sub(r"\buh\b", " ", t, flags=re.I)
    return t


_rng = np.random.default_rng(20261112)


def boot_ci(x, n: int = 10000) -> tuple[float, float]:
    """Percentile bootstrap 95% interval of the mean (rough for 9 or 10 clips)."""
    x = np.asarray(x, float)
    m = x[_rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(lo), float(hi)


def paired(a, b) -> dict:
    """Counts of a < b, a > b, ties; mean difference; exact Wilcoxon signed-rank p on the nonzero differences."""
    d = np.asarray(a, float) - np.asarray(b, float)
    nz = d[d != 0]
    p = float(stats.wilcoxon(nz, method="exact").pvalue) if len(nz) else 1.0
    return dict(a_lower=int((d < 0).sum()), a_higher=int((d > 0).sum()), tied=int((d == 0).sum()),
                mean_difference=float(d.mean()), p_exact=p, n_nonzero=int(len(nz)))


def holm(p: pd.Series) -> pd.Series:
    order = np.argsort(p.values)
    m, run, out = len(p), 0.0, np.empty(len(p))
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p.values[i]))
        out[i] = run
    return pd.Series(out, index=p.index)


# ---------------------------------------------------------------- recognition
def load_recognition(repo: Path) -> pd.DataFrame:
    """One row per logged transcript, with both rules' scores."""
    a13 = pd.read_csv(repo / "hw13_experiments/exp5_ga19b_asr/exp5_ga19b_asr.csv", keep_default_na=False)
    e2 = pd.read_csv(repo / "hw14_experiments/group_a_asr/exp2_shortform_asr/exp2_shortform_asr.csv", keep_default_na=False)
    e3 = pd.read_csv(repo / "hw14_experiments/group_a_asr/exp3_asr_sensitivity/exp3_asr_sensitivity.csv", keep_default_na=False)
    ref = dict(zip(e2.sample_index, e2.reference_text_raw))
    ref.update({k: v for k, v in zip(a13.sample_index, a13.ground_truth_transcription) if k not in ref})
    dur = dict(zip(e2.sample_index, e2.audio_duration_sec))
    dur.update({k: v for k, v in zip(a13.sample_index, a13.audio_duration_sec) if k not in dur})

    names13 = {"facebook/wav2vec2-base-960h": ("wav2vec2-base-960h", "CTC (pipeline)"),
               "openai/whisper-tiny": ("whisper-tiny", "generate()"),
               "openai/whisper-small": ("whisper-small", "generate()"),
               "openai/whisper-medium": ("whisper-medium", "generate()")}
    names14 = {"ga20a_whisper_pipeline": ("whisper-small", "pipeline()", "GPU"),
               "ga20b_wav2vec2_ctc": ("wav2vec2-base-960h", "CTC (processor)", "CPU"),
               "ga20c_whisper_direct": ("whisper-small", "generate()", "CPU"),
               "ga20e_speecht5_asr": ("speecht5_asr (capped)", "generate(max_new_tokens=70)", "CPU")}
    rows = []
    for r in a13.itertuples():
        model, path = names13[r.model_name]
        rows.append(dict(source="assignment 13", experiment="5A" if r.sub_experiment == "5a" else "5B", model=model,
                         path=path, device="GPU", array_rate=int(r.sampling_rate), sample_index=int(r.sample_index),
                         hypothesis=r.predicted_transcription, logged_wer=float(r.wer)))
    for r in e2.itertuples():
        model, path, dev = names14[r.workflow_name]
        rows.append(dict(source="assignment 14", experiment="Exp 2", model=model, path=path, device=dev,
                         array_rate=16000, sample_index=int(r.sample_index), hypothesis=r.predicted_text_raw,
                         logged_wer=float(r.wer)))
    for r in e3[e3.sub_experiment == "3A"].itertuples():
        model, path, dev = names14[r.workflow_name]
        rows.append(dict(source="assignment 14", experiment="Exp 3A", model=model, path=path, device=dev,
                         array_rate=int(float(r.resampling_rate)), sample_index=int(r.sample_index),
                         hypothesis=r.predicted_text_raw, logged_wer=float(r.clean_wer)))
    d = pd.DataFrame(rows)
    d["system"] = d.model + " " + d.path
    d["reference"] = d.sample_index.map(ref)
    d["duration_sec"] = d.sample_index.map(dur)
    d["speed"] = 16000 / d.array_rate
    d["semitones"] = 12 * np.log2(16000 / d.array_rate)
    s = pd.DataFrame([score(a, b) for a, b in zip(d.reference, d.hypothesis)], index=d.index)
    sc = pd.DataFrame([score(a, b, norm_code) for a, b in zip(d.reference, d.hypothesis)], index=d.index)
    d = pd.concat([d, s, sc[["wer", "cer"]].add_suffix("_code_rule")], axis=1)
    d["output_chars"] = d.hypothesis.str.strip().str.len()
    return d


def summarize(g: pd.DataFrame) -> dict:
    lo, hi = boot_ci(g.wer)
    return dict(clips=len(g), ref_words=int(g.ref_words.sum()), mean_wer=g.wer.mean(), sd_wer=g.wer.std(ddof=1),
                ci_low=lo, ci_high=hi, median_wer=g.wer.median(), corpus_wer=g.word_errors.sum() / g.ref_words.sum(),
                mean_cer=g.cer.mean(), corpus_cer=g.char_errors.sum() / g.ref_chars.sum(),
                clips_at_zero=int((g.wer == 0).sum()), mean_wer_code_rule=g.wer_code_rule.mean())


MODEL_ROWS = [  # (label, source, experiment, model, path)
    ("wav2vec2-base-960h, CTC", "assignment 13", "5A", "wav2vec2-base-960h", "CTC (pipeline)"),
    ("whisper-tiny, generate()", "assignment 13", "5A", "whisper-tiny", "generate()"),
    ("whisper-small, generate()", "assignment 13", "5A", "whisper-small", "generate()"),
    ("whisper-medium, generate()", "assignment 13", "5A", "whisper-medium", "generate()"),
    ("whisper-small, pipeline()", "assignment 14", "Exp 2", "whisper-small", "pipeline()"),
    ("SpeechT5 ASR, capped at 70 tokens", "assignment 14", "Exp 2", "speecht5_asr (capped)", "generate(max_new_tokens=70)"),
]


def model_tables(d: pd.DataFrame):
    shared20 = sorted(set(d[d.experiment == "5A"].sample_index) & set(d[d.experiment == "Exp 2"].sample_index))
    rows, per = [], {}
    for label, src, exp, model, path in MODEL_ROWS:
        g = d[(d.source == src) & (d.experiment == exp) & (d.model == model) & (d.path == path)
              & d.sample_index.isin(shared20)].sort_values("sample_index")
        per[label] = g.set_index("sample_index")
        dev = g.device.iloc[0]
        rows.append(dict(clip_set="20 shared", system=label, source=src, device=dev, **summarize(g),
                         outputs_at_cap=int((g.output_chars >= 68).sum()) if "SpeechT5" in label else ""))
    # assignment 14's four workflows on its own 24 clips
    for wf_model, wf_path, label in [("whisper-small", "generate()", "whisper-small, generate()"),
                                     ("whisper-small", "pipeline()", "whisper-small, pipeline()"),
                                     ("wav2vec2-base-960h", "CTC (processor)", "wav2vec2-base-960h, CTC"),
                                     ("speecht5_asr (capped)", "generate(max_new_tokens=70)", "SpeechT5 ASR, capped at 70 tokens")]:
        g = d[(d.experiment == "Exp 2") & (d.model == wf_model) & (d.path == wf_path)]
        rows.append(dict(clip_set="assignment 14's 24", system=label, source="assignment 14", device=g.device.iloc[0],
                         **summarize(g), outputs_at_cap=int((g.output_chars >= 68).sum()) if "SpeechT5" in label else ""))
    table = pd.DataFrame(rows)

    # agreement between the two studies' runs of the same model on the 20 shared clips
    agree = []
    for model, p13, p14 in [("wav2vec2-base-960h", "CTC (pipeline)", "CTC (processor)"),
                            ("whisper-small", "generate()", "generate()")]:
        a = d[(d.experiment == "5A") & (d.model == model) & (d.path == p13)].set_index("sample_index").hypothesis
        b = d[(d.experiment == "Exp 2") & (d.model == model) & (d.path == p14)].set_index("sample_index").hypothesis
        same = sum(norm(a[c]) == norm(b[c]) for c in shared20)
        agree.append(dict(model=model, assignment_13=p13 + ", GPU", assignment_14=p14 + ", CPU", clips=len(shared20),
                          same_text=same))
    agree = pd.DataFrame(agree)

    tests = []
    for a_lab, b_lab in [("whisper-medium, generate()", "whisper-small, generate()"),
                         ("whisper-small, generate()", "whisper-tiny, generate()"),
                         ("whisper-tiny, generate()", "wav2vec2-base-960h, CTC"),
                         ("whisper-small, generate()", "wav2vec2-base-960h, CTC"),
                         ("whisper-small, pipeline()", "whisper-small, generate()"),
                         ("wav2vec2-base-960h, CTC", "SpeechT5 ASR, capped at 70 tokens")]:
        tests.append(dict(family="models, 20 shared clips", a=a_lab, b=b_lab,
                          **paired(per[a_lab].wer.loc[shared20], per[b_lab].wer.loc[shared20])))
    # SpeechT5 against wav2vec 2.0 on the clips where SpeechT5's output stayed under the cap
    st = per["SpeechT5 ASR, capped at 70 tokens"]
    free = [c for c in shared20 if st.output_chars.loc[c] < 68]
    tests.append(dict(family="SpeechT5 uncapped subset (not in the Holm family)", a="wav2vec2-base-960h, CTC",
                      b="SpeechT5 ASR, capped at 70 tokens",
                      **paired(per["wav2vec2-base-960h, CTC"].wer.loc[free], st.wer.loc[free])))
    tests = pd.DataFrame(tests)
    fam = tests.family == "models, 20 shared clips"
    tests.loc[fam, "p_holm"] = holm(tests.loc[fam, "p_exact"]).values

    # how much of the error sits on the seven faulty-looking references
    refs = []
    for label, g in per.items():
        g = g.loc[shared20]
        on7 = g.index.isin(SEVEN_FAULTY_REFERENCES)
        refs.append(dict(system=label, word_errors=int(g.word_errors.sum()), on_seven=int(g.word_errors[on7].sum()),
                         share_on_seven=g.word_errors[on7].sum() / g.word_errors.sum(),
                         mean_wer_other_13=g.wer[~on7].mean()))
    g0 = per["whisper-small, generate()"].loc[shared20]
    base = dict(ref_words_on_seven=int(g0.ref_words[g0.index.isin(SEVEN_FAULTY_REFERENCES)].sum()),
                ref_words=int(g0.ref_words.sum()),
                audio_on_seven=float(g0.duration_sec[g0.index.isin(SEVEN_FAULTY_REFERENCES)].sum()),
                audio=float(g0.duration_sec.sum()), uncapped_clips=free,
                uncapped_mean_duration=float(g0.duration_sec.loc[free].mean()),
                capped_mean_duration=float(g0.duration_sec.drop(index=free).mean()))
    return table, agree, tests, pd.DataFrame(refs), base, shared20


SPEED_ROWS = [  # (series label, source, experiment, model, path)
    ("wav2vec2-base-960h (assignment 13)", "assignment 13", "5B", "wav2vec2-base-960h", "CTC (pipeline)"),
    ("wav2vec2-base-960h (assignment 14)", "assignment 14", "Exp 3A", "wav2vec2-base-960h", "CTC (processor)"),
    ("whisper-small generate() (assignment 13)", "assignment 13", "5B", "whisper-small", "generate()"),
    ("whisper-small pipeline() (assignment 14)", "assignment 14", "Exp 3A", "whisper-small", "pipeline()"),
    ("SpeechT5 ASR, capped (assignment 14)", "assignment 14", "Exp 3A", "speecht5_asr (capped)", "generate(max_new_tokens=70)"),
]


def speed_tables(d: pd.DataFrame):
    c13 = set(d[d.experiment == "5B"].sample_index)
    c14 = set(d[d.experiment == "Exp 3A"].sample_index)
    shared9 = sorted(c13 & c14)
    rows, tests = [], []
    for label, src, exp, model, path in SPEED_ROWS:
        g = d[(d.source == src) & (d.experiment == exp) & (d.model == model) & (d.path == path) & d.sample_index.isin(shared9)]
        base = g[g.array_rate == 16000].set_index("sample_index").wer.loc[shared9]
        for rate, h in g.groupby("array_rate"):
            h = h.set_index("sample_index").loc[shared9]
            over30 = int(((h.duration_sec * rate / 16000) > 30).sum())
            row = dict(series=label, model=model, path=path, source=src, device=h.device.iloc[0], array_rate=rate,
                       speed=16000 / rate, semitones=12 * np.log2(16000 / rate), **summarize(h.reset_index()),
                       clips_over_30s_as_heard=over30)
            if rate != 16000:
                t = paired(h.wer, base)
                row.update(worse_than_1x=t["a_higher"], better_than_1x=t["a_lower"], same_as_1x=t["tied"])
                tests.append(dict(family="speeds, 9 shared clips", a=f"{label} at {16000 / rate:.3g}x", b=f"{label} at 1x", **t))
            rows.append(row)
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests.p_exact).values
    rows = pd.DataFrame(rows)
    for c in ["worse_than_1x", "better_than_1x", "same_as_1x"]:
        rows[c] = rows[c].astype("Int64")
    # do the two studies' runs agree where they overlap (same model, same rate, same clips)?
    agree = []
    for model, p13, p14 in [("wav2vec2-base-960h", "CTC (pipeline)", "CTC (processor)"),
                            ("whisper-small", "generate()", "pipeline()")]:
        for rate in (8000, 16000):
            a = d[(d.experiment == "5B") & (d.model == model) & (d.path == p13) & (d.array_rate == rate)].set_index("sample_index").hypothesis
            b = d[(d.experiment == "Exp 3A") & (d.model == model) & (d.path == p14) & (d.array_rate == rate)].set_index("sample_index").hypothesis
            agree.append(dict(model=model, rate=rate, assignment_13=p13, assignment_14=p14, clips=len(shared9),
                              same_text=sum(norm(a[c]) == norm(b[c]) for c in shared9)))
    return rows, tests, pd.DataFrame(agree), shared9


# ---------------------------------------------------------------- synthesis
def tts_tables(repo: Path):
    ex = repo / "hw14_experiments"
    e4 = pd.read_csv(ex / "group_a_asr/exp4_longform_whisper/exp4_longform_whisper.csv", keep_default_na=False)
    e5 = pd.read_csv(ex / "group_b_structured_tts/exp5_speecht5_tts/exp5_speecht5_tts.csv", keep_default_na=False)
    e6 = pd.read_csv(ex / "group_b_structured_tts/exp6_mms_tts/exp6_mms_tts.csv", keep_default_na=False)
    e7 = pd.read_csv(ex / "group_c_bark_cross/exp7_bark/exp7_bark.csv", keep_default_na=False)
    e8 = pd.read_csv(ex / "group_c_bark_cross/exp8_cross_tts/exp8_cross_tts.csv", keep_default_na=False)
    out = {}

    longform = e4[["chunk_length_s", "batch_size", "num_segments", "total_words", "total_characters",
                   "transcript_similarity_to_baseline", "inference_time_sec"]].copy()
    longform["president_of_the_united_states"] = e4.transcript_text.str.lower().str.count("president of the united states")
    out["longform"] = longform

    # Exp 5: SpeechT5 writes 256 samples per spectrogram frame at 16 kHz, so duration = frames x 256 / 16000
    t5 = pd.DataFrame(dict(text=e5.text_tag, condition=e5.speaker_condition, frames=e5.spectrogram_frames.astype(int),
                           mel_bins=e5.spectrogram_bins.astype(int), duration_sec=e5.waveform_duration_sec.astype(float),
                           frames_x256_over_16000=e5.spectrogram_frames.astype(int) * 256 / 16000,
                           rms=e5.waveform_rms.astype(float), time_sec=e5.generation_time_sec.astype(float)))
    t5["time_per_audio_sec"] = t5.time_sec / t5.duration_sec
    voicing = []
    for r in e5.itertuples():
        voicing.append(pitch_stats(repo / r.waveform_path))
    t5 = pd.concat([t5, pd.DataFrame(voicing)], axis=1)
    mms_ref = e8[(e8.system_id == "mms_tts") & (e8.text_tag == "hello_dog")].output_path.iloc[0]
    out["exp5_reference_mms"] = pd.DataFrame([dict(clip=mms_ref, **pitch_stats(repo / mms_ref))])
    out["exp5"] = t5

    t6 = pd.DataFrame(dict(sub=e6.sub_experiment.str.upper(), text=e6.text_tag, seed=e6.seed, rate=e6.speaking_rate.astype(float),
                           samples=e6.waveform_num_samples.astype(int), duration_sec=e6.waveform_duration_sec.astype(float),
                           rms=e6.waveform_rms.astype(float), time_sec=e6.generation_time_sec.astype(float)))
    t6["time_per_audio_sec"] = t6.time_sec / t6.duration_sec
    out["exp6"] = t6
    seeds = []
    for text, g in t6[t6["sub"] == "6A"].groupby("text"):
        seeds.append(dict(text=text, seeds=len(g), duration_range=g.duration_sec.max() / g.duration_sec.min() - 1,
                          duration_cv=g.duration_sec.std(ddof=1) / g.duration_sec.mean(),
                          rms_range=g.rms.max() / g.rms.min() - 1, rms_cv=g.rms.std(ddof=1) / g.rms.mean()))
    rates = []
    for text, g in t6[t6["sub"] == "6B"].groupby("text"):
        g = g.set_index("rate")
        rates.append(dict(text=text, ratio_0p8=g.duration_sec[0.8] / g.duration_sec[1.0],
                          ratio_1p2=g.duration_sec[1.2] / g.duration_sec[1.0]))
    out["exp6_seeds"], out["exp6_rates"] = pd.DataFrame(seeds), pd.DataFrame(rates)

    t7 = e7.copy()
    sw = [score(strip_cues(a), b) for a, b in zip(t7.input_text, t7.round_trip_transcription)]
    sw_uh = [score(strip_cues(a, True), b) for a, b in zip(t7.input_text, t7.round_trip_transcription)]
    t7 = pd.DataFrame(dict(sub=t7.sub_experiment, prompt=t7.prompt_mode, voice=t7.voice_condition, seed=t7.seed.astype(int),
                           header_rate=t7.saved_sample_rate.astype(int), save_mode=t7.save_rate_mode,
                           duration_sec=t7.waveform_duration_sec.astype(float),
                           time_sec=pd.to_numeric(t7.generation_time_sec, errors="coerce"),
                           heard=t7.round_trip_transcription.str.strip(), wer_logged=t7.round_trip_wer.astype(float),
                           wer_all_prompt_words=[score(a, b)["wer"] for a, b in zip(t7.input_text, t7.round_trip_transcription)],
                           wer_spoken_words=[x["wer"] for x in sw], wer_spoken_words_no_uh=[x["wer"] for x in sw_uh],
                           spoken_words=[x["ref_words"] for x in sw]))
    t7["time_per_audio_sec"] = t7.time_sec / t7.duration_sec
    out["exp7"] = t7[t7["sub"] != "7C"].reset_index(drop=True)
    styles = out["exp7"][out["exp7"]["sub"] == "7A"].groupby("prompt")[["wer_logged", "wer_spoken_words", "wer_spoken_words_no_uh"]].mean()
    out["exp7_styles"] = styles.reset_index()
    c = t7[t7["sub"] == "7C"].copy()
    c["clip"] = np.where(c.prompt != "", c.prompt, c.voice)
    pairs = c.pivot(index="clip", columns="header_rate", values=["duration_sec", "wer_logged", "wer_spoken_words", "heard"])
    pairs.columns = [f"{a}_{b}hz" for a, b in pairs.columns]
    out["exp7c_pairs"] = pairs.reset_index()

    t8 = pd.DataFrame(dict(system=e8.system_id, text=e8.text_tag, duration_sec=e8.waveform_duration_sec.astype(float),
                           time_sec=e8.generation_time_sec.astype(float), heard=e8.round_trip_transcription.str.strip(),
                           wer_logged=e8.round_trip_wer.astype(float), reused_from=e8.reused_from_experiment))
    s8 = pd.DataFrame([score(TEXTS[t], h) for t, h in zip(t8.text, t8.heard)])
    t8 = pd.concat([t8, s8[["wer", "cer", "word_errors", "ref_words"]]], axis=1)
    t8["time_per_audio_sec"] = t8.time_sec / t8.duration_sec
    out["exp8"] = t8

    # time per second of audio, every synthesis clip (all ran on the CPU)
    timing = pd.concat([
        pd.DataFrame(dict(system="SpeechT5", experiment="Exp 5", tpas=t5.time_per_audio_sec)),
        pd.DataFrame(dict(system="MMS-TTS", experiment="Exp 6", tpas=t6.time_per_audio_sec)),
        pd.DataFrame(dict(system="Bark", experiment="Exp 7A/7B", tpas=out["exp7"].time_per_audio_sec)),
        pd.DataFrame(dict(system=t8.system.map({"speecht5": "SpeechT5", "mms_tts": "MMS-TTS", "bark_preset": "Bark"}),
                          experiment="Exp 8", tpas=t8.time_per_audio_sec))[t8.reused_from == ""],
    ])
    tim = timing.groupby("system").tpas.agg(["count", "min", "max", "median"]).reset_index()
    t = tim.set_index("system")
    for other in ["SpeechT5", "MMS-TTS"]:
        tim.loc[tim.system == other, "bark_ratio_low"] = t.loc["Bark", "min"] / t.loc[other, "max"]
        tim.loc[tim.system == other, "bark_ratio_high"] = t.loc["Bark", "max"] / t.loc[other, "min"]
    out["tts_timing"] = tim
    native = out["exp7"]
    X = np.column_stack([native.duration_sec, (native.voice.str.startswith("preset")).astype(float)])
    coef = np.linalg.lstsq(X, native.time_sec.values, rcond=None)[0]
    pred = X @ coef
    r2 = 1 - ((native.time_sec - pred) ** 2).sum() / ((native.time_sec - native.time_sec.mean()) ** 2).sum()
    out["bark_time_fit"] = pd.DataFrame([dict(clips=len(native), sec_per_audio_sec=coef[0], preset_sec=coef[1], r2=r2,
                                              preset_clips_text="all on " + TEXTS["hello_dog"])])
    return out


def pitch_stats(path: Path) -> dict:
    """pYIN voicing (40 to 1000 Hz) and median spectral flatness; blank when the WAV is not present."""
    if not path.exists():
        return dict(voiced_share=np.nan, median_f0_hz=np.nan, spectral_flatness=np.nan)
    import librosa
    from scipy.io import wavfile
    sr, x = wavfile.read(path)
    y = x.astype(np.float32) / 32768.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f0, _, _ = librosa.pyin(y, fmin=40, fmax=1000, sr=sr, frame_length=2048)
    voiced = f0[~np.isnan(f0)]
    flat = librosa.feature.spectral_flatness(y=y)[0]
    return dict(voiced_share=float(np.mean(~np.isnan(f0))), median_f0_hz=float(np.median(voiced)) if len(voiced) else np.nan,
                spectral_flatness=float(np.median(flat)))


# ---------------------------------------------------------------- figures
def figures(repo: Path, out_dir: Path, models: pd.DataFrame, speed: pd.DataFrame, t6: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. recognition on the 20 shared clips, mean WER with bootstrap intervals
    m = models[models.clip_set == "20 shared"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    y = np.arange(len(m))[::-1]
    ax.errorbar(m.mean_wer, y, xerr=[m.mean_wer - m.ci_low, m.ci_high - m.mean_wer], fmt="o", color="#1f4e79",
                ecolor="#7f9fbf", capsize=3, label="mean WER, 95% bootstrap interval")
    ax.plot(m.corpus_wer, y, "x", color="#b03a2e", label="corpus WER")
    ax.set_yticks(y, [f"{s} ({dev})" for s, dev in zip(m.system, m.device)])
    ax.set_xlabel("word error rate")
    ax.set_xlim(0, max(1.0, float(m.ci_high.max()) + 0.05))
    ax.set_title(f"{int(m.clips.iloc[0])} MINDS-14 clips at 16 kHz ({int(m.ref_words.iloc[0])} reference words)", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=2)
    fig.savefig(out_dir / "asr_models_wer.png", dpi=150)
    plt.close(fig)

    # 2. WER against playback speed on the 9 shared clips
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    styles = {"wav2vec2-base-960h (assignment 13)": ("#1f4e79", "o", "-"),
              "wav2vec2-base-960h (assignment 14)": ("#1f4e79", "s", ":"),
              "whisper-small generate() (assignment 13)": ("#b03a2e", "o", "-"),
              "whisper-small pipeline() (assignment 14)": ("#b03a2e", "s", ":"),
              "SpeechT5 ASR, capped (assignment 14)": ("#6c6c6c", "^", "--")}
    for label, g in speed.groupby("series", sort=False):
        g = g.sort_values("speed")
        col, mk, ls = styles[label]
        ax.plot(g.speed, g.mean_wer, ls, marker=mk, color=col, label=label)
    ax.set_xscale("log", base=2)
    ticks = sorted(speed.speed.unique())
    labels = [f"{t:.2g}x\n{12 * np.log2(t):+.1f} st" for t in ticks]
    for i in range(1, len(ticks)):  # stagger labels of neighboring speeds (0.667x and 0.726x)
        if np.log2(ticks[i] / ticks[i - 1]) < 0.3:
            labels[i] = "\n\n" + labels[i]
    ax.set_xticks(ticks, labels, fontsize=8)
    ax.minorticks_off()
    ax.set_xlabel("playback speed heard by the model (16 kHz / array rate) and pitch shift in semitones")
    ax.set_ylabel("mean WER")
    ax.set_ylim(0, 1.15)
    ax.set_title(f"{int(speed.clips.iloc[0])} clips both assignments used; every array declared as 16 kHz", fontsize=9)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7, loc="lower center", ncol=2)
    fig.savefig(out_dir / "asr_speed_mismatch.png", dpi=150)
    plt.close(fig)

    # 3. SpeechT5 with the x-vector and with a zero vector, one sentence, time on the x axis
    paths = [repo / f"hw14_experiments/group_b_structured_tts/exp5_speecht5_tts/ga20f_exp5_hello_dog_{c}.wav"
             for c in ("helper_embedding", "zero_vector")]
    if all(p.exists() for p in paths):
        import librosa
        from scipy.io import wavfile
        fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.8))
        longest = max(len(wavfile.read(p)[1]) / wavfile.read(p)[0] for p in paths)
        for ax, p, title in zip(axes, paths, ["CMU Arctic x-vector 7440", "zero vector"]):
            sr, x = wavfile.read(p)
            yv = x.astype(np.float32) / 32768.0
            S = librosa.amplitude_to_db(np.abs(librosa.stft(yv, n_fft=512, hop_length=128)), ref=np.max)
            ax.imshow(S, origin="lower", aspect="auto", extent=[0, len(yv) / sr, 0, sr / 2], vmin=-70, vmax=0, cmap="magma")
            ax.set_ylim(0, 4000)
            ax.set_xlim(0, longest)
            ax.set_ylabel("Hz")
            ax.set_title(f'SpeechT5, "{TEXTS["hello_dog"]}", {title}', fontsize=8)
        axes[-1].set_xlabel("time, s")
        fig.tight_layout()
        fig.savefig(out_dir / "speecht5_speaker_spectrograms.png", dpi=150)
        plt.close(fig)

    # 4. MMS-TTS duration against speaking rate (seed 555), with exact inverse scaling for reference
    g = t6[t6["sub"] == "6B"]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for text, h in g.groupby("text"):
        h = h.sort_values("rate")
        base = h[h.rate == 1.0].duration_sec.iloc[0]
        ax.plot(h.rate, h.duration_sec, "o-", label=f"{text} (measured)")
        ax.plot(h.rate, base / h.rate, "k:", lw=1)
    ax.plot([], [], "k:", lw=1, label="duration / rate from 1.0")
    ax.set_xticks([0.8, 1.0, 1.2])
    ax.set_xlabel("speaking_rate")
    ax.set_ylabel("duration, s")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("MMS-TTS, seed 555, one clip per point", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "mms_speaking_rate.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def md(df: pd.DataFrame, digits: int = 3) -> str:
    def fmt(v):
        if v is pd.NA:
            return ""
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    repo = args.repo
    res, figs = repo / "analysis/results", repo / "analysis/figures"
    res.mkdir(parents=True, exist_ok=True)

    d = load_recognition(repo)
    models, agree_m, tests_m, refs, base, shared20 = model_tables(d)
    speed, tests_s, agree_s, shared9 = speed_tables(d)
    tts = tts_tables(repo)
    tests = pd.concat([tests_m, tests_s], ignore_index=True)

    keep = ["source", "experiment", "model", "path", "device", "array_rate", "speed", "sample_index", "duration_sec",
            "ref_words", "word_errors", "wer", "cer", "wer_code_rule", "cer_code_rule", "logged_wer", "output_chars",
            "reference", "hypothesis"]
    d[keep].to_csv(res / "asr_per_clip.csv", index=False)
    models.to_csv(res / "asr_models.csv", index=False)
    speed.to_csv(res / "asr_speed.csv", index=False)
    tests.to_csv(res / "asr_paired_tests.csv", index=False)
    pd.concat([agree_m.assign(experiment="models"), agree_s.assign(experiment="speeds")]).to_csv(res / "asr_run_agreement.csv", index=False)
    refs.to_csv(res / "asr_reference_errors.csv", index=False)
    for k in ["longform", "exp5", "exp5_reference_mms", "exp6", "exp6_seeds", "exp6_rates", "exp7", "exp7_styles",
              "exp7c_pairs", "exp8", "tts_timing", "bark_time_fit"]:
        tts[k].to_csv(res / f"{k}.csv", index=False)
    figures(repo, figs, models, speed, tts["exp6"])

    m20 = models[models.clip_set == "20 shared"]
    parts = [
        "# Speech study tables",
        "",
        "Generated by `analysis/speech_analysis.py` from the logged results; do not edit by hand. Text rule for every WER "
        "and CER: lowercase, delete apostrophes, other non-alphanumeric characters to spaces, collapse spaces. Intervals: 95% percentile bootstrap of the mean "
        "(10,000 resamples). p: exact Wilcoxon signed-rank on the nonzero paired differences; Holm within each family.",
        "",
        f"## Recognition, {len(shared20)} clips both assignments scored ({int(m20.ref_words.iloc[0])} reference words)",
        "",
        md(models[["clip_set", "system", "source", "device", "clips", "mean_wer", "sd_wer", "ci_low", "ci_high", "median_wer",
                   "corpus_wer", "mean_cer", "corpus_cer", "clips_at_zero", "mean_wer_code_rule", "outputs_at_cap"]]),
        "",
        f"Seven references that read as faulty ({', '.join(map(str, SEVEN_FAULTY_REFERENCES))}): "
        f"{base['ref_words_on_seven']} of {base['ref_words']} reference words and {base['audio_on_seven']:.1f} of "
        f"{base['audio']:.1f} s of audio on the {len(shared20)} clips.",
        "",
        md(refs),
        "",
        f"SpeechT5 outputs under the cap on {len(base['uncapped_clips'])} of the {len(shared20)} clips "
        f"({', '.join(map(str, base['uncapped_clips']))}); mean duration {base['uncapped_mean_duration']:.1f} s against "
        f"{base['capped_mean_duration']:.1f} s for the others.",
        "",
        "Runs of the same model in both assignments:",
        "",
        md(pd.concat([agree_m.assign(experiment="models"), agree_s.assign(experiment="speeds")]), 0),
        "",
        "## Paired tests",
        "",
        md(tests, 4),
        "",
        f"## Declared sampling rate, {len(shared9)} clips both assignments used ({', '.join(map(str, shared9))})",
        "",
        md(speed[["series", "device", "array_rate", "speed", "semitones", "mean_wer", "ci_low", "ci_high", "corpus_wer",
                  "mean_cer", "worse_than_1x", "better_than_1x", "same_as_1x", "clips_over_30s_as_heard"]]),
        "",
        "## Long-form Whisper (assignment 14, Exp 4; one 60 s clip)",
        "",
        md(tts["longform"]),
        "",
        "## SpeechT5 speaker embedding (Exp 5)",
        "",
        md(tts["exp5"]),
        "",
        "pYIN on an MMS-TTS clip for comparison:",
        "",
        md(tts["exp5_reference_mms"]),
        "",
        "## MMS-TTS seed and speaking rate (Exp 6)",
        "",
        md(tts["exp6"]),
        "",
        md(tts["exp6_seeds"]),
        "",
        md(tts["exp6_rates"]),
        "",
        "## Bark prompts and presets (Exp 7A, 7B)",
        "",
        md(tts["exp7"]),
        "",
        md(tts["exp7_styles"]),
        "",
        "## Bark export header (Exp 7C; the two files of each pair hold the same samples)",
        "",
        md(tts["exp7c_pairs"]),
        "",
        "## Three systems, three sentences (Exp 8; Whisper-small generate() round trips)",
        "",
        md(tts["exp8"]),
        "",
        "## Synthesis time per second of audio (CPU)",
        "",
        md(tts["tts_timing"]),
        "",
        md(tts["bark_time_fit"]),
        "",
    ]
    (res / "tables.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {len(list(res.glob('*')))} files to {res} and {len(list(figs.glob('*.png')))} figures to {figs}")


if __name__ == "__main__":
    main()
