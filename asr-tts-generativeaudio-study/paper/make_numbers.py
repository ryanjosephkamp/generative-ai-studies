# make_numbers.py
# Writes the numbers and tables used by main.tex from the committed result files, so that the
# numbers in the paper are not typed by hand. Exceptions are listed in the paper's
# "Reproducing the results" section: the values in TYPED below, and the settings in SETUP and
# SYSTEMS, which come from the code.
#
# Inputs (relative to the project folder):
#   analysis/results/*.csv                         written by analysis/speech_analysis.py from the logs
#   hw13_experiments/exp5_ga19b_asr/exp5_ga19b_asr.csv            assignment 13's recognition log
#   hw14_experiments/group_*/.../*.csv, *.json                    assignment 14's logs
#   hw14_experiments/shared_assets/manifests/minds14_fixed_subset.csv
#   hw14_experiments/group_c_bark_cross/exp7_bark/7c_export_audit/ga20h_exp7c_plain_seed42_*hz.wav
#   hw14_experiments/group_c_bark_cross/exp8_cross_tts/mms_tts/{hello_dog,banking_request}/*.wav
#   hw14_experiments/group_a_asr/exp4_longform_whisper/*.txt, *.json
#
# Outputs (in paper/): numbers.tex, table_systems.tex, table_models.tex, table_speed.tex,
# table_longform.tex, table_speecht5.tex, table_bark.tex, table_header.tex, table_cross.tex
#
# Usage (from the project folder or from paper/):
#     python paper/make_numbers.py
# Standard library only.

import csv
import json
import math
import random
import re
import wave
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
RES = ROOT / "analysis/results"
EX = ROOT / "hw14_experiments"

# Typed: checks made on the original output files, which the repository does not keep.
TYPED = {
    # byte-identical repeats of seeded clips (MD5 of the WAV files)
    "rep_mms": 6, "rep_bark": 2, "rep_t5": 1,
    # the four 7C pairs hold the same samples; the repository keeps the plain pair, checked below
    "c7_identical": 4,
}

# Settings from the code (kamp_hw14.py, hw14_experiment_runner.py; assignment 13's kamp_hw13.py, which
# is in the IP-Adapter study's folder). minds_size is the en-AU train split's size on the Hugging Face Hub;
# it reproduces the logged clip order, as does every size down to minds_size_lo (both checked below).
SETUP = {
    "minds_size": 654, "sampler_seed": 42, "max_tokens_t5": 70, "max_tokens_pipe": 200,
    "xvector": 7440, "seed_t5": 42, "mms_seeds": "42, 123, and 555", "bark_seeds": "42 and 123",
    "max_resample_s": 20,
}

# The systems as run (Table I).
SYSTEMS = [
    ("wav2vec 2.0", r"facebook/\allowbreak wav2vec2-base-960h", r"13: ASR \texttt{pipeline()}; 14: processor and greedy CTC", "13 GPU; 14 CPU"),
    ("Whisper tiny, small, medium", r"openai/\allowbreak whisper-\{tiny,small,medium\}", r"\texttt{generate()}, English forced, float16", "GPU (13)"),
    (r"Whisper-small \texttt{generate()}", r"openai/\allowbreak whisper-small", r"\texttt{generate()}, language detected, float32", "CPU (14)"),
    (r"Whisper-small \texttt{pipeline()}", r"openai/\allowbreak whisper-small", r"ASR \texttt{pipeline()}, bare 16 kHz array", "GPU (14)"),
    ("Whisper-small long-form", r"openai/\allowbreak whisper-small", r"\texttt{pipeline()} with chunks, batches, and timestamps", "GPU (14)"),
    ("SpeechT5 ASR", r"microsoft/\allowbreak speecht5\_asr", r"\texttt{generate(max\_new\_tokens=70)}", "CPU (14)"),
    ("SpeechT5 TTS", r"microsoft/\allowbreak speecht5\_tts, speecht5\_hifigan", "x-vector or zero vector; 16 kHz", "CPU (14)"),
    ("MMS-TTS (VITS)", r"facebook/\allowbreak mms-tts-eng", r"seed, \texttt{speaking\_rate}; 16 kHz", "CPU (14)"),
    ("Bark", r"suno/\allowbreak bark-small", r"sampling on; prompt cues or presets; 24 kHz", "CPU (14)"),
]


def dec(x, n):
    """Round half up after removing float noise."""
    q = Decimal(1).scaleb(-n)
    return str(Decimal(repr(round(float(x), 10))).quantize(q, rounding=ROUND_HALF_UP))


def d3(x):
    return dec(x, 3)


def nz(s):
    """0.172 -> .172 for tables that drop the leading zero."""
    return s[1:] if s.startswith("0.") else s


def pct(x, n=0):
    return dec(100 * x, n)


def rows(path, **kw):
    return list(csv.DictReader(open(path, encoding="utf-8"), **kw))


def num(s):
    return float(s) if s not in ("", None) else float("nan")


def pfmt(p):
    """Exact or Holm p for the text: four places below 0.01, else two or three."""
    p = float(p)
    if p >= 0.9995:
        return "1.0"
    if p < 0.01:
        return dec(p, 4)
    if p < 0.1:
        return dec(p, 3)
    return dec(p, 2)


def pfmt_exact(p):
    """pfmt for an exact fraction, rounded half up once."""
    if p >= Fraction(9995, 10000):
        return "1.0"
    n = 4 if p < Fraction(1, 100) else 3 if p < Fraction(1, 10) else 2
    q = p * 10 ** n
    s = str((2 * q.numerator + q.denominator) // (2 * q.denominator)).rjust(n + 1, "0")
    return s[:-n] + "." + s[-n:]


def signed_rank_p(d):
    """Two-sided exact Wilcoxon signed-rank p on the nonzero exact differences d, as SciPy computes it with
    method="exact": tied |d| share their mean rank, and the statistic is referred to the no-ties null
    distribution, rounded up for the lower tail and down for the upper."""
    d = [x for x in d if x != 0]
    n = len(d)
    if n == 0:
        return Fraction(1)
    a = sorted(abs(x) for x in d)
    rank = {v: Fraction(2 * a.index(v) + a.count(v) + 1, 2) for v in set(a)}
    r_plus = sum(rank[abs(x)] for x in d if x > 0)
    counts = [1] + [0] * (n * (n + 1) // 2)          # subsets of {1..n} by rank sum
    for k in range(1, n + 1):
        for s in range(len(counts) - 1, k - 1, -1):
            counts[s] += counts[s - k]
    cdf = Fraction(sum(counts[: math.ceil(r_plus) + 1]), 2 ** n)
    sf = Fraction(sum(counts[math.floor(r_plus):]), 2 ** n)
    return min(Fraction(1), 2 * min(cdf, sf))


def month_day(ts):
    t = datetime.fromisoformat(ts)
    return f"{t.strftime('%B')} {t.day}"


def hm(ts):
    return datetime.fromisoformat(ts).strftime("%H:%M")


def compute():
    N = {}
    for k, v in TYPED.items():
        N[k] = str(v)
    for k, v in SETUP.items():
        N[k] = str(v)

    # ------------------------------------------------------------------ clips and counts
    per = rows(RES / "asr_per_clip.csv")
    N["n_transcripts"] = str(len(per))
    N["n_transcripts_13"] = str(sum(r["source"] == "assignment 13" for r in per))
    N["n_transcripts_14"] = str(sum(r["source"] == "assignment 14" for r in per))
    c5a = sorted({int(r["sample_index"]) for r in per if r["experiment"] == "5A"})
    cexp2 = [int(r["sample_index"]) for r in rows(ROOT / "hw14_experiments/shared_assets/manifests/minds14_fixed_subset.csv")]
    # the logged 24 clips are the first 24 of random.Random(42).sample(range(654), n), and 13's 20 the first 20
    assert random.Random(SETUP["sampler_seed"]).sample(range(SETUP["minds_size"]), len(cexp2)) == cexp2
    assert sorted(cexp2[:20]) == c5a
    # every split size that reproduces the logged order: a contiguous run that ends at minds_size
    fits = [n for n in range(max(cexp2) + 1, 3 * SETUP["minds_size"])
            if random.Random(SETUP["sampler_seed"]).sample(range(n), len(cexp2)) == cexp2]
    assert fits == list(range(fits[0], SETUP["minds_size"] + 1))
    N["minds_size_lo"] = str(fits[0])
    N["n_clips20"] = str(len(c5a))
    N["n_clips24"] = str(len(cexp2))
    ws = [r for r in per if r["experiment"] == "5A" and r["model"] == "whisper-small"]
    dur = [float(r["duration_sec"]) for r in ws]
    N["dur20"] = dec(sum(dur), 1)
    N["dur20_lo"] = dec(min(dur), 2)
    N["dur20_hi"] = dec(max(dur), 2)
    N["words20"] = str(sum(int(r["ref_words"]) for r in ws))
    c5b = {int(r["sample_index"]) for r in per if r["experiment"] == "5B"}
    c3a = {int(r["sample_index"]) for r in per if r["experiment"] == "Exp 3A"}
    c9 = sorted(c5b & c3a)
    N["n_clips9"] = str(len(c9))
    N["n_clips10"] = str(len(c5b))
    ws9 = [r for r in ws if int(r["sample_index"]) in c9]
    N["dur9"] = dec(sum(float(r["duration_sec"]) for r in ws9), 1)
    N["dur9_hi"] = dec(max(float(r["duration_sec"]) for r in ws9), 2)
    N["words9"] = str(sum(int(r["ref_words"]) for r in ws9))
    N["clip_only13"] = str(sorted(c5b - c3a)[0])
    N["clip_only14"] = str(sorted(c3a - c5b)[0])

    # run dates (Colab clock)
    a13 = rows(ROOT / "hw13_experiments/exp5_ga19b_asr/exp5_ga19b_asr.csv")
    ts13 = sorted(r["timestamp"] for r in a13)
    N["date13"] = month_day(ts13[0])
    N["t13_start"], N["t13_end"] = hm(ts13[0]), hm(ts13[-1])
    groups = {"a": ["group_a_asr/exp1_baselines/exp1_baselines.csv", "group_a_asr/exp2_shortform_asr/exp2_shortform_asr.csv",
                    "group_a_asr/exp3_asr_sensitivity/exp3_asr_sensitivity.csv", "group_a_asr/exp4_longform_whisper/exp4_longform_whisper.csv"],
              "b": ["group_b_structured_tts/exp1_baselines/exp1_baselines.csv", "group_b_structured_tts/exp5_speecht5_tts/exp5_speecht5_tts.csv",
                    "group_b_structured_tts/exp6_mms_tts/exp6_mms_tts.csv"],
              "c": ["group_c_bark_cross/exp1_baselines/exp1_baselines.csv", "group_c_bark_cross/exp7_bark/exp7_bark.csv",
                    "group_c_bark_cross/exp8_cross_tts/exp8_cross_tts.csv"]}
    for g, files in groups.items():
        ts = sorted(r["timestamp"] for f in files for r in rows(EX / f))
        # the group's run record is written when the group finishes
        summ = {"a": "group_a_asr/full/group_a_full_summary.json", "b": "group_b_structured_tts/group_b_full_summary.json",
                "c": "group_c_bark_cross/group_c_full_summary.json"}[g]
        ts.append(json.load(open(EX / summ))["executed_at"])
        ts.sort()
        N[f"t14{g}_start"], N[f"t14{g}_end"] = hm(ts[0]), hm(ts[-1])
        N["date14"] = month_day(ts[0])
    assert N["t14c_start"] < N["t14b_start"]          # Group C ran before Group B

    # ------------------------------------------------------------------ recognition, 20 clips
    M = {r["system"]: r for r in rows(RES / "asr_models.csv") if r["clip_set"] == "20 shared"}
    key = {"wav2vec2-base-960h, CTC": "w2v", "whisper-tiny, generate()": "tiny", "whisper-small, generate()": "small",
           "whisper-medium, generate()": "medium", "whisper-small, pipeline()": "pipe", "SpeechT5 ASR, capped at 70 tokens": "t5"}
    for s, k in key.items():
        r = M[s]
        N[f"wer_{k}"] = d3(r["mean_wer"])
        N[f"sd_{k}"] = d3(r["sd_wer"])
        N[f"cilo_{k}"] = d3(r["ci_low"])
        N[f"cihi_{k}"] = d3(r["ci_high"])
        N[f"cw_{k}"] = d3(r["corpus_wer"])
        N[f"cer_{k}"] = d3(r["mean_cer"])
        N[f"zero_{k}"] = r["clips_at_zero"]
        N[f"dev_{k}"] = r["device"]
    N["t5_capped"] = M["SpeechT5 ASR, capped at 70 tokens"]["outputs_at_cap"]
    st5 = [r for r in per if r["experiment"] == "Exp 2" and r["model"].startswith("speecht5") and int(r["sample_index"]) in c5a]
    chars = [int(r["output_chars"]) for r in st5]
    N["t5_cap_lo"], N["t5_cap_hi"] = str(min(c for c in chars if c >= 68)), str(max(chars))
    N["t5_uncapped"] = str(sum(c < 68 for c in chars))
    N["refs_over_cap"] = str(sum(len(r["reference"]) > max(chars) for r in st5))
    N["t5_cap_max"] = str(max(chars))
    free = [r for r in st5 if int(r["output_chars"]) < 68]
    capped = [r for r in st5 if int(r["output_chars"]) >= 68]
    N["dur_uncapped"] = dec(sum(float(r["duration_sec"]) for r in free) / len(free), 1)
    N["dur_capped"] = dec(sum(float(r["duration_sec"]) for r in capped) / len(capped), 1)
    # the longest clip whose output stayed under the cap; every longer clip hit it ("longer than" is exact,
    # since the logged duration has no digits past the second decimal)
    free_max = max(float(r["duration_sec"]) for r in free)
    assert all(int(r["output_chars"]) >= 68 for r in st5 if float(r["duration_sec"]) > free_max)
    assert float(dec(free_max, 2)) == free_max
    N["dur_uncapped_max"] = dec(free_max, 2)

    T = rows(RES / "asr_paired_tests.csv")
    def test(fam, a, b):
        for r in T:
            if r["family"].startswith(fam) and r["a"] == a and r["b"] == b:
                return r
        raise KeyError((fam, a, b))
    pairs = {"med_small": ("models", "whisper-medium, generate()", "whisper-small, generate()"),
             "small_tiny": ("models", "whisper-small, generate()", "whisper-tiny, generate()"),
             "tiny_w2v": ("models", "whisper-tiny, generate()", "wav2vec2-base-960h, CTC"),
             "small_w2v": ("models", "whisper-small, generate()", "wav2vec2-base-960h, CTC"),
             "pipe_gen": ("models", "whisper-small, pipeline()", "whisper-small, generate()"),
             "w2v_t5": ("models", "wav2vec2-base-960h, CTC", "SpeechT5 ASR, capped at 70 tokens"),
             "w2v_t5free": ("SpeechT5 uncapped", "wav2vec2-base-960h, CTC", "SpeechT5 ASR, capped at 70 tokens")}
    for k, (fam, a, b) in pairs.items():
        r = test(fam, a, b)
        N[f"{k}_lower"], N[f"{k}_higher"], N[f"{k}_tied"] = r["a_lower"], r["a_higher"], r["tied"]
        N[f"{k}_p"] = pfmt(r["p_exact"])
        if r["p_holm"]:
            N[f"{k}_holm"] = pfmt(r["p_holm"])
    N["w2v_t5free_p"] = dec(test(*pairs["w2v_t5free"])["p_exact"], 3)
    # The model tests' p, recomputed from the per-clip word counts as exact fractions. The analysis output
    # ranks floating-point WER differences, which breaks the three-way tie at 2/11 for Whisper-small against
    # wav2vec 2.0 (clip 574's difference comes out slightly larger in floating point) and gives that test a
    # larger p; the other tests agree with it exactly.
    sysrow = {"wav2vec2-base-960h, CTC": ("5A", "wav2vec2-base-960h", "CTC (pipeline)"),
              "whisper-tiny, generate()": ("5A", "whisper-tiny", "generate()"),
              "whisper-small, generate()": ("5A", "whisper-small", "generate()"),
              "whisper-medium, generate()": ("5A", "whisper-medium", "generate()"),
              "whisper-small, pipeline()": ("Exp 2", "whisper-small", "pipeline()"),
              "SpeechT5 ASR, capped at 70 tokens": ("Exp 2", "speecht5_asr (capped)", "generate(max_new_tokens=70)")}
    wer_exact = {s: {int(r["sample_index"]): Fraction(int(r["word_errors"]), int(r["ref_words"])) for r in per
                     if (r["experiment"], r["model"], r["path"]) == v and int(r["sample_index"]) in c5a}
                 for s, v in sysrow.items()}
    assert all(len(w) == len(c5a) for w in wer_exact.values())
    fam = [k for k, (f, _, _) in pairs.items() if f == "models"]
    p_ex = {k: signed_rank_p([wer_exact[pairs[k][1]][c] - wer_exact[pairs[k][2]][c] for c in c5a]) for k in fam}
    holm_ex, run = {}, Fraction(0)
    for i, k in enumerate(sorted(fam, key=lambda k: p_ex[k])):
        run = max(run, min(Fraction(1), (len(fam) - i) * p_ex[k]))
        holm_ex[k] = run
    assert len(fam) == sum(r["family"].startswith("models") for r in T)
    for k in fam:
        r = test(*pairs[k])
        if k == "small_w2v":
            N["small_w2v_holm_csv"] = pfmt(r["p_holm"])
            # drop the Reproducing section's clause on this value once the analysis output agrees
            assert N["small_w2v_holm_csv"] != pfmt_exact(holm_ex[k])
        else:
            assert Fraction(r["p_exact"]) == p_ex[k] and Fraction(r["p_holm"]) == holm_ex[k], k
        N[f"{k}_p"], N[f"{k}_holm"] = pfmt_exact(p_ex[k]), pfmt_exact(holm_ex[k])
    free_c = [c for c in c5a if c in {int(r["sample_index"]) for r in free}]
    assert Fraction(test(*pairs["w2v_t5free"])["p_exact"]) == signed_rank_p(
        [wer_exact["wav2vec2-base-960h, CTC"][c] - wer_exact["SpeechT5 ASR, capped at 70 tokens"][c] for c in free_c])
    N["n_model_tests"] = str(sum(r["family"].startswith("models") for r in T))
    N["n_speed_tests"] = str(sum(r["family"].startswith("speeds") for r in T))

    ag = rows(RES / "asr_run_agreement.csv")
    for r in ag:
        tag = {"wav2vec2-base-960h": "w2v", "whisper-small": "small"}[r["model"]]
        if r["experiment"] == "models":
            N[f"same_{tag}"] = r["same_text"]
        else:
            N[f"same9_{tag}_{int(float(r['rate'])) // 1000}k"] = r["same_text"]

    # Text agreement counts the same normalized text, which is stricter than the same WER (pipe_gen_tied).
    def norm(s):
        s = (s or "").lower().replace("\u2019", "'").replace("'", "")
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s)).strip()
    def lev(x, y):
        prev = list(range(len(y) + 1))
        for i, cx in enumerate(x, 1):
            cur = [i]
            for j, cy in enumerate(y, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cx != cy)))
            prev = cur
        return prev[-1]
    PC = rows(RES / "asr_per_clip.csv")
    def hyp(src, exp, model, path, rate="16000"):
        return {r["sample_index"]: r["hypothesis"] for r in PC if r["source"] == src and r["experiment"] == exp
                and r["model"] == model and r["path"] == path and r["array_rate"] == rate}
    pp = hyp("assignment 14", "Exp 2", "whisper-small", "pipeline()")
    g13 = hyp("assignment 13", "5A", "whisper-small", "generate()")
    sh20 = sorted(set(pp) & set(g13))
    assert len(sh20) == int(N["n_clips20"])
    N["pipe_gen_sametext"] = str(sum(norm(pp[c]) == norm(g13[c]) for c in sh20))
    w13 = hyp("assignment 13", "5A", "wav2vec2-base-960h", "CTC (pipeline)")
    w14 = hyp("assignment 14", "Exp 2", "wav2vec2-base-960h", "CTC (processor)")
    wdiff = [c for c in sh20 if norm(w13[c]) != norm(w14[c])]
    assert str(len(sh20) - len(wdiff)) == N["same_w2v"]
    N["w2v_diff_chars"] = str(max(lev(norm(w13[c]), norm(w14[c])) for c in wdiff))
    # Whisper at one-third speed, on the 9 clips both assignments used: the longest output in words
    sh9 = {r["sample_index"] for r in PC if r["experiment"] == "Exp 3A"}
    s333 = hyp("assignment 13", "5B", "whisper-small", "generate()", "48000")
    N["s333_max_words"] = str(max(len(norm(h).split()) for c, h in s333.items() if c in sh9))

    ref = rows(RES / "asr_reference_errors.csv")
    R = {key[r["system"]]: r for r in ref}
    for k, r in R.items():
        N[f"share7_{k}"] = pct(float(r["share_on_seven"]))
        N[f"other13_{k}"] = d3(r["mean_wer_other_13"])
    seven = [574, 223, 89, 95, 604, 558, 114]
    N["n_seven"] = str(len(seven))
    N["n_other"] = str(len(c5a) - len(seven))
    w7 = sum(int(r["ref_words"]) for r in ws if int(r["sample_index"]) in seven)
    N["words7"] = str(w7)
    N["words7_pct"] = pct(w7 / int(N["words20"]))
    N["dur7"] = dec(sum(float(r["duration_sec"]) for r in ws if int(r["sample_index"]) in seven), 1)
    N["n_id_refs"] = str(sum(" ID " in f" {r['reference']} " for r in ws))

    M24 = {r["system"]: r for r in rows(RES / "asr_models.csv") if r["clip_set"] != "20 shared"}
    N["wer24_gen"] = d3(M24["whisper-small, generate()"]["mean_wer"])
    N["wer24_pipe"] = d3(M24["whisper-small, pipeline()"]["mean_wer"])
    N["wer24_gen_code"] = d3(M24["whisper-small, generate()"]["mean_wer_code_rule"])
    N["wer24_pipe_code"] = d3(M24["whisper-small, pipeline()"]["mean_wer_code_rule"])

    e2 = rows(EX / "group_a_asr/exp2_shortform_asr/exp2_shortform_asr.csv")
    for wf, k in [("ga20a_whisper_pipeline", "pipe"), ("ga20b_wav2vec2_ctc", "w2v"),
                  ("ga20c_whisper_direct", "gen"), ("ga20e_speecht5_asr", "t5")]:
        v = [float(r["inference_time_sec"]) for r in e2 if r["workflow_name"] == wf]
        N[f"time_{k}"] = d3(sum(v) / len(v))
    N["time_gen_over_pipe"] = dec(float(N["time_gen"]) / float(N["time_pipe"]), 1)

    # ------------------------------------------------------------------ declared sampling rate, 9 clips
    S = rows(RES / "asr_speed.csv")
    sk = {"wav2vec2-base-960h (assignment 13)": "w13", "wav2vec2-base-960h (assignment 14)": "w14",
          "whisper-small generate() (assignment 13)": "g13", "whisper-small pipeline() (assignment 14)": "p14",
          "SpeechT5 ASR, capped (assignment 14)": "t14"}
    rk = {8000: "2x", 16000: "1x", 22050: "s726", 24000: "s667", 48000: "s333"}
    SP = {}
    for r in S:
        s, rate = sk[r["series"]], int(r["array_rate"])
        SP[(s, rate)] = r
        N[f"sp_{s}_{rk[rate]}"] = d3(r["mean_wer"])
        if r["worse_than_1x"]:
            N[f"worse_{s}_{rk[rate]}"] = r["worse_than_1x"]
            N[f"same_{s}_{rk[rate]}"] = r["same_as_1x"]
            assert r["better_than_1x"] == "0"
    def ratio(s, rate):
        return float(SP[(s, rate)]["mean_wer"]) / float(SP[(s, 16000)]["mean_wer"])
    def inc(s, rate):
        return float(SP[(s, rate)]["mean_wer"]) - float(SP[(s, 16000)]["mean_wer"])
    for s, rates in [("w13", [8000, 22050, 48000]), ("w14", [24000]), ("g13", [8000, 22050, 48000]),
                     ("p14", [8000, 24000]), ("t14", [8000, 24000])]:
        for rate in rates:
            N[f"ratio_{s}_{rk[rate]}"] = dec(ratio(s, rate), 2)
            N[f"inc_{s}_{rk[rate]}"] = dec(inc(s, rate), 2)
    N["sp_w_lo"] = d3(min(float(SP[(s, r)]["mean_wer"]) for s in ("w13", "w14") for r in (8000, 22050, 24000, 48000) if (s, r) in SP))
    N["sp_w_hi"] = d3(max(float(SP[(s, r)]["mean_wer"]) for s in ("w13", "w14") for r in (8000, 22050, 24000, 48000) if (s, r) in SP))
    incs = [inc(s, r) for s in ("w13", "w14") for r in (8000, 22050, 24000, 48000) if (s, r) in SP]
    N["inc_w_lo"], N["inc_w_hi"] = dec(min(incs), 2), dec(max(incs), 2)
    N["gap9"] = d3(float(SP[("w13", 16000)]["mean_wer"]) - float(SP[("g13", 16000)]["mean_wer"]))
    N["over30"] = SP[("g13", 48000)]["clips_over_30s_as_heard"]
    for r in S:
        sp = float(r["speed"])
        N[f"st_{rk[int(r['array_rate'])]}"] = dec(float(r["semitones"]), 1).replace("-", "$-$") if sp < 1 else "+" + dec(float(r["semitones"]), 1)
    sp_t = [r for r in T if r["family"].startswith("speeds")]
    p99 = {pfmt(r["p_exact"]) for r in sp_t if r["a_higher"] == "9"}
    h99 = {pfmt(r["p_holm"]) for r in sp_t if r["a_higher"] == "9"}
    h89 = {pfmt(r["p_holm"]) for r in sp_t if r["a_higher"] == "8"}
    p54 = {pfmt(r["p_exact"]) for r in sp_t if r["a_higher"] == "5"}
    h54 = {pfmt(r["p_holm"]) for r in sp_t if r["a_higher"] == "5"}
    assert len(p99) == len(h99) == len(h89) == len(p54) == len(h54) == 1
    N["p_9of9"], N["holm_9of9"], N["holm_8of9"], N["p_5of9"], N["holm_5of9"] = (p99.pop(), h99.pop(), h89.pop(), p54.pop(), h54.pop())
    N["p_5of9"] = dec(next(float(r["p_exact"]) for r in sp_t if r["a_higher"] == "5"), 4)   # 2 / 2**5, exact
    N["p_min9"] = dec(2 / 2 ** 9, 4)

    # ------------------------------------------------------------------ long-form
    L = rows(RES / "longform.csv")
    def lf(chunk, b=8):
        return next(r for r in L if r["chunk_length_s"] == str(chunk) and r["batch_size"] == str(b))
    N["lf_words5"], N["lf_words10"], N["lf_words15"] = lf(5)["total_words"], lf(10)["total_words"], lf(15)["total_words"]
    N["lf_seg5"], N["lf_seg10"], N["lf_seg15"] = lf(5)["num_segments"], lf(10)["num_segments"], lf(15)["num_segments"]
    N["lf_sim10"] = d3(lf(10)["transcript_similarity_to_baseline"])
    N["lf_sim15"] = d3(lf(15)["transcript_similarity_to_baseline"])
    N["lf_sim10_raw"] = dec(lf(10)["transcript_similarity_to_baseline"], 6)
    N["lf_president"] = lf(15)["president_of_the_united_states"]
    # the loop: the longest run of back-to-back occurrences of the phrase in the 15-second transcript
    # (the rest of the count is one isolated occurrence after the run; the 5- and 10-second transcripts have the
    # phrase once; the LibriSpeech text was not consulted)
    phrase = "the president of the united states".split()
    w15 = re.sub(r"[^a-z0-9\s]", " ", (EX / "group_a_asr/exp4_longform_whisper/ga20d_exp4_chunk15_batch08_longaudio.txt")
                 .read_text().lower()).split()
    at = [i for i in range(len(w15)) if w15[i:i + len(phrase)] == phrase]
    assert len(at) == int(N["lf_president"])
    runs, cur = [], 1
    for a, b in zip(at, at[1:]):
        cur = cur + 1 if b - a == len(phrase) else 1
        runs.append(cur)
    N["lf_loop"] = str(max(runs))
    assert int(N["lf_president"]) - int(N["lf_loop"]) == int(lf(5)["president_of_the_united_states"]) == int(lf(10)["president_of_the_united_states"])
    t10 = [float(r["inference_time_sec"]) for r in L if r["chunk_length_s"] == "10"]
    t_other = [float(r["inference_time_sec"]) for r in L if r["chunk_length_s"] != "10"]
    N["lf_t10_lo"], N["lf_t10_hi"] = dec(min(t10), 1), dec(max(t10), 1)
    N["lf_tother_lo"], N["lf_tother_hi"] = dec(min(t_other), 1), dec(max(t_other), 1)
    for c in (5, 10, 15):
        a, b = (EX / f"group_a_asr/exp4_longform_whisper/ga20d_exp4_chunk{c:02d}_batch{bb:02d}_longaudio.txt" for bb in (4, 8))
        assert a.read_text() == b.read_text()               # batch size never changed the text
    j = json.load(open(EX / "group_a_asr/exp4_longform_whisper/ga20d_exp4_chunk15_batch08_longaudio.json"))
    N["lf_ts_max"] = dec(max(c["timestamp"][1] for c in j["chunks"] if c["timestamp"][1] is not None), 2)
    N["lf_audio_s"] = "60"
    j5 = json.load(open(EX / "group_a_asr/exp4_longform_whisper/ga20d_exp4_chunk05_batch08_longaudio.json"))
    N["lf_ts_max5"] = dec(max(c["timestamp"][1] for c in j5["chunks"] if c["timestamp"][1] is not None), 2)

    # ------------------------------------------------------------------ baselines (logged values, assignment 14's rule)
    j = json.load(open(EX / "group_a_asr/exp1_baselines/ga20c_baseline.json"))
    N["base_ga20c_wer"] = d3(j["wer"])
    N["base_ga20c_clip"] = str(j["sample_index"])

    # ------------------------------------------------------------------ SpeechT5 speaker embedding (Exp 5)
    E5 = rows(RES / "exp5.csv")
    x = {r["text"]: r for r in E5 if r["condition"] == "helper_embedding"}
    z = {r["text"]: r for r in E5 if r["condition"] == "zero_vector"}
    dr = [float(x[t]["duration_sec"]) / float(z[t]["duration_sec"]) for t in x]
    rr = [float(x[t]["rms"]) / float(z[t]["rms"]) for t in x]
    N["t5_longer_lo"], N["t5_longer_hi"] = pct(min(dr) - 1), pct(max(dr) - 1)
    N["t5_rms_lo"], N["t5_rms_hi"] = dec(min(rr), 1), dec(max(rr), 1)
    for t, k in [("hello_dog", "hd"), ("llamas", "ll"), ("banking_request", "bk")]:
        N[f"t5_longer_{k}"] = pct(float(x[t]["duration_sec"]) / float(z[t]["duration_sec"]) - 1)
        N[f"t5_voiced_z_{k}"] = pct(float(z[t]["voiced_share"]))
    fx = [float(r["spectral_flatness"]) for r in x.values()]
    fz = [float(r["spectral_flatness"]) for r in z.values()]
    N["flat_x_lo"], N["flat_x_hi"] = d3(min(fx)), d3(max(fx))
    N["flat_z_lo"], N["flat_z_hi"] = d3(min(fz)), d3(max(fz))
    vx = [float(r["voiced_share"]) for r in x.values()]
    N["voiced_x_lo"], N["voiced_x_hi"] = pct(min(vx)), pct(max(vx))
    f0 = [float(r["median_f0_hz"]) for r in x.values()]
    N["f0_x_lo"], N["f0_x_hi"] = dec(min(f0), 0), dec(max(f0), 0)
    assert all(abs(int(r["frames"]) * 256 / 16000 - float(r["duration_sec"])) < 1e-9 for r in E5)
    mref = rows(RES / "exp5_reference_mms.csv")[0]
    N["mms_voiced"] = pct(float(mref["voiced_share"]))
    N["mms_flat"] = d3(mref["spectral_flatness"])
    tp5 = [float(r["time_per_audio_sec"]) for r in E5]

    # ------------------------------------------------------------------ MMS-TTS (Exp 6)
    E6s = {r["text"]: r for r in rows(RES / "exp6_seeds.csv")}
    for t, k in [("hello_dog", "hd"), ("banking_request", "bk")]:
        r = E6s[t]
        N[f"mms_dur_range_{k}"] = pct(float(r["duration_range"]), 1)
        N[f"mms_dur_cv_{k}"] = pct(float(r["duration_cv"]), 1)
        N[f"mms_rms_range_{k}"] = pct(float(r["rms_range"]), 1)
        N[f"mms_rms_cv_{k}"] = pct(float(r["rms_cv"]), 1)
    E6r = {r["text"]: r for r in rows(RES / "exp6_rates.csv")}
    for t, k in [("hello_dog", "hd"), ("banking_request", "bk")]:
        N[f"mms_r08_{k}"] = d3(E6r[t]["ratio_0p8"])
        N[f"mms_r12_{k}"] = d3(E6r[t]["ratio_1p2"])
    r08 = [float(r["ratio_0p8"]) for r in E6r.values()]
    r12 = [float(r["ratio_1p2"]) for r in E6r.values()]
    N["mms_longer_lo"], N["mms_longer_hi"] = pct(min(r08) - 1), pct(max(r08) - 1)
    N["mms_shorter_lo"], N["mms_shorter_hi"] = pct(1 - max(r12)), pct(1 - min(r12))
    N["inv_08"], N["inv_12"] = dec(1 / 0.8, 2), d3(1 / 1.2)
    N["inv_08_pct"], N["inv_12_pct"] = pct(1 / 0.8 - 1), pct(1 - 1 / 1.2)

    # ------------------------------------------------------------------ Bark (Exp 7A, 7B)
    E7 = rows(RES / "exp7.csv")
    st = {r["prompt"]: r for r in rows(RES / "exp7_styles.csv")}
    N["bark_plain"] = d3(st["plain"]["wer_spoken_words"])
    N["bark_expr_logged"] = d3(st["expr"]["wer_logged"])
    N["bark_expr"] = d3(st["expr"]["wer_spoken_words"])
    N["bark_expr_nouh"] = d3(st["expr"]["wer_spoken_words_no_uh"])
    N["bark_strong_logged"] = d3(st["strong_expr"]["wer_logged"])
    N["bark_strong"] = d3(st["strong_expr"]["wer_spoken_words"])
    a7 = {(r["prompt"], r["seed"]): r for r in E7 if r["sub"] == "7A"}
    longer = [float(a7[(p, s)]["duration_sec"]) / float(a7[("plain", s)]["duration_sec"]) - 1
              for p in ("expr", "strong_expr") for s in ("42", "123")]
    N["bark_longer_lo"], N["bark_longer_hi"] = pct(min(longer)), pct(max(longer))
    N["bark_expr42_spoken"] = d3(a7[("expr", "42")]["wer_spoken_words"])
    N["bark_expr42_words"] = a7[("expr", "42")]["spoken_words"]
    b7 = [r for r in E7 if r["sub"] == "7B"]
    N["n_7b"] = str(len(b7))
    N["n_7b_exact"] = str(sum(float(r["wer_spoken_words"]) == 0 for r in b7))
    N["bark_p6_123"] = d3(next(r["wer_spoken_words"] for r in b7 if r["voice"] == "preset6" and r["seed"] == "123"))
    fit = rows(RES / "bark_time_fit.csv")[0]
    N["fit_slope"] = dec(fit["sec_per_audio_sec"], 2)
    N["fit_preset"] = dec(fit["preset_sec"], 2)
    N["fit_r2"] = d3(fit["r2"])
    N["fit_n"] = fit["clips"]
    tt = {r["system"]: r for r in rows(RES / "tts_timing.csv")}
    N["tpas_bark_lo"], N["tpas_bark_hi"] = dec(tt["Bark"]["min"], 1), dec(tt["Bark"]["max"], 1)
    N["tpas_t5_lo"], N["tpas_t5_hi"] = dec(tt["SpeechT5"]["min"], 2), dec(tt["SpeechT5"]["max"], 2)
    N["tpas_mms_lo"], N["tpas_mms_hi"] = dec(tt["MMS-TTS"]["min"], 2), dec(tt["MMS-TTS"]["max"], 2)
    N["n_tpas_bark"], N["n_tpas_t5"], N["n_tpas_mms"] = tt["Bark"]["count"], tt["SpeechT5"]["count"], tt["MMS-TTS"]["count"]
    N["bark_x_t5_lo"], N["bark_x_t5_hi"] = dec(tt["SpeechT5"]["bark_ratio_low"], 1), dec(tt["SpeechT5"]["bark_ratio_high"], 1)
    N["bark_x_mms_lo"], N["bark_x_mms_hi"] = dec(tt["MMS-TTS"]["bark_ratio_low"], 1), dec(tt["MMS-TTS"]["bark_ratio_high"], 1)
    pre = [float(r["time_per_audio_sec"]) for r in b7 if r["voice"].startswith("preset")]
    nopre = [float(r["time_per_audio_sec"]) for r in E7 if not r["voice"].startswith("preset")]
    N["tpas_pre_lo"], N["tpas_pre_hi"] = dec(min(pre), 1), dec(max(pre), 1)
    N["tpas_nopre_lo"], N["tpas_nopre_hi"] = dec(min(nopre), 1), dec(max(nopre), 1)

    # ------------------------------------------------------------------ Bark export header (7C)
    C = rows(RES / "exp7c_pairs.csv")
    w16 = [float(r["wer_spoken_words_16000hz"]) for r in C]
    w24 = [float(r["wer_spoken_words_24000hz"]) for r in C]
    N["c7_worse"] = str(sum(a > b for a, b in zip(w16, w24)))
    N["c7_better"] = str(sum(a < b for a, b in zip(w16, w24)))
    N["c7_same"] = str(sum(a == b for a, b in zip(w16, w24)))
    N["c7_n"] = str(len(C))
    ratios = {round(float(r["duration_sec_16000hz"]) / float(r["duration_sec_24000hz"]), 6) for r in C}
    assert ratios == {1.5}
    N["c7_slow"] = dec(16000 / 24000, 3)
    N["c7_st"] = dec(12 * math.log2(24000 / 16000), 2)
    p = EX / "group_c_bark_cross/exp7_bark/7c_export_audit"
    frames = []
    for rate in (24000, 16000):
        with wave.open(str(p / f"ga20h_exp7c_plain_seed42_{rate}hz.wav")) as w:
            assert w.getframerate() == rate
            frames.append(w.readframes(w.getnframes()))
    assert frames[0] == frames[1]                           # same samples, different header

    # What the repository shows of the MMS-TTS repeats: the two seed-555 runs at rate 1.0 (6A and 6B) log the
    # same sample count and RMS, and the kept cross-system clips, made in the other session, match both.
    import array
    E6 = rows(EX / "group_b_structured_tts/exp6_mms_tts/exp6_mms_tts.csv")
    for tag in ("hello_dog", "banking_request"):
        a6 = [r for r in E6 if r["text_tag"] == tag and r["seed"] == "555" and float(r["speaking_rate"]) == 1.0]
        assert len(a6) == 2 and len({(r["waveform_num_samples"], r["waveform_rms"]) for r in a6}) == 1
        with wave.open(str(EX / f"group_c_bark_cross/exp8_cross_tts/mms_tts/{tag}/ga20g_exp8_{tag}_seed555.wav")) as w:
            assert w.getsampwidth() == 2 and w.getnframes() == int(a6[0]["waveform_num_samples"])
            pcm = array.array("h", w.readframes(w.getnframes()))
        rms_wav = math.sqrt(sum(v * v for v in pcm) / len(pcm)) / 32768
        assert abs(rms_wav - float(a6[0]["waveform_rms"])) < 1e-6

    # ------------------------------------------------------------------ three systems (Exp 8)
    E8 = rows(RES / "exp8.csv")
    for sys_, k in [("speecht5", "t5"), ("mms_tts", "mms"), ("bark_preset", "bark")]:
        g = [r for r in E8 if r["system"] == sys_]
        N[f"x8_err_{k}"] = str(sum(int(r["word_errors"]) for r in g))
        N[f"x8_wer_{k}"] = d3(sum(float(r["wer"]) for r in g) / len(g))
        N[f"x8_time_{k}"] = d3(sum(float(r["time_sec"]) for r in g) / len(g))
    N["x8_words"] = str(sum(int(r["ref_words"]) for r in E8 if r["system"] == "speecht5"))
    N["x8_bark_over_t5"] = dec(float(N["x8_time_bark"]) / float(N["x8_time_t5"]), 0)
    N["x8_bark_over_mms"] = dec(float(N["x8_time_bark"]) / float(N["x8_time_mms"]), 0)
    N["x8_t5_llamas"] = d3(next(r["duration_sec"] for r in E8 if r["system"] == "speecht5" and r["text"] == "llamas"))
    N["x5_t5_llamas"] = d3(x["llamas"]["duration_sec"])
    tp8 = [float(r["time_per_audio_sec"]) for r in E8 if r["system"] == "speecht5"]
    N["tpas_t5_x5_lo"], N["tpas_t5_x5_hi"] = dec(min(tp5), 2), dec(max(tp5), 2)
    N["tpas_t5_x8_lo"], N["tpas_t5_x8_hi"] = dec(min(tp8), 2), dec(max(tp8), 2)
    N["n_wav"] = str(len(list(EX.rglob("*.wav"))))
    N["n_wav_mms"] = str(len(list((EX / "group_c_bark_cross/exp8_cross_tts/mms_tts").rglob("*.wav"))))
    return (N,)


# ---------------------------------------------------------------------- tables
def tex_row(cells):
    return " & ".join(cells) + r" \\"


def tables(N):
    T = {}
    lines = [r"\begin{tabular}{@{}p{2.6cm} p{4.6cm} p{6.3cm} l@{}}", r"\toprule",
             tex_row(["System", "Hub model", "Call as run", "Device"]), r"\midrule"]
    for name, hub, call, dev in SYSTEMS:
        lines.append(tex_row([name, r"\texttt{" + hub + "}", call, dev]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_systems.tex"] = "\n".join(lines) + "\n"

    lines = [r"\begin{tabular}{@{}l l r r r r@{}}", r"\toprule",
             tex_row(["System", "Dev.", "Mean (SD)", "95\\% CI", "Corpus", "CER"]), r"\midrule"]
    names = [("w2v", "wav2vec 2.0"), ("tiny", "Whisper-tiny"), ("small", "Whisper-small"), ("medium", "Whisper-medium"),
             ("pipe", r"Whisper-small pipeline"), ("t5", "SpeechT5, capped")]
    for k, name in names:
        lines.append(tex_row([name, N[f"dev_{k}"], f"{N[f'wer_{k}']} ({nz(N[f'sd_{k}'])})",
                              f"{nz(N[f'cilo_{k}'])}--{nz(N[f'cihi_{k}'])}", N[f"cw_{k}"], N[f"cer_{k}"]]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_models.tex"] = "\n".join(lines) + "\n"

    lines = [r"\begin{tabular}{@{}l r r r r r@{}}", r"\toprule",
             tex_row(["Heard as", "w2v (13)", "w2v (14)", "Wh. gen.", "Wh. pipe", "SpeechT5"]),
             tex_row(["", "GPU", "CPU", "GPU (13)", "GPU (14)", "CPU (14)"]), r"\midrule"]
    order = [("2x", r"2$\times$, " + N["st_2x"]), ("1x", r"1$\times$"), ("s726", r"0.726$\times$, " + N["st_s726"]),
             ("s667", r"0.667$\times$, " + N["st_s667"]), ("s333", r"0.333$\times$, " + N["st_s333"])]
    for rk, label in order:
        cells = [label]
        for s in ("w13", "w14", "g13", "p14", "t14"):
            v = N.get(f"sp_{s}_{rk}")
            if v is None:
                cells.append("")
            elif rk == "1x":
                cells.append(v)
            else:
                cells.append(f"{v} ({N[f'worse_{s}_{rk}']})")
        lines.append(tex_row(cells))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_speed.tex"] = "\n".join(lines) + "\n"

    L = rows(RES / "longform.csv")
    lines = [r"\begin{tabular}{@{}r r r r r r r@{}}", r"\toprule",
             tex_row(["Chunk, s", "Batch", "Segm.", "Words", "Similarity", "``President''", "Time, s"]), r"\midrule"]
    for r in L:
        lines.append(tex_row([r["chunk_length_s"], r["batch_size"], r["num_segments"], r["total_words"],
                              d3(r["transcript_similarity_to_baseline"]), r["president_of_the_united_states"],
                              dec(r["inference_time_sec"], 1)]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_longform.tex"] = "\n".join(lines) + "\n"

    E5 = rows(RES / "exp5.csv")
    lines = [r"\begin{tabular}{@{}l l r r r r r@{}}", r"\toprule",
             tex_row(["Text", "Speaker", "Dur., s", "RMS", "Voiced", "Median F0", "Flatness"]), r"\midrule"]
    tname = {"llamas": "llamas", "hello_dog": "hello\\_dog", "banking_request": "banking"}
    for r in E5:
        # pYIN's median on the zero-vector clips is not a pitch (0 to 43% voiced, one at the 40 Hz floor): left out
        f0 = "" if r["median_f0_hz"] == "" or r["condition"] == "zero_vector" else dec(r["median_f0_hz"], 0)
        lines.append(tex_row([tname[r["text"]] if r["condition"] == "helper_embedding" else "",
                              "x-vector" if r["condition"] == "helper_embedding" else "zero",
                              d3(r["duration_sec"]), dec(r["rms"], 4), pct(float(r["voiced_share"])) + r"\%", f0,
                              d3(r["spectral_flatness"])]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_speecht5.tex"] = "\n".join(lines) + "\n"

    E7 = rows(RES / "exp7.csv")
    lines = [r"\begin{tabular}{@{}l r r r r r p{6.2cm}@{}}", r"\toprule",
             tex_row(["Condition", "Seed", "Dur., s", "Time, s", "Logged", "Spoken", "Whisper heard (rows with errors)"]),
             r"\midrule"]
    cond = {"plain": "7A plain", "expr": "7A expr", "strong_expr": "7A strong\\_expr",
            "no_preset": "7B no preset", "preset5": "7B preset 5", "preset6": "7B preset 6"}
    for r in E7:
        c = cond[r["prompt"] or r["voice"]]
        heard = r["heard"] if float(r["wer_spoken_words"]) > 0 else ""
        lines.append(tex_row([c, r["seed"], d3(r["duration_sec"]), dec(r["time_sec"], 1), d3(r["wer_logged"]),
                              d3(r["wer_spoken_words"]), "``" + heard + "''" if heard else ""]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_bark.tex"] = "\n".join(lines) + "\n"

    C = rows(RES / "exp7c_pairs.csv")
    lines = [r"\begin{tabular}{@{}l r r r r p{2.3cm}@{}}", r"\toprule",
             tex_row([r"Clip (seed 42)", r"\multicolumn{2}{c}{24 kHz header}", r"\multicolumn{2}{c}{16 kHz header}", ""]),
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             tex_row(["", "Dur., s", "WER", "Dur., s", "WER", "Heard at 16 kHz"]), r"\midrule"]
    cname = {"plain": "7A plain", "expr": "7A expr", "no_preset": "7B no preset", "preset5": "7B preset 5"}
    for key_ in ("plain", "expr", "no_preset", "preset5"):
        r = next(x for x in C if x["clip"] == key_)
        heard = "``" + r["heard_16000hz"] + "''" if float(r["wer_spoken_words_16000hz"]) > 0 and key_ != "expr" else ""
        lines.append(tex_row([cname[key_], d3(r["duration_sec_24000hz"]), d3(r["wer_spoken_words_24000hz"]),
                              d3(r["duration_sec_16000hz"]), d3(r["wer_spoken_words_16000hz"]), heard]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_header.tex"] = "\n".join(lines) + "\n"

    E8 = rows(RES / "exp8.csv")
    lines = [r"\begin{tabular}{@{}l l r r r p{2.5cm}@{}}", r"\toprule",
             tex_row(["System", "Text", "Dur., s", "Time, s", "WER", "Heard (errors only)"]), r"\midrule"]
    sname = {"speecht5": "SpeechT5", "mms_tts": "MMS-TTS", "bark_preset": "Bark"}
    prev = None
    for r in E8:
        heard = "``" + r["heard"] + "''" if float(r["wer"]) > 0 else ""
        lines.append(tex_row([sname[r["system"]] if r["system"] != prev else "", tname[r["text"]],
                              d3(r["duration_sec"]), dec(r["time_sec"], 2), d3(r["wer"]), heard]))
        prev = r["system"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_cross.tex"] = "\n".join(lines) + "\n"
    return T


def main():
    N = compute()[0]
    T = tables(N)
    lines = ["% Generated by make_numbers.py. Do not edit."]
    for k in sorted(N):
        name = "".join(c for c in k if c.isalnum() or c == "_")
        lines.append(f"\\expandafter\\def\\csname n@{name}\\endcsname{{{N[k]}}}")
    lines.append("\\newcommand{\\N}[1]{\\csname n@#1\\endcsname}")
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n")
    for fn, t in T.items():
        (PAPER / fn).write_text(t)


if __name__ == "__main__":
    main()
