"""
Analysis of the MusicLDM rerun (CPU only; reads the results folder in place).

Reads a results folder written by musicldm_rerun.py and:
  1. re-reads every WAV and checks its sample count, length, RMS, spectral
     centroid, and sha256 against what the job logged;
  2. measures each clip: RMS in dBFS, peak, share of samples at |x| >= 0.99 and
     >= 0.9, BS.1770 integrated loudness (LUFS), share of 64 ms frames below
     -60 dBFS, and three structure indicators: variation of 32 ms frame RMS
     (coefficient of variation), pulse strength (highest onset-envelope
     autocorrelation at lags of 0.240 to 1.472 s, i.e. about 41 to 250 BPM), and mean
     spectral flatness;
  3. counts distinct clips (rows with the same settings should be identical);
  4. tabulates MusicLDM by experiment and setting, beside the April 2026 values
     and the unchanged AudioLDM 2 and AudioLDM values, with a one-way ANOVA
     across settings, a Friedman test blocked by seed (exact permutation
     p-value), and the between-setting share of centroid variance (eta, epsilon,
     and omega squared);
  5. compares the check clips: with against without the normalization fix,
     float16 against float32, and the unfixed clip against the April clip of
     the same setting (the test that the rerun's software and GPU reproduce the
     April run apart from the fix), and draws them (musicldm_fix_check.png);
  6. writes the seven experiment CSVs with MusicLDM's rows replaced by the
     rerun's rows; AudioLDM 2 and AudioLDM rows are copied unchanged. The
     replaced rows' output_audio_path is relative to hw15_experiments/
     (musicldm_rerun/audio/<clip>.wav).

The April 2026 experiment CSVs and WAVs are read from --original-audio (the
original run's hw15_experiments folder, read only).

The spectral centroid is the repository's compute_spectral_centroid
(magnitude-weighted, 64 ms Hann frames, hop 32 ms, mean over frames).

Usage:
  python musicldm_rerun_analysis.py --rerun RESULTS_DIR --original-audio DIR [--out DIR] [--merged-out DIR]
  python musicldm_rerun_analysis.py --selftest
"""

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io.wavfile as wavfile
import scipy.signal as signal
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hw15_analysis_utils import (  # noqa: E402
    compute_spectral_centroid,
    friedman_exact_p,
    one_way_effect_sizes,
)

SR = 16000
RERUN_DIR_NAME = "musicldm_rerun"   # where the rerun's record sits under hw15_experiments/
# Reproduction check: the unfixed rerun clip against the April clip of the same
# setting. Bit-identical output is not expected across GPU types and library
# builds; for scale, float16 against float32 on the same GPU gives a correlation
# of about 0.9996 and a difference of about 3% of the clip's RMS.
REPRO_MIN_CORRELATION = 0.99
REPRO_MAX_RELATIVE_DIFF = 0.05
EXPERIMENT_CSVS = [
    "group_a_audio_diffusion/exp1_baselines/exp1_baselines.csv",
    "group_a_audio_diffusion/exp2_step_count/exp2_step_count.csv",
    "group_a_audio_diffusion/exp3_guidance_scale/exp3_guidance_scale.csv",
    "group_a_audio_diffusion/exp4_prompt_variation/exp4_prompt_variation.csv",
    "group_b_duration_seed_cross/exp5_duration/exp5_duration.csv",
    "group_b_duration_seed_cross/exp6_seed_reproducibility/exp6_seed_reproducibility.csv",
    "group_b_duration_seed_cross/exp7_cross_pipeline/exp7_cross_pipeline.csv",
]
SWEEPS = [("exp2_step_count", "num_inference_steps"), ("exp3_guidance_scale", "guidance_scale"),
          ("exp4_prompt_variation", "prompt_tag"), ("exp5_duration", "audio_length_in_s")]
PIPELINES = ["audioldm2", "audioldm", "musicldm"]
DEFAULT_FIXED = "ga22d_exp2_steps10_seed42"          # default settings, seed 42, with the fix
CHECK_UNFIXED = "check_unfixed_default_seed42"
CHECK_FLOAT32 = "check_float32_default_seed42"


# ----------------------------------------------------------------------------- measures

def k_weighting(fs):
    """BS.1770 K-weighting filter coefficients (shelf, then high-pass) for sample rate fs."""
    G, Q, fc = 3.999843853973347, 0.7071752369554196, 1681.974450955533
    K = np.tan(np.pi * fc / fs)
    Vh = 10 ** (G / 20)
    Vb = Vh ** 0.4996667741545416
    a0 = 1 + K / Q + K * K
    b1 = [(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0]
    a1 = [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0]
    Q2, fc2 = 0.5003270373238773, 38.13547087602444
    K = np.tan(np.pi * fc2 / fs)
    b2 = [1, -2, 1]
    a2 = [1, 2 * (K * K - 1) / (1 + K / Q2 + K * K), (1 - K / Q2 + K * K) / (1 + K / Q2 + K * K)]
    return (b1, a1), (b2, a2)


def lufs(x, fs=SR):
    """BS.1770-4 integrated loudness of a mono signal: 400 ms blocks, 75% overlap,
    absolute gate at -70 LUFS, relative gate 10 LU below the gated mean."""
    (b1, a1), (b2, a2) = k_weighting(fs)
    y = signal.lfilter(b2, a2, signal.lfilter(b1, a1, x))
    blk, hop = int(0.4 * fs), int(0.1 * fs)
    if len(y) < blk:
        return float("nan")
    z = np.array([np.mean(y[i:i + blk] ** 2) for i in range(0, len(y) - blk + 1, hop)])
    level = -0.691 + 10 * np.log10(z + 1e-20)
    z1 = z[level > -70]
    if len(z1) == 0:
        return float("-inf")
    rel = -0.691 + 10 * np.log10(z1.mean()) - 10
    z2 = z1[(-0.691 + 10 * np.log10(z1)) > rel]
    return float(-0.691 + 10 * np.log10(z2.mean()))


def structure(x):
    """Frame-RMS coefficient of variation, pulse strength, and mean spectral flatness."""
    import librosa
    x = x.astype(np.float32)
    fr = librosa.feature.rms(y=x, frame_length=512, hop_length=256)[0]
    cv = float(np.std(fr) / np.mean(fr)) if np.mean(fr) > 0 else float("nan")
    oenv = librosa.onset.onset_strength(y=x, sr=SR, hop_length=256)
    oenv = oenv - oenv.mean()
    ac = np.correlate(oenv, oenv, "full")[len(oenv) - 1:]
    ac = ac / ac[0] if ac[0] > 0 else ac
    # Frames 15 to 92 of 16 ms: lags of 0.240 to 1.472 s (about 41 to 250 BPM)
    lo, hi = int(0.25 * SR / 256), int(1.5 * SR / 256)
    pulse = float(ac[lo:hi].max()) if len(ac) > hi else float("nan")
    flat = float(np.mean(librosa.feature.spectral_flatness(y=x, n_fft=1024, hop_length=512)))
    return cv, pulse, flat


def measure(x):
    """All per-clip measures for a float waveform at 16 kHz."""
    xd = x.astype(np.float64)
    rms = float(np.sqrt(np.mean(xd ** 2)))
    peak = float(np.max(np.abs(xd))) if len(xd) else 0.0
    n_fft, hop = 1024, 512
    nfr = 1 + (len(xd) - n_fft) // hop
    quiet = float("nan")
    if nfr > 0:
        idx = np.arange(n_fft)[None, :] + hop * np.arange(nfr)[:, None]
        quiet = float(np.mean(np.sqrt(np.mean(xd[idx] ** 2, axis=1)) < 1e-3))
    cv, pulse, flat = structure(x)
    return {
        "samples": int(len(xd)), "duration_sec": len(xd) / SR, "rms": rms,
        "rms_dbfs": 20 * np.log10(rms) if rms > 0 else float("-inf"), "peak": peak,
        "frac_ge_099": float(np.mean(np.abs(xd) >= 0.99)), "frac_ge_09": float(np.mean(np.abs(xd) >= 0.9)),
        "lufs": lufs(xd), "quiet_frac": quiet, "centroid_hz": compute_spectral_centroid(x, SR),
        "rms_cv": cv, "pulse": pulse, "flatness": flat,
    }


def read_wav(path):
    sr, x = wavfile.read(path)
    if sr != SR:
        raise ValueError(f"{path}: sample rate {sr}, expected {SR}")
    if x.dtype != np.float32:
        raise ValueError(f"{path}: dtype {x.dtype}, expected float32")
    return x


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compare(a, b):
    """Waveform agreement of two clips: correlation and RMS of the difference relative to b."""
    n = min(len(a), len(b))
    a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
    diff = float(np.sqrt(np.mean((a - b) ** 2)))
    rb = float(np.sqrt(np.mean(b ** 2)))
    corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")
    return {"identical": bool(np.array_equal(a, b)), "correlation": corr, "rms_of_difference": diff,
            "rms_of_difference_relative": diff / rb if rb > 0 else float("nan")}


# ----------------------------------------------------------------------------- tables

def md_table(df, floatfmt=None):
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join([df.index.name or ""] + [str(c) for c in cols]) + " |",
           "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = [str(idx)]
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else format(v, floatfmt.get(c, ".3f")))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def sweep_tests(d, factor):
    """Spectral centroid across a sweep's settings: one-way ANOVA, Friedman
    blocked by seed (exact permutation p), and eta, epsilon, and omega squared."""
    groups = [g["spectral_centroid_hz"].values for _, g in d.groupby(factor)]
    res = {"anova_p": float("nan"), "friedman_p_exact": float("nan"), "eta_squared": float("nan"),
           "epsilon_squared": float("nan"), "omega_squared": float("nan")}
    if len(groups) >= 2 and all(len(g) >= 2 for g in groups):
        res["anova_p"] = float(stats.f_oneway(*groups).pvalue)
        eff = one_way_effect_sizes(groups)
        for k in ("eta_squared", "epsilon_squared", "omega_squared"):
            res[k] = eff[k]
    piv = d.pivot_table(index="seed", columns=factor, values="spectral_centroid_hz")
    if piv.shape[1] >= 3 and piv.shape[0] >= 2 and not piv.isna().any().any():
        res["friedman_p_exact"] = friedman_exact_p(piv.values)["p"]
    return res


def tests_line(t):
    return (f"ANOVA p = {t['anova_p']:.3g}, Friedman (seed-blocked, exact) p = {t['friedman_p_exact']:.2g}, "
            f"eta squared = {t['eta_squared']:.2f}, omega squared = {t['omega_squared']:.2f}")


def load_original_csvs(original):
    """The April 2026 experiment CSVs from the original run's hw15_experiments folder."""
    frames = []
    for rel in EXPERIMENT_CSVS:
        df = pd.read_csv(Path(original) / rel)
        df["csv"] = rel
        df["label"] = [Path(p).stem for p in df["output_audio_path"]]
        if "prompt_tag" not in df:
            df["prompt_tag"] = "techno_baseline"
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def write_merged_csvs(rerun, original, dest_root):
    """The seven experiment CSVs (April layout and columns) with MusicLDM's rows
    taken from the rerun, written under dest_root."""
    new_rows = {}
    for f in (rerun / "csv").glob("*.csv"):
        with open(f, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                new_rows[Path(row["output_audio_path"]).stem] = row
    replaced = 0
    for rel in EXPERIMENT_CSVS:
        with open(Path(original) / rel, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            header, rows = reader.fieldnames, list(reader)
        dest = Path(dest_root) / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=header)
            w.writeheader()
            for row in rows:
                if row["pipeline"] == "musicldm":
                    label = Path(row["output_audio_path"]).stem
                    if label not in new_rows:
                        raise ValueError(f"{rel}: no rerun row for {label}")
                    row = {k: new_rows[label].get(k, "") for k in header}
                    row["output_audio_path"] = f"{RERUN_DIR_NAME}/{new_rows[label]['output_audio_path']}"
                    replaced += 1
                w.writerow(row)
    return replaced


def draw_check_figure(rerun, d, april_wavs, path):
    """Spectrogram and waveform of the default clip (seed 42) without and with
    the fix, and of the guidance 7.5 clip (seed 42) from April and from the rerun."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = []
    if CHECK_UNFIXED in d.index and DEFAULT_FIXED in d.index:
        pairs.append(("Default settings, seed 42",
                      ("without normalization (rerun)", read_wav(rerun / d.loc[CHECK_UNFIXED, "audio_file"])),
                      ("with normalization (rerun)", read_wav(rerun / d.loc[DEFAULT_FIXED, "audio_file"]))))
    g75 = "ga22d_exp3_guidance7p5_seed42"
    if g75 in d.index and g75 in april_wavs:
        pairs.append(("Guidance 7.5, seed 42",
                      ("without normalization (April 2026)", april_wavs[g75]),
                      ("with normalization (rerun)", read_wav(rerun / d.loc[g75, "audio_file"]))))
    if not pairs:
        return False
    fig, axes = plt.subplots(2 * len(pairs), 2, figsize=(10, 3.6 * len(pairs)), layout="constrained",
                             gridspec_kw={"height_ratios": [2.2, 1] * len(pairs)}, squeeze=False)
    for i, (setting, *clips) in enumerate(pairs):
        for j, (name, x) in enumerate(clips):
            m = measure(x)
            ax_s, ax_w = axes[2 * i][j], axes[2 * i + 1][j]
            ax_s.specgram(x, Fs=SR, NFFT=1024, noverlap=512, cmap="magma", vmin=-120, vmax=-20)
            ax_s.set_title(f"{setting}: {name}\nRMS {m['rms_dbfs']:.1f} dBFS, "
                           f"{100 * m['frac_ge_099']:.1f}% of samples at |x| >= 0.99", fontsize=9)
            ax_s.set_ylabel("Frequency (Hz)", fontsize=8)
            ax_s.tick_params(labelbottom=False)
            t = np.arange(len(x)) / SR
            ax_w.plot(t, x, linewidth=0.3, color="black")
            ax_w.set_ylim(-1.05, 1.05)
            ax_w.set_xlim(0, t[-1])
            ax_w.set_ylabel("Amplitude", fontsize=8)
            ax_w.set_xlabel("Time (s)", fontsize=8)
    fig.suptitle("MusicLDM: CLAP text embedding without and with L2 normalization", fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def analyze(rerun, out, original_audio, merged_out=None):
    rerun, out, original_audio = Path(rerun), Path(out), Path(original_audio)
    merged_out = Path(merged_out) if merged_out else out / "merged_csvs"
    out.mkdir(parents=True, exist_ok=True)
    units = pd.read_csv(rerun / "all_units.csv")
    report = {"rerun": rerun.name, "units": int(len(units))}

    # 1 and 2: re-read every WAV, check the logged values, measure.
    rows, mismatches = [], []
    for _, u in units.iterrows():
        path = rerun / u["audio_file"]
        x = read_wav(path)
        m = measure(x)
        checks = {
            "samples": m["samples"] == u["waveform_samples"],
            "duration": round(m["duration_sec"], 4) == round(float(u["waveform_duration_sec"]), 4),
            "rms": abs(round(m["rms"], 6) - float(u["waveform_rms"])) < 5e-7,
            "centroid": abs(round(m["centroid_hz"], 2) - float(u["spectral_centroid_hz"])) < 0.006,
            "sha256": sha256_file(path) == u["wav_sha256"],
        }
        if not all(checks.values()):
            mismatches.append({"label": u["label"], **{k: v for k, v in checks.items() if not v}})
        rows.append({"label": u["label"], **m})
    meas = pd.DataFrame(rows).set_index("label")
    d = units.set_index("label").join(meas)
    d.to_csv(out / "per_clip.csv")
    report["wav_checks"] = {"clips": int(len(d)), "all_match": not mismatches, "mismatches": mismatches}

    # 3: distinct clips.
    cfg = d[d["csv"].notna()]
    key = ["prompt", "num_inference_steps", "audio_length_in_s", "guidance_scale", "seed"]
    by_setting = cfg.groupby(key)["wav_sha256"].nunique()
    report["distinct"] = {
        "rows": int(len(cfg)), "distinct_wavs": int(cfg["wav_sha256"].nunique()),
        "distinct_settings": int(len(by_setting)),
        "settings_with_more_than_one_wav": int((by_setting > 1).sum()),
    }
    e6 = cfg[cfg["experiment"] == "exp6_seed_reproducibility"]
    report["exp6_pairs_identical"] = {int(s): bool(g["wav_sha256"].nunique() == 1) for s, g in e6.groupby("seed")}
    distinct = cfg.drop_duplicates("wav_sha256")

    # The April clips of all three pipelines, measured the same way.
    orig = load_original_csvs(original_audio)
    arows, april_wavs = [], {}
    for _, r in orig.iterrows():
        p = original_audio / Path(r["csv"]).parent / "audio" / Path(r["output_audio_path"]).name
        if not p.exists():
            raise FileNotFoundError(f"April clip not found: {p}")
        x = read_wav(p)
        if r["pipeline"] == "musicldm":
            april_wavs[r["label"]] = x
        arows.append({"label": r["label"], "pipeline": r["pipeline"], "sha": sha256_file(p), **measure(x)})
    april_all = pd.DataFrame(arows)
    april_all.drop_duplicates("sha").to_csv(out / "april_per_clip.csv", index=False)
    april_by_label = april_all.drop_duplicates("label").set_index("label")
    orig = orig.join(april_by_label[["frac_ge_099", "pulse", "lufs"]], on="label")

    # 4: tables.
    md = [f"# MusicLDM rerun analysis\n\nResults folder: `{rerun.name}`. April 2026 values: the original "
          f"run's experiment CSVs and WAVs.\n",
          f"- WAVs re-read: {len(d)}; logged values reproduced: {'all' if not mismatches else len(d) - len(mismatches)}",
          f"- MusicLDM rows: {report['distinct']['rows']}; distinct WAVs {report['distinct']['distinct_wavs']} "
          f"for {report['distinct']['distinct_settings']} distinct settings; settings with more than one WAV: "
          f"{report['distinct']['settings_with_more_than_one_wav']}",
          f"- Exp 6 run pairs identical, by seed: {report['exp6_pairs_identical']}", ""]
    sweep_report = {}
    for exp, factor in SWEEPS:
        new = cfg[cfg["experiment"] == exp]
        if new.empty:
            continue
        g = new.groupby(factor)
        t = pd.DataFrame({
            "centroid_hz": g["spectral_centroid_hz"].mean(),
            "centroid_sd_pop": g["spectral_centroid_hz"].std(ddof=0),
            "rms": g["waveform_rms"].mean(), "lufs": g["lufs"].mean(),
            "max_frac_ge_099": g["frac_ge_099"].max(), "pulse": g["pulse"].mean(),
            "time_s": g["generation_time_sec"].mean(),
        })
        o = orig[(orig["experiment"] == exp)]
        om = o[o["pipeline"] == "musicldm"].groupby(factor)
        t["april_musicldm_centroid"] = om["spectral_centroid_hz"].mean()
        t["april_musicldm_rms"] = om["waveform_rms"].mean()
        t["april_musicldm_max_frac_ge_099"] = om["frac_ge_099"].max()
        t["april_musicldm_pulse"] = om["pulse"].mean()
        for p, name in (("audioldm2", "audioldm2_centroid"), ("audioldm", "audioldm_centroid")):
            t[name] = o[o["pipeline"] == p].groupby(factor)["spectral_centroid_hz"].mean()
        t.index.name = factor
        tests = sweep_tests(new, factor)
        tests_april = sweep_tests(o[o["pipeline"] == "musicldm"], factor)
        sweep_report[exp] = {"tests_rerun": tests, "tests_april": tests_april}
        md += [f"## {exp}: MusicLDM by {factor}\n",
               md_table(t, {"rms": ".4f", "april_musicldm_rms": ".4f", "max_frac_ge_099": ".3f",
                            "april_musicldm_max_frac_ge_099": ".3f", "pulse": ".2f", "april_musicldm_pulse": ".2f",
                            "lufs": ".1f", "time_s": ".2f"}),
               "", f"Rerun centroid: {tests_line(tests)}.", "",
               f"April centroid: {tests_line(tests_april)}.", ""]
    report["sweeps"] = sweep_report
    for exp in ("exp1_baselines", "exp6_seed_reproducibility", "exp7_cross_pipeline"):
        sub = cfg[cfg["experiment"] == exp][["prompt_tag", "num_inference_steps", "guidance_scale", "seed",
                                              "waveform_rms", "original_waveform_rms", "spectral_centroid_hz",
                                              "original_spectral_centroid_hz", "lufs", "frac_ge_099", "pulse",
                                              "generation_time_sec"]]
        if not sub.empty:
            md += [f"## {exp}: MusicLDM rows\n", md_table(sub), ""]

    # Level, loudness, and structure over distinct rerun clips.
    lv = distinct[["rms_dbfs", "lufs", "peak", "frac_ge_099", "quiet_frac", "pulse", "rms_cv", "flatness"]]
    summ = pd.DataFrame({"median": lv.median(), "min": lv.min(), "max": lv.max()})
    summ.index.name = "measure (distinct rerun clips)"
    md += ["## Level, loudness, and structure (MusicLDM rerun, distinct clips)\n", md_table(summ), ""]

    # 5: checks.
    checks = {}
    have = set(d.index)
    for a, b, name in ((CHECK_UNFIXED, DEFAULT_FIXED, "unfixed_vs_fixed"),
                       (CHECK_FLOAT32, DEFAULT_FIXED, "float32_vs_float16")):
        if a in have and b in have:
            checks[name] = compare(read_wav(rerun / d.loc[a, "audio_file"]), read_wav(rerun / d.loc[b, "audio_file"]))
    cols = ["rms", "rms_dbfs", "lufs", "peak", "frac_ge_099", "frac_ge_09", "centroid_hz", "pulse", "rms_cv"]
    ct = d.loc[[x for x in (DEFAULT_FIXED, CHECK_UNFIXED, CHECK_FLOAT32) if x in have], cols].copy()
    xa = april_wavs[DEFAULT_FIXED]
    ct.loc["april_" + DEFAULT_FIXED] = pd.Series(measure(xa))[cols]
    if CHECK_UNFIXED in have:
        checks["unfixed_rerun_vs_april"] = compare(read_wav(rerun / d.loc[CHECK_UNFIXED, "audio_file"]), xa)
    checks["fixed_rerun_vs_april"] = compare(read_wav(rerun / d.loc[DEFAULT_FIXED, "audio_file"]), xa)
    ct.index.name = "clip (default settings, seed 42)"
    md += ["## Check clips\n", md_table(ct, {"rms": ".4f", "lufs": ".1f", "rms_dbfs": ".1f", "centroid_hz": ".0f",
                                              "frac_ge_099": ".3f", "frac_ge_09": ".3f", "pulse": ".2f",
                                              "rms_cv": ".2f"}), ""]
    for name, c in checks.items():
        md.append(f"- {name}: identical {c['identical']}, correlation {c['correlation']:.4f}, "
                  f"RMS of difference {c['rms_of_difference']:.4g} ({c['rms_of_difference_relative']:.3g} of the second clip's RMS)")
    repro = checks.get("unfixed_rerun_vs_april")
    report["reproduction_check"] = {
        "min_correlation": REPRO_MIN_CORRELATION, "max_relative_difference": REPRO_MAX_RELATIVE_DIFF,
        "passed": bool(repro is not None and repro["correlation"] >= REPRO_MIN_CORRELATION
                       and repro["rms_of_difference_relative"] <= REPRO_MAX_RELATIVE_DIFF),
    }
    if repro is not None:
        md += ["", f"Reproduction check (unfixed rerun clip against the April clip of the same setting; passes at "
                   f"correlation >= {REPRO_MIN_CORRELATION} and a difference of at most "
                   f"{REPRO_MAX_RELATIVE_DIFF:.0%} of the April clip's RMS): correlation {repro['correlation']:.4f}, "
                   f"difference {repro['rms_of_difference_relative']:.1%}, "
                   f"{'passed' if report['reproduction_check']['passed'] else 'FAILED'}."]
    report["checks"] = checks
    if draw_check_figure(rerun, d, april_wavs, out / "musicldm_fix_check.png"):
        md += ["", "Figure: `musicldm_fix_check.png` (default clip without and with the fix; guidance 7.5 clip "
                   "from April and from the rerun; seed 42)."]

    # Cross-pipeline level table: April clips, MusicLDM rerun last.
    a = april_all.drop_duplicates("sha")
    g = a.groupby("pipeline")
    at = pd.DataFrame({"clips": g.size(), "lufs_median": g["lufs"].median(),
                       "rms_dbfs_mean": g["rms_dbfs"].mean(), "max_frac_ge_099": g["frac_ge_099"].max(),
                       "pulse_median": g["pulse"].median(), "rms_cv_median": g["rms_cv"].median()})
    at.loc["musicldm (rerun)"] = [len(distinct), distinct["lufs"].median(), distinct["rms_dbfs"].mean(),
                                  distinct["frac_ge_099"].max(), distinct["pulse"].median(),
                                  distinct["rms_cv"].median()]
    at["clips"] = at["clips"].astype(int)
    at.index.name = "pipeline (distinct clips)"
    md += ["", "## Level and structure by pipeline (April clips; MusicLDM rerun last)\n",
           md_table(at, {"clips": ".0f"}), ""]

    # 6: merged CSVs.
    report["merged_csv_rows_replaced"] = write_merged_csvs(rerun, original_audio, merged_out)
    md.append(f"\nMerged experiment CSVs: MusicLDM rows from the rerun, {report['merged_csv_rows_replaced']} "
              f"rows replaced.")
    (out / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(out / "report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, default=float)
    return report


# ----------------------------------------------------------------------------- self-test

def selftest():
    """Check the measures on synthetic signals with known answers."""
    t5 = np.arange(SR * 5) / SR
    rng = np.random.default_rng(0)
    results = {}

    def expect(name, value, lo, hi):
        ok = lo <= value <= hi
        results[name] = (round(float(value), 4), lo, hi, ok)
        return ok

    sine = np.sin(2 * np.pi * 997 * t5).astype(np.float32)
    expect("LUFS, 997 Hz sine at full scale (about -3.01)", lufs(sine.astype(np.float64)), -3.1, -2.9)
    expect("LUFS, same sine at 0.1 (about -23.01)", lufs(0.1 * sine.astype(np.float64)), -23.1, -22.9)
    tone = np.sin(2 * np.pi * 1000 * t5).astype(np.float32) * 0.5
    expect("centroid, 1 kHz tone (Hz)", measure(tone)["centroid_hz"], 950, 1050)
    clipped = np.clip(3 * np.sin(2 * np.pi * 220 * t5), -1, 1).astype(np.float32)
    expect("share of samples at |x| >= 0.99, sine x3 clipped", measure(clipped)["frac_ge_099"], 0.7, 0.9)
    clicks = (0.01 * rng.standard_normal(len(t5))).astype(np.float32)
    for k in range(0, len(t5), SR // 2):                      # 120 BPM
        clicks[k:k + 200] += np.hanning(200).astype(np.float32) * 0.8
    m_clicks = measure(clicks)
    noise = (0.2 * rng.standard_normal(len(t5))).astype(np.float32)
    m_noise = measure(noise)
    expect("pulse, 120 BPM click train", m_clicks["pulse"], 0.5, 1.01)
    expect("pulse, white noise", m_noise["pulse"], -1, 0.3)
    expect("spectral flatness, white noise", m_noise["flatness"], 0.3, 1.0)
    gaps = noise.copy()
    gaps[(t5 % 1.0) >= 0.5] = 0.0                            # silent half of every second
    expect("share of quiet 64 ms frames, half silence", measure(gaps)["quiet_frac"], 0.4, 0.55)
    c = compare(noise, noise)
    expect("compare: identical clips, correlation", c["correlation"], 0.9999, 1.0001)
    ok = all(v[3] for v in results.values())
    for name, (v, lo, hi, good) in results.items():
        print(f"{'ok  ' if good else 'FAIL'} {name}: {v} (expected {lo} to {hi})")

    # Round trip through WAV files and the logged-value checks used by analyze().
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "clip.wav"
        wavfile.write(p, SR, clicks)
        x = read_wav(p)
        same = np.array_equal(x, clicks)
        print(f"{'ok  ' if same else 'FAIL'} float32 WAV round trip is exact")
        ok = ok and same
    print("selftest:", "passed" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rerun", help="results folder written by musicldm_rerun.py")
    ap.add_argument("--original-audio", help="the April 2026 hw15_experiments folder holding the original "
                                             "experiment CSVs and WAVs (read only)")
    ap.add_argument("--out", help="analysis output folder (default: RERUN/analysis)")
    ap.add_argument("--merged-out", help="folder for the merged experiment CSVs, in the hw15_experiments layout "
                                         "(default: OUT/merged_csvs)")
    ap.add_argument("--selftest", action="store_true", help="check the measures on synthetic signals")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.rerun or not args.original_audio:
        ap.error("--rerun and --original-audio are required unless --selftest is given")
    out = Path(args.out) if args.out else Path(args.rerun) / "analysis"
    report = analyze(args.rerun, out, args.original_audio, args.merged_out)
    print(json.dumps({k: report[k] for k in ("units", "wav_checks", "distinct", "exp6_pairs_identical",
                                             "reproduction_check", "merged_csv_rows_replaced")},
                     indent=1, default=float))
    print(f"tables: {out / 'tables.md'}")


if __name__ == "__main__":
    main()
