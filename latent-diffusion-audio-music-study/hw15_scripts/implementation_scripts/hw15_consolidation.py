#!/usr/bin/env python3
"""
HW15 Step 6 — Cross-experiment consolidation and summary tables.

Reads the seven experiment CSVs under hw15_experiments/ and writes, in the
same folder:
  - consolidated_metrics.csv      every row of the seven CSVs, one table
  - summary_statistics.json       row, clip, audio-length, and timing counts
  - final_pipeline_comparison.csv one row per pipeline (Exp 2 to Exp 7 summaries)
  - sweep_summary.csv             Exp 2 to Exp 5: mean and spread per pipeline and setting
  - sweep_tests.csv               Exp 2 to Exp 5: tests across settings, per pipeline and metric

In sweep_tests.csv, eta_squared is the settings' share of the metric's variance
across the sweep's clips and seed_share_of_variance the seeds' share (the same
three seeds are used at every setting); epsilon and omega squared adjust the
settings' share for small samples. friedman_p_exact tests whether the settings
rank the same way within every seed. The *_holm columns adjust each p-value for
the 12 tests of the same metric (4 sweeps by 3 pipelines). With three seeds per
setting, the tests describe the data; they have little power.

Measures are spectral centroid (magnitude-weighted, Hz), waveform RMS (linear,
full scale = 1), and generation time. None of them measures audio quality or
agreement with the prompt.

Generation times come from the run that produced each row; the timestamp
column gives its date. Rows from different runs (for example MusicLDM's rerun)
were timed on different GPUs, so times are summarized per pipeline and run date.

Usage:
    python hw15_consolidation.py
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

from hw15_analysis_utils import friedman_exact_p, one_way_effect_sizes

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = PROJECT_ROOT / "hw15_experiments"

PIPELINES = ["audioldm2", "audioldm", "musicldm"]
DISPLAY = {"audioldm2": "AudioLDM 2", "audioldm": "AudioLDM", "musicldm": "MusicLDM"}

CSV_SOURCES = [
    ("group_a_audio_diffusion/exp1_baselines/exp1_baselines.csv", "exp1_baselines"),
    ("group_a_audio_diffusion/exp2_step_count/exp2_step_count.csv", "exp2_step_count"),
    ("group_a_audio_diffusion/exp3_guidance_scale/exp3_guidance_scale.csv", "exp3_guidance_scale"),
    ("group_a_audio_diffusion/exp4_prompt_variation/exp4_prompt_variation.csv", "exp4_prompt_variation"),
    ("group_b_duration_seed_cross/exp5_duration/exp5_duration.csv", "exp5_duration"),
    ("group_b_duration_seed_cross/exp6_seed_reproducibility/exp6_seed_reproducibility.csv", "exp6_seed_reproducibility"),
    ("group_b_duration_seed_cross/exp7_cross_pipeline/exp7_cross_pipeline.csv", "exp7_cross_pipeline"),
]

# Sweeps: experiment, the setting it varies, and whether the setting is numeric.
SWEEPS = [
    ("exp2_step_count", "num_inference_steps", True),
    ("exp3_guidance_scale", "guidance_scale", True),
    ("exp4_prompt_variation", "prompt_tag", False),
    ("exp5_duration", "audio_length_in_s", True),
]
METRICS = ["spectral_centroid_hz", "waveform_rms"]
SETTING_KEY = ["pipeline", "prompt", "num_inference_steps", "audio_length_in_s", "guidance_scale", "seed"]


def read_csv_file(path):
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(v, default=float("nan")):
    try:
        return float(v)
    except (ValueError, TypeError):
        return default


def setting_value(row, factor, numeric):
    return to_float(row[factor]) if numeric else row[factor]


def run_date(row):
    return (row.get("timestamp") or "")[:10]


def rows_by_experiment():
    return {label: read_csv_file(EXP_ROOT / rel) for rel, label in CSV_SOURCES}


def pipeline_rows(by_exp, pipeline):
    return [r for rows in by_exp.values() for r in rows if r["pipeline"] == pipeline]


def create_consolidated_csv(by_exp):
    """Merge all experiment CSVs into a single consolidated file."""
    all_headers = {"source_csv"}
    all_rows = []
    for rel_path, label in CSV_SOURCES:
        for row in by_exp[label]:
            row = dict(row)
            all_headers.update(row.keys())
            row["source_csv"] = rel_path
            all_rows.append(row)

    priority_cols = [
        "experiment", "sub_experiment", "script", "pipeline", "checkpoint",
        "prompt", "prompt_tag", "prompt_complexity",
        "num_inference_steps", "audio_length_in_s", "guidance_scale", "seed",
        "run_index", "output_audio_path", "output_spectrogram_path",
        "sample_rate", "waveform_samples", "waveform_duration_sec",
        "actual_vs_requested_duration_ratio",
        "waveform_rms", "spectral_centroid_hz", "generation_time_sec",
        "reused_from_experiment", "timestamp", "source_csv",
    ]
    ordered_cols = [c for c in priority_cols if c in all_headers]
    ordered_cols.extend(sorted(all_headers - set(ordered_cols)))

    with open(EXP_ROOT / "consolidated_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ordered_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"consolidated_metrics.csv: {len(all_rows)} rows, {len(ordered_cols)} columns")
    return all_rows


def distinct_settings(rows):
    """Rows with the same pipeline, prompt, steps, length, guidance, and seed are
    the same clip; rows without a seed are each counted as their own clip."""
    seen = {}
    for i, r in enumerate(rows):
        key = tuple(r.get(k, "") for k in SETTING_KEY)
        if r.get("seed", "") == "":
            key = key + (f"unseeded-{i}",)
        seen.setdefault(key, r)
    return list(seen.values())


def create_summary_statistics(by_exp, all_rows):
    distinct = distinct_settings(all_rows)
    gen_time = {}
    for p in PIPELINES:
        prow = [r for r in all_rows if r["pipeline"] == p]
        gen_time[p] = {
            "rows": len(prow),
            "run_dates": sorted(set(run_date(r) for r in prow)),
            "total_sec": round(sum(to_float(r["generation_time_sec"], 0.0) for r in prow), 2),
        }
    exp7_means = {}
    for p in PIPELINES:
        prow = [r for r in by_exp["exp7_cross_pipeline"] if r["pipeline"] == p]
        if prow:
            exp7_means[p] = {
                "rows": len(prow),
                "num_inference_steps": sorted(set(r["num_inference_steps"] for r in prow)),
                "guidance_scale": sorted(set(r["guidance_scale"] for r in prow)),
                "audio_length_in_s": sorted(set(r["audio_length_in_s"] for r in prow)),
                "mean_spectral_centroid_hz": round(float(np.mean([to_float(r["spectral_centroid_hz"]) for r in prow])), 1),
                "mean_rms": round(float(np.mean([to_float(r["waveform_rms"]) for r in prow])), 6),
                "mean_generation_time_sec": round(float(np.mean([to_float(r["generation_time_sec"]) for r in prow])), 2),
                "run_dates": sorted(set(run_date(r) for r in prow)),
            }
    summary = {
        "experiment_csvs": len(CSV_SOURCES),
        "rows": len(all_rows),
        "rows_by_experiment": {label: len(by_exp[label]) for _, label in CSV_SOURCES},
        "rows_by_pipeline": {p: sum(r["pipeline"] == p for r in all_rows) for p in PIPELINES},
        "distinct_settings": len(distinct),
        "distinct_settings_by_pipeline": {p: sum(r["pipeline"] == p for r in distinct) for p in PIPELINES},
        "audio_seconds_all_rows": round(sum(to_float(r["waveform_duration_sec"], 0.0) for r in all_rows), 2),
        "audio_seconds_distinct_settings": round(sum(to_float(r["waveform_duration_sec"], 0.0) for r in distinct), 2),
        "generation_time_by_pipeline": gen_time,
        "exp7_by_pipeline": exp7_means,
    }
    with open(EXP_ROOT / "summary_statistics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(f"summary_statistics.json: {summary['rows']} rows, {summary['distinct_settings']} distinct settings")
    return summary


def group_means(rows, factor, numeric, metric):
    groups = {}
    for r in rows:
        groups.setdefault(setting_value(r, factor, numeric), []).append(to_float(r[metric]))
    return {k: float(np.mean(v)) for k, v in groups.items()}


def create_pipeline_comparison(by_exp):
    out = []
    for p in PIPELINES:
        r2 = [r for r in by_exp["exp2_step_count"]
              if r["pipeline"] == p and int(to_float(r["num_inference_steps"])) == 100]
        g3 = group_means([r for r in by_exp["exp3_guidance_scale"] if r["pipeline"] == p],
                         "guidance_scale", True, "spectral_centroid_hz")
        g4 = group_means([r for r in by_exp["exp4_prompt_variation"] if r["pipeline"] == p],
                         "prompt_tag", False, "spectral_centroid_hz")
        r6 = [r for r in by_exp["exp6_seed_reproducibility"] if r["pipeline"] == p]
        run1 = [to_float(r["spectral_centroid_hz"]) for r in r6 if r["run_index"] == "1"]
        pairs = {}
        for r in r6:
            pairs.setdefault(r["seed"], []).append((r["waveform_samples"], r["waveform_rms"], r["spectral_centroid_hz"]))
        identical = sum(len(v) == 2 and v[0] == v[1] for v in pairs.values())
        r7 = [r for r in by_exp["exp7_cross_pipeline"] if r["pipeline"] == p]
        out.append({
            "pipeline": DISPLAY[p],
            "pipeline_id": p,
            "run_dates": " ".join(sorted(set(run_date(r) for r in pipeline_rows(by_exp, p)))),
            "spectral_centroid_100steps_hz": round(float(np.mean([to_float(r["spectral_centroid_hz"]) for r in r2])), 1),
            "runtime_100steps_sec": round(float(np.mean([to_float(r["generation_time_sec"]) for r in r2])), 2),
            "guidance_range_of_mean_centroid_hz": round(max(g3.values()) - min(g3.values()), 1),
            "prompt_range_of_mean_centroid_hz": round(max(g4.values()) - min(g4.values()), 1),
            "exp6_centroid_sd_across_seeds_pop_hz": round(float(np.std(run1)), 1),
            "exp6_centroid_sd_across_seeds_sample_hz": round(float(np.std(run1, ddof=1)), 1),
            "exp6_seeds_with_identical_metrics_in_both_runs": f"{identical} of {len(pairs)}",
            "exp7_steps": " ".join(sorted(set(r["num_inference_steps"] for r in r7))),
            "exp7_guidance_scale": " ".join(sorted(set(r["guidance_scale"] for r in r7))),
            "exp7_audio_length_in_s": " ".join(sorted(set(r["audio_length_in_s"] for r in r7))),
            "exp7_mean_centroid_hz": round(float(np.mean([to_float(r["spectral_centroid_hz"]) for r in r7])), 1),
            "exp7_mean_rms": round(float(np.mean([to_float(r["waveform_rms"]) for r in r7])), 4),
            "exp7_mean_runtime_sec": round(float(np.mean([to_float(r["generation_time_sec"]) for r in r7])), 2),
        })
    with open(EXP_ROOT / "final_pipeline_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        writer.writeheader()
        writer.writerows(out)
    print(f"final_pipeline_comparison.csv: {len(out)} rows")


def create_sweep_tables(by_exp):
    summary_rows, test_rows = [], []
    for exp, factor, numeric in SWEEPS:
        for p in PIPELINES:
            rows = [r for r in by_exp[exp] if r["pipeline"] == p]
            settings = sorted(set(setting_value(r, factor, numeric) for r in rows))
            seeds = sorted(set(r["seed"] for r in rows), key=int)
            for s in settings:
                cell = [r for r in rows if setting_value(r, factor, numeric) == s]
                c = np.array([to_float(r["spectral_centroid_hz"]) for r in cell])
                rms = np.array([to_float(r["waveform_rms"]) for r in cell])
                summary_rows.append({
                    "experiment": exp, "factor": factor, "pipeline": p, "setting": s, "n": len(cell),
                    "centroid_mean_hz": round(float(c.mean()), 2),
                    "centroid_sd_pop_hz": round(float(c.std()), 2),
                    "centroid_sd_sample_hz": round(float(c.std(ddof=1)), 2) if len(c) > 1 else "",
                    "rms_mean": round(float(rms.mean()), 6),
                    "rms_dbfs_of_mean": round(float(20 * np.log10(rms.mean())), 2),
                    "generation_time_mean_sec": round(float(np.mean([to_float(r["generation_time_sec"]) for r in cell])), 3),
                    "run_dates": " ".join(sorted(set(run_date(r) for r in cell))),
                })
            for metric in METRICS:
                # One row per seed, one column per setting.
                table = np.array([[to_float(next(r[metric] for r in rows
                                                  if r["seed"] == sd and setting_value(r, factor, numeric) == s))
                                   for s in settings] for sd in seeds])
                groups = [table[:, j] for j in range(len(settings))]
                eff = one_way_effect_sizes(groups)
                means = table.mean(axis=0)
                ss_tot = float(((table - table.mean()) ** 2).sum())
                ss_seed = float(table.shape[1] * ((table.mean(axis=1) - table.mean()) ** 2).sum())
                per_seed = ""
                if numeric:
                    per_seed = "; ".join(f"seed {sd}: {table[i, -1] - table[i, 0]:+.4g}" for i, sd in enumerate(seeds))
                test_rows.append({
                    "experiment": exp, "factor": factor, "pipeline": p, "metric": metric,
                    "settings": len(settings), "seeds": len(seeds),
                    "range_of_means": round(float(means.max() - means.min()), 4),
                    "change_first_to_last_setting_by_seed": per_seed,
                    "sd_between_means": round(eff["sd_between_means"], 4),
                    "sd_within_pooled": round(eff["sd_within_pooled"], 4),
                    "anova_p": float(f"{stats.f_oneway(*groups).pvalue:.4g}"),
                    "friedman_p_exact": float(f"{friedman_exact_p(table)['p']:.4g}"),
                    "eta_squared": round(eff["eta_squared"], 4),
                    "epsilon_squared": round(eff["epsilon_squared"], 4),
                    "omega_squared": round(eff["omega_squared"], 4),
                    "seed_share_of_variance": round(ss_seed / ss_tot, 4) if ss_tot > 0 else "",
                })
    # Holm adjustment within each metric's family of tests (one per sweep and pipeline).
    for metric in METRICS:
        fam = [r for r in test_rows if r["metric"] == metric]
        for col in ("anova_p", "friedman_p_exact"):
            order = sorted(range(len(fam)), key=lambda i: fam[i][col])
            running = 0.0
            for rank, i in enumerate(order):
                running = max(running, min(1.0, (len(fam) - rank) * fam[i][col]))
                fam[i][col + "_holm"] = float(f"{running:.4g}")
    for name, rows in (("sweep_summary.csv", summary_rows), ("sweep_tests.csv", test_rows)):
        with open(EXP_ROOT / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name}: {len(rows)} rows")


def main():
    by_exp = rows_by_experiment()
    all_rows = create_consolidated_csv(by_exp)
    create_summary_statistics(by_exp, all_rows)
    create_pipeline_comparison(by_exp)
    create_sweep_tables(by_exp)


if __name__ == "__main__":
    main()
