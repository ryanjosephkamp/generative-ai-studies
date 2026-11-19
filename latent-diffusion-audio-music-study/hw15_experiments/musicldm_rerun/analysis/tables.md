# MusicLDM rerun analysis

Results folder: `musicldm`. April 2026 values: the original run's experiment CSVs and WAVs.

- WAVs re-read: 72; logged values reproduced: all
- MusicLDM rows: 70; distinct WAVs 55 for 55 distinct settings; settings with more than one WAV: 0
- Exp 6 run pairs identical, by seed: {42: True, 123: True, 456: True}

## exp2_step_count: MusicLDM by num_inference_steps

| num_inference_steps | centroid_hz | centroid_sd_pop | rms | lufs | max_frac_ge_099 | pulse | time_s | april_musicldm_centroid | april_musicldm_rms | april_musicldm_max_frac_ge_099 | april_musicldm_pulse | audioldm2_centroid | audioldm_centroid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 1420.493 | 330.621 | 0.1050 | -21.2 | 0.000 | 0.30 | 0.32 | 1756.177 | 0.2412 | 0.000 | 0.10 | 2391.287 | 4083.770 |
| 25 | 1446.310 | 387.342 | 0.1179 | -20.2 | 0.000 | 0.31 | 0.74 | 1841.243 | 0.2807 | 0.000 | 0.10 | 2377.583 | 3991.953 |
| 50 | 1459.283 | 401.805 | 0.1229 | -19.8 | 0.000 | 0.31 | 1.42 | 1859.850 | 0.2970 | 0.000 | 0.10 | 2377.903 | 3979.647 |
| 100 | 1465.217 | 409.618 | 0.1255 | -19.6 | 0.000 | 0.30 | 2.79 | 1869.697 | 0.3049 | 0.000 | 0.10 | 2375.280 | 3967.970 |
| 200 | 1469.400 | 416.684 | 0.1275 | -19.5 | 0.000 | 0.30 | 5.52 | 1874.593 | 0.3089 | 0.000 | 0.10 | 2381.817 | 3954.340 |

Rerun centroid: ANOVA p = 1, Friedman (seed-blocked, exact) p = 0.91, eta squared = 0.00, omega squared = -0.36.

April centroid: ANOVA p = 0.93, Friedman (seed-blocked, exact) p = 6.9e-05, eta squared = 0.08, omega squared = -0.27.

## exp3_guidance_scale: MusicLDM by guidance_scale

| guidance_scale | centroid_hz | centroid_sd_pop | rms | lufs | max_frac_ge_099 | pulse | time_s | april_musicldm_centroid | april_musicldm_rms | april_musicldm_max_frac_ge_099 | april_musicldm_pulse | audioldm2_centroid | audioldm_centroid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 1488.647 | 336.614 | 0.0920 | -22.3 | 0.000 | 0.18 | 0.34 | 1739.177 | 0.1275 | 0.000 | 0.10 | 1808.927 | 3512.880 |
| 2.0 | 1420.493 | 330.621 | 0.1050 | -21.2 | 0.000 | 0.30 | 0.32 | 1756.177 | 0.2412 | 0.000 | 0.10 | 2211.510 | 3891.803 |
| 3.5 | 1374.380 | 330.608 | 0.1266 | -19.7 | 0.000 | 0.30 | 0.32 | 1629.660 | 0.4407 | 0.000 | 0.11 | 2375.280 | 3971.227 |
| 5.0 | 1356.867 | 335.403 | 0.1478 | -18.3 | 0.000 | 0.34 | 0.32 | 1467.090 | 0.6381 | 0.009 | 0.12 | 2423.957 | 3981.597 |
| 7.5 | 1377.107 | 329.570 | 0.1830 | -16.4 | 0.000 | 0.37 | 0.32 | 1374.540 | 0.7778 | 0.167 | 0.17 | 2420.133 | 4203.160 |

Rerun centroid: ANOVA p = 0.994, Friedman (seed-blocked, exact) p = 0.015, eta squared = 0.02, omega squared = -0.34.

April centroid: ANOVA p = 0.109, Friedman (seed-blocked, exact) p = 0.015, eta squared = 0.50, omega squared = 0.29.

## exp4_prompt_variation: MusicLDM by prompt_tag

| prompt_tag | centroid_hz | centroid_sd_pop | rms | lufs | max_frac_ge_099 | pulse | time_s | april_musicldm_centroid | april_musicldm_rms | april_musicldm_max_frac_ge_099 | april_musicldm_pulse | audioldm2_centroid | audioldm_centroid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ambient_synth | 1379.990 | 284.053 | 0.0966 | -21.7 | 0.000 | 0.26 | 0.32 | 1552.443 | 0.2163 | 0.000 | 0.09 | 387.270 | 2706.397 |
| jazz_piano | 1412.467 | 301.207 | 0.0983 | -21.7 | 0.000 | 0.18 | 0.32 | 1757.533 | 0.1931 | 0.000 | 0.13 | 601.063 | 3740.477 |
| rock_guitar | 1413.230 | 329.877 | 0.1023 | -21.1 | 0.000 | 0.25 | 0.32 | 1496.443 | 0.2281 | 0.000 | 0.12 | 2143.927 | 2053.553 |
| simple_music | 1238.440 | 228.141 | 0.0671 | -25.4 | 0.000 | 0.27 | 0.32 | 890.670 | 0.0298 | 0.000 | 0.18 | 1875.593 | 1972.593 |
| techno_baseline | 1420.493 | 330.621 | 0.1050 | -21.2 | 0.000 | 0.30 | 0.32 | 1756.177 | 0.2412 | 0.000 | 0.10 | 2375.280 | 3967.970 |

Rerun centroid: ANOVA p = 0.966, Friedman (seed-blocked, exact) p = 0.12, eta squared = 0.05, omega squared = -0.30.

April centroid: ANOVA p = 0.00136, Friedman (seed-blocked, exact) p = 0.0009, eta squared = 0.81, omega squared = 0.72.

## exp5_duration: MusicLDM by audio_length_in_s

| audio_length_in_s | centroid_hz | centroid_sd_pop | rms | lufs | max_frac_ge_099 | pulse | time_s | april_musicldm_centroid | april_musicldm_rms | april_musicldm_max_frac_ge_099 | april_musicldm_pulse | audioldm2_centroid | audioldm_centroid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.5 | 1787.063 | 412.364 | 0.0983 | -20.2 | 0.000 | 0.31 | 0.37 | 1860.170 | 0.2264 | 0.000 | 0.14 | 2571.817 | 3440.147 |
| 5.0 | 1420.493 | 330.621 | 0.1050 | -21.2 | 0.000 | 0.30 | 0.32 | 1756.177 | 0.2412 | 0.000 | 0.10 | 2523.140 | 3967.970 |
| 10.0 | 1606.707 | 607.295 | 0.0951 | -21.9 | 0.000 | 0.38 | 0.40 | 1914.477 | 0.2522 | 0.000 | 0.06 | 2375.280 | 4160.340 |
| 15.0 | 1498.667 | 198.267 | 0.0967 | -21.9 | 0.000 | 0.14 | 0.41 | 1790.177 | 0.2535 | 0.000 | 0.06 | 2548.570 | 4398.187 |
| 20.0 | 1286.210 | 117.128 | 0.0777 | -23.8 | 0.000 | 0.08 | 0.44 | 1803.443 | 0.2456 | 0.000 | 0.08 | 2606.933 | 4304.157 |

Rerun centroid: ANOVA p = 0.728, Friedman (seed-blocked, exact) p = 0.91, eta squared = 0.17, omega squared = -0.15.

April centroid: ANOVA p = 0.786, Friedman (seed-blocked, exact) p = 0.97, eta squared = 0.15, omega squared = -0.18.

## exp1_baselines: MusicLDM rows

| label | prompt_tag | num_inference_steps | guidance_scale | seed | waveform_rms | original_waveform_rms | spectral_centroid_hz | original_spectral_centroid_hz | lufs | frac_ge_099 | pulse | generation_time_sec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ga22d_exp1_baseline | techno_baseline | 10 | 2.000 | 0 | 0.092 | 0.335 | 1378.020 |  | -21.937 | 0.000 | 0.268 | 0.323 |

## exp6_seed_reproducibility: MusicLDM rows

| label | prompt_tag | num_inference_steps | guidance_scale | seed | waveform_rms | original_waveform_rms | spectral_centroid_hz | original_spectral_centroid_hz | lufs | frac_ge_099 | pulse | generation_time_sec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ga22d_exp6_seed42_run1 | techno_baseline | 10 | 2.000 | 42 | 0.105 | 0.253 | 1525.490 | 1890.690 | -20.759 | 0.000 | 0.248 | 0.323 |
| ga22d_exp6_seed42_run2 | techno_baseline | 10 | 2.000 | 42 | 0.105 | 0.253 | 1525.490 | 1890.690 | -20.759 | 0.000 | 0.248 | 0.322 |
| ga22d_exp6_seed123_run1 | techno_baseline | 10 | 2.000 | 123 | 0.073 | 0.203 | 973.410 | 1493.170 | -23.553 | 0.000 | 0.141 | 0.321 |
| ga22d_exp6_seed123_run2 | techno_baseline | 10 | 2.000 | 123 | 0.073 | 0.203 | 973.410 | 1493.170 | -23.553 | 0.000 | 0.141 | 0.321 |
| ga22d_exp6_seed456_run1 | techno_baseline | 10 | 2.000 | 456 | 0.137 | 0.268 | 1762.580 | 1884.670 | -19.220 | 0.000 | 0.512 | 0.320 |
| ga22d_exp6_seed456_run2 | techno_baseline | 10 | 2.000 | 456 | 0.137 | 0.268 | 1762.580 | 1884.670 | -19.220 | 0.000 | 0.512 | 0.320 |

## exp7_cross_pipeline: MusicLDM rows

| label | prompt_tag | num_inference_steps | guidance_scale | seed | waveform_rms | original_waveform_rms | spectral_centroid_hz | original_spectral_centroid_hz | lufs | frac_ge_099 | pulse | generation_time_sec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ga22d_exp7_techno_baseline_seed42 | techno_baseline | 200 | 7.500 | 42 | 0.213 | 0.818 | 1658.520 | 1152.310 | -15.083 | 0.000 | 0.339 | 5.539 |
| ga22d_exp7_jazz_piano_seed42 | jazz_piano | 200 | 7.500 | 42 | 0.199 | 0.811 | 1621.520 | 1177.010 | -15.439 | 0.000 | 0.266 | 5.543 |
| ga22d_exp7_ambient_synth_seed42 | ambient_synth | 200 | 7.500 | 42 | 0.189 | 0.398 | 1322.750 | 2557.800 | -15.330 | 0.000 | 0.281 | 5.539 |

## Level, loudness, and structure (MusicLDM rerun, distinct clips)

| measure (distinct rerun clips) | median | min | max |
|---|---|---|---|
| rms_dbfs | -19.554 | -28.460 | -13.442 |
| lufs | -20.327 | -29.136 | -15.083 |
| peak | 0.514 | 0.234 | 0.855 |
| frac_ge_099 | 0.000 | 0.000 | 0.000 |
| quiet_frac | 0.000 | 0.000 | 0.000 |
| pulse | 0.256 | 0.055 | 0.590 |
| rms_cv | 0.288 | 0.136 | 0.824 |
| flatness | 0.008 | 0.001 | 0.089 |

## Check clips

| clip (default settings, seed 42) | rms | rms_dbfs | lufs | peak | frac_ge_099 | frac_ge_09 | centroid_hz | pulse | rms_cv |
|---|---|---|---|---|---|---|---|---|---|
| ga22d_exp2_steps10_seed42 | 0.1053 | -19.6 | -20.8 | 0.540 | 0.000 | 0.000 | 1525 | 0.25 | 0.46 |
| check_unfixed_default_seed42 | 0.2535 | -11.9 | -14.3 | 0.794 | 0.000 | 0.000 | 1892 | 0.14 | 0.16 |
| check_float32_default_seed42 | 0.1054 | -19.5 | -20.8 | 0.552 | 0.000 | 0.000 | 1525 | 0.25 | 0.46 |
| april_ga22d_exp2_steps10_seed42 | 0.2535 | -11.9 | -14.3 | 0.795 | 0.000 | 0.000 | 1891 | 0.14 | 0.16 |

- unfixed_vs_fixed: identical False, correlation 0.2722, RMS of difference 0.2466 (2.34 of the second clip's RMS)
- float32_vs_float16: identical False, correlation 0.9996, RMS of difference 0.003078 (0.0292 of the second clip's RMS)
- unfixed_rerun_vs_april: identical False, correlation 0.9996, RMS of difference 0.007237 (0.0285 of the second clip's RMS)
- fixed_rerun_vs_april: identical False, correlation 0.2736, RMS of difference 0.2465 (0.972 of the second clip's RMS)

Reproduction check (unfixed rerun clip against the April clip of the same setting; passes at correlation >= 0.99 and a difference of at most 5% of the April clip's RMS): correlation 0.9996, difference 2.9%, passed.

Figure: `musicldm_fix_check.png` (default clip without and with the fix; guidance 7.5 clip from April and from the rerun; seed 42).

## Level and structure by pipeline (April clips; MusicLDM rerun last)

| pipeline (distinct clips) | clips | lufs_median | rms_dbfs_mean | max_frac_ge_099 | pulse_median | rms_cv_median |
|---|---|---|---|---|---|---|
| audioldm | 58 | -36.708 | -36.568 | 0.000 | 0.517 | 0.994 |
| audioldm2 | 55 | -16.896 | -14.890 | 0.000 | 0.845 | 0.264 |
| musicldm | 55 | -13.996 | -11.727 | 0.285 | 0.099 | 0.154 |
| musicldm (rerun) | 55 | -20.327 | -19.349 | 0.000 | 0.256 | 0.288 |


Merged experiment CSVs: MusicLDM rows from the rerun, 70 rows replaced.
