# hw15_scripts/implementation_scripts/hw15_analysis_utils.py
"""
HW15 Analysis Utilities — Spectral analysis, RMS, L2 distance, mel-spectrogram computation.

Shared metric and analysis helper module used by all HW15 experiment notebooks and scripts.
"""

import csv
from pathlib import Path

import numpy as np


def compute_spectral_centroid(audio_array, sample_rate=16000, n_fft=1024, hop_length=512):
    """Compute the time-averaged spectral centroid (Hz) of a waveform.

    The spectral centroid is the weighted mean of the frequencies present in the
    signal, computed from the magnitude spectrum.

    Parameters
    ----------
    audio_array : np.ndarray
        1-D float waveform.
    sample_rate : int
        Sample rate in Hz.
    n_fft : int
        FFT window size.
    hop_length : int
        Hop length between frames.

    Returns
    -------
    float
        Time-averaged spectral centroid in Hz.
    """
    audio = np.asarray(audio_array, dtype=np.float64)
    if len(audio) == 0:
        return 0.0

    # Compute STFT magnitude
    num_frames = 1 + (len(audio) - n_fft) // hop_length
    if num_frames <= 0:
        return 0.0

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    centroids = []

    for i in range(num_frames):
        start = i * hop_length
        frame = audio[start : start + n_fft]
        windowed = frame * np.hanning(n_fft)
        spectrum = np.abs(np.fft.rfft(windowed))
        total_energy = np.sum(spectrum)
        if total_energy > 1e-10:
            centroid = np.sum(freqs * spectrum) / total_energy
            centroids.append(centroid)

    if not centroids:
        return 0.0
    return float(np.mean(centroids))


def compute_rms(audio_array):
    """Compute the root-mean-square energy of a waveform.

    Parameters
    ----------
    audio_array : np.ndarray
        1-D float waveform.

    Returns
    -------
    float
        RMS energy.
    """
    audio = np.asarray(audio_array, dtype=np.float64)
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio ** 2)))


def compute_l2_distance(audio_a, audio_b):
    """Compute per-sample L2 distance between two waveforms.

    If the waveforms differ in length, the shorter one is zero-padded.

    Parameters
    ----------
    audio_a : np.ndarray
        First 1-D waveform.
    audio_b : np.ndarray
        Second 1-D waveform.

    Returns
    -------
    float
        RMS of per-sample differences: sqrt(mean((a - b)^2)).
    """
    a = np.asarray(audio_a, dtype=np.float64)
    b = np.asarray(audio_b, dtype=np.float64)

    max_len = max(len(a), len(b))
    if max_len == 0:
        return 0.0

    if len(a) < max_len:
        a = np.pad(a, (0, max_len - len(a)))
    if len(b) < max_len:
        b = np.pad(b, (0, max_len - len(b)))

    return float(np.sqrt(np.mean((a - b) ** 2)))


def compute_mel_spectrogram(audio_array, sample_rate=16000, n_fft=1024,
                            hop_length=512, n_mels=128):
    """Compute a mel-spectrogram from a waveform using numpy/scipy only.

    This is a simplified mel-spectrogram implementation that does not require
    librosa. It uses triangular mel filterbanks applied to the STFT magnitude.

    Parameters
    ----------
    audio_array : np.ndarray
        1-D float waveform.
    sample_rate : int
        Sample rate in Hz.
    n_fft : int
        FFT window size.
    hop_length : int
        Hop length between frames.
    n_mels : int
        Number of mel frequency bands.

    Returns
    -------
    np.ndarray
        Mel-spectrogram of shape (n_mels, num_frames), in dB scale.
    """
    audio = np.asarray(audio_array, dtype=np.float64)

    # STFT
    num_frames = 1 + (len(audio) - n_fft) // hop_length
    if num_frames <= 0:
        return np.zeros((n_mels, 1))

    stft = np.zeros((n_fft // 2 + 1, num_frames))
    window = np.hanning(n_fft)
    for i in range(num_frames):
        start = i * hop_length
        frame = audio[start : start + n_fft]
        stft[:, i] = np.abs(np.fft.rfft(frame * window))

    # Mel filterbank
    mel_filterbank = _create_mel_filterbank(sample_rate, n_fft, n_mels)
    mel_spec = mel_filterbank @ (stft ** 2)

    # Convert to dB
    mel_spec_db = 10.0 * np.log10(np.maximum(mel_spec, 1e-10))
    return mel_spec_db


def _hz_to_mel(hz):
    """Convert Hz to mel scale."""
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    """Convert mel scale to Hz."""
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _create_mel_filterbank(sample_rate, n_fft, n_mels):
    """Create a triangular mel filterbank matrix.

    Returns
    -------
    np.ndarray
        Shape (n_mels, n_fft // 2 + 1).
    """
    n_freqs = n_fft // 2 + 1
    fmin_mel = _hz_to_mel(0)
    fmax_mel = _hz_to_mel(sample_rate / 2)

    mel_points = np.linspace(fmin_mel, fmax_mel, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    filterbank = np.zeros((n_mels, n_freqs))
    for m in range(n_mels):
        f_left = bin_points[m]
        f_center = bin_points[m + 1]
        f_right = bin_points[m + 2]

        for k in range(f_left, f_center):
            if f_center != f_left:
                filterbank[m, k] = (k - f_left) / (f_center - f_left)
        for k in range(f_center, f_right):
            if f_right != f_center:
                filterbank[m, k] = (f_right - k) / (f_right - f_center)

    return filterbank


def summarize_experiment_csv(csv_path, group_col, metric_cols):
    """Aggregate metrics from an experiment CSV grouped by a column.

    Parameters
    ----------
    csv_path : str or Path
        Path to the experiment CSV file.
    group_col : str
        Column name to group rows by (e.g., 'pipeline').
    metric_cols : list[str]
        Column names containing numeric metrics to summarize.

    Returns
    -------
    dict[str, dict[str, dict[str, float]]]
        Nested dict: {group_value: {metric: {mean, std, min, max}}}.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return {}

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        return {}

    # Group rows
    groups = {}
    for row in rows:
        key = row.get(group_col, "unknown")
        groups.setdefault(key, []).append(row)

    # Compute summaries
    summary = {}
    for group_name, group_rows in groups.items():
        group_summary = {}
        for col in metric_cols:
            values = []
            for r in group_rows:
                try:
                    values.append(float(r[col]))
                except (ValueError, KeyError, TypeError):
                    continue
            if values:
                arr = np.array(values)
                group_summary[col] = {
                    "mean": round(float(np.mean(arr)), 6),
                    "std": round(float(np.std(arr)), 6),
                    "min": round(float(np.min(arr)), 6),
                    "max": round(float(np.max(arr)), 6),
                    "count": len(values),
                }
        summary[group_name] = group_summary

    return summary


def one_way_effect_sizes(groups):
    """Share of variance between groups in a one-way layout.

    Parameters
    ----------
    groups : list of array-like
        One array of values per group (setting).

    Returns
    -------
    dict
        ``eta_squared`` (SS_between / SS_total), ``epsilon_squared`` and
        ``omega_squared`` (both subtract the between-group sum of squares
        expected from within-group variation alone), ``sd_between_means``
        (sample SD of the group means), and ``sd_within_pooled`` (pooled
        within-group sample SD). With k groups and N values, eta squared
        averages (k - 1) / (N - 1) when the groups do not differ, so the two
        adjusted values are the ones to compare across small designs.
    """
    ys = [np.asarray(g, dtype=np.float64) for g in groups]
    values = np.concatenate(ys)
    n, k = len(values), len(ys)
    grand = values.mean()
    ss_tot = float(((values - grand) ** 2).sum())
    ss_b = float(sum(len(g) * (g.mean() - grand) ** 2 for g in ys))
    ss_w = ss_tot - ss_b
    ms_w = ss_w / (n - k) if n > k else float("nan")
    out = {"eta_squared": float("nan"), "epsilon_squared": float("nan"), "omega_squared": float("nan"),
           "sd_between_means": float(np.std([g.mean() for g in ys], ddof=1)) if k > 1 else float("nan"),
           "sd_within_pooled": float(np.sqrt(ms_w)) if n > k else float("nan")}
    if ss_tot > 0:
        out["eta_squared"] = ss_b / ss_tot
        out["epsilon_squared"] = (ss_b - (k - 1) * ms_w) / ss_tot
        out["omega_squared"] = (ss_b - (k - 1) * ms_w) / (ss_tot + ms_w)
    return out


def friedman_exact_p(table, max_enumerate=2_000_000, n_random=200_000, seed=0):
    """Permutation p-value of the Friedman statistic.

    Parameters
    ----------
    table : array-like, shape (blocks, treatments)
        One row per block (here, per seed), one column per setting.

    Values are ranked within each block (average ranks for ties). Under the
    null hypothesis each block's ranks are equally likely in any order, so the
    p-value is the share of arrangements whose rank sums give a Friedman
    statistic at least as large as the observed one. All (k!)^(b-1)
    arrangements are enumerated (holding the first block fixed does not change
    the distribution) when there are at most ``max_enumerate`` of them;
    otherwise ``n_random`` arrangements are drawn at random.

    Returns
    -------
    dict
        ``statistic`` (the Friedman chi-square statistic, without tie
        correction), ``p`` and ``method`` ("exact" or "monte carlo").
    """
    from itertools import permutations
    from math import factorial

    from scipy.stats import rankdata

    t = np.asarray(table, dtype=np.float64)
    b, k = t.shape
    ranks = np.vstack([rankdata(row) for row in t])

    def stat(rank_sums):
        return 12.0 / (b * k * (k + 1)) * np.sum(rank_sums ** 2, axis=-1) - 3.0 * b * (k + 1)

    observed = float(stat(ranks.sum(axis=0)))
    tol = 1e-9
    if factorial(k) ** (b - 1) <= max_enumerate:
        sums = ranks[0][None, :]
        for row in ranks[1:]:
            perms = np.array(sorted(set(permutations(row))), dtype=np.float64)
            sums = (sums[:, None, :] + perms[None, :, :]).reshape(-1, k)
        p = float(np.mean(stat(sums) >= observed - tol))
        method = "exact"
    else:
        rng = np.random.default_rng(seed)
        sums = np.tile(ranks[0], (n_random, 1))
        for row in ranks[1:]:
            sums = sums + np.array([rng.permutation(row) for _ in range(n_random)])
        p = float(np.mean(stat(sums) >= observed - tol))
        method = "monte carlo"
    return {"statistic": observed, "p": p, "method": method}
