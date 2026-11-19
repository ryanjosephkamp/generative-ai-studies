# hw15_scripts/implementation_scripts/hw15_experiment_runner.py
"""
HW15 Experiment Runner — Pipeline loading, execution, verbose progress, and
per-experiment runner functions for all seven experiments.

This module provides the low-level execution functions used by all experiment
notebooks and the orchestrator (kamp_hw15.py).
"""

import time
import traceback
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hw15_data_utils import (
    PROJECT_ROOT,
    EXPERIMENTS_DIR,
    SAMPLE_RATE,
    timer,
    now_iso,
    init_csv,
    append_csv_row,
    count_csv_rows,
    save_audio,
    get_audio_stats,
    save_spectrogram_figure,
    save_checkpoint,
    load_checkpoint,
    TeeLogger,
    cleanup_model,
)
from hw15_analysis_utils import compute_spectral_centroid, compute_rms


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline Loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_pipeline(pipeline_name, pipeline_configs, device="cuda", source=None,
                  torch_dtype=torch.float16, patch=True):
    """Load a diffusers pipeline by name from PIPELINE_CONFIGS, move to device,
    and apply the compatibility patches.

    Parameters
    ----------
    pipeline_name : str
        Key in ``pipeline_configs`` (e.g. ``"audioldm2"``).
    pipeline_configs : dict
        Mapping from pipeline name to config dict with keys
        ``pipeline_class``, ``checkpoint``, and optionally ``revision``
        (a Hub commit hash to pin).
    device : str
        Target device (``"cuda"``, ``"mps"``, ``"cpu"``).
    source : str or Path or None
        Local folder holding the checkpoint's files; if None, the checkpoint
        is loaded from the Hub at ``revision``.
    torch_dtype : torch.dtype
        Weight dtype (float16 for every logged run).
    patch : bool
        Apply ``apply_compatibility_patches`` (default True).

    Returns
    -------
    pipe
        The loaded and device-placed pipeline object.
    """
    cfg = pipeline_configs[pipeline_name]
    class_name = cfg["pipeline_class"]
    checkpoint = cfg["checkpoint"]

    # Dynamically import the pipeline class from diffusers
    from diffusers import AudioLDM2Pipeline, AudioLDMPipeline, MusicLDMPipeline

    class_map = {
        "AudioLDM2Pipeline": AudioLDM2Pipeline,
        "AudioLDMPipeline": AudioLDMPipeline,
        "MusicLDMPipeline": MusicLDMPipeline,
    }

    PipelineClass = class_map[class_name]
    if source is not None:
        print(f"[LOAD] Loading {pipeline_name} ({class_name}) from {source} ...")
        pipe = PipelineClass.from_pretrained(str(source), torch_dtype=torch_dtype)
    else:
        print(f"[LOAD] Loading {pipeline_name} ({class_name}) from {checkpoint} ...")
        pipe = PipelineClass.from_pretrained(checkpoint, torch_dtype=torch_dtype,
                                             revision=cfg.get("revision"))
    pipe = pipe.to(device)
    if patch:
        apply_compatibility_patches(pipe, pipeline_name)
    print(f"[LOAD] {pipeline_name} loaded on {device}.")
    return pipe


# ═══════════════════════════════════════════════════════════════════════════════
# Compatibility Patches (transformers 5)
# ═══════════════════════════════════════════════════════════════════════════════

def _update_model_kwargs_for_generation(self, outputs, model_kwargs, **kwargs):
    """Carry the cache and extend the attention mask by one step, as
    transformers' GenerationMixin method of the same name does."""
    if hasattr(outputs, "past_key_values") and outputs.past_key_values is not None:
        model_kwargs["past_key_values"] = outputs.past_key_values
    if "attention_mask" in model_kwargs:
        attention_mask = model_kwargs["attention_mask"]
        model_kwargs["attention_mask"] = torch.cat(
            [attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1
        )
    return model_kwargs


def clap_text_embeds(text_encoder, input_ids, attention_mask, normalize=True):
    """CLAP text embedding: text_model -> pooled output -> text_projection,
    then L2-normalized.

    The normalized vector is what ``ClapModel.get_text_features`` returns
    (a tensor in transformers 4, ``.pooler_output`` in transformers 5) and
    what MusicLDM conditions on. ``normalize=False`` returns the projection
    without normalization, the vector the MusicLDM patch in the April 2026
    notebooks passed to the UNet.
    """
    text_out = text_encoder.text_model(input_ids=input_ids, attention_mask=attention_mask)
    pooled = text_out[1]
    embeds = text_encoder.text_projection(pooled)
    if normalize:
        embeds = F.normalize(embeds, dim=-1)
    return embeds


def _musicldm_encode_prompt(self, prompt, device, num_waveforms_per_prompt,
                            do_classifier_free_guidance, negative_prompt=None,
                            prompt_embeds=None, negative_prompt_embeds=None):
    """MusicLDMPipeline._encode_prompt built on ``clap_text_embeds``.

    Under transformers 5, ``ClapModel.get_text_features`` returns a
    BaseModelOutputWithPooling, which diffusers' own _encode_prompt cannot
    use. Normalization follows ``self._clap_normalize_text`` (True unless
    set otherwise).
    """
    te = self.text_encoder
    if hasattr(te, "_encoder"):
        te = te._encoder
    normalize = getattr(self, "_clap_normalize_text", True)

    if prompt_embeds is None:
        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        prompt_embeds = clap_text_embeds(te, text_inputs.input_ids.to(device),
                                         text_inputs.attention_mask.to(device), normalize)

    prompt_embeds = prompt_embeds.to(dtype=te.text_model.dtype, device=device)
    bs_embed, seq_len = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(1, num_waveforms_per_prompt)
    prompt_embeds = prompt_embeds.view(bs_embed * num_waveforms_per_prompt, seq_len)

    if do_classifier_free_guidance and negative_prompt_embeds is None:
        uncond_tokens = [""] * len(prompt) if isinstance(prompt, list) else [""]
        if negative_prompt is not None:
            if isinstance(negative_prompt, str):
                uncond_tokens = [negative_prompt] * (len(prompt) if isinstance(prompt, list) else 1)
            else:
                uncond_tokens = negative_prompt
        uncond_input = self.tokenizer(
            uncond_tokens,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        negative_prompt_embeds = clap_text_embeds(te, uncond_input.input_ids.to(device),
                                                  uncond_input.attention_mask.to(device), normalize)

    if do_classifier_free_guidance:
        negative_prompt_embeds = negative_prompt_embeds.to(dtype=te.text_model.dtype, device=device)
        seq_len = negative_prompt_embeds.shape[-1]
        negative_prompt_embeds = negative_prompt_embeds.repeat(1, num_waveforms_per_prompt)
        negative_prompt_embeds = negative_prompt_embeds.view(bs_embed * num_waveforms_per_prompt, seq_len)
        prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])

    return prompt_embeds


def apply_compatibility_patches(pipe, pipeline_name):
    """Patches that let the pipelines run under transformers 5.

    - audioldm2: GPT2Model lacks ``_update_model_kwargs_for_generation``,
      which diffusers' AudioLDM 2 language-model loop calls; add it. Where
      it also lacks ``_get_initial_cache_position`` (transformers 5.3), bind
      GenerationMixin's method; its only output, ``cache_position``, is not
      passed on to the model by diffusers' loop.
    - musicldm: replace ``_encode_prompt`` with ``_musicldm_encode_prompt``
      (normalized CLAP text embeddings).

    Returns the list of patches applied.
    """
    applied = []
    if pipeline_name == "audioldm2":
        lm = pipe.language_model
        if not hasattr(lm, "_update_model_kwargs_for_generation"):
            lm._update_model_kwargs_for_generation = types.MethodType(
                _update_model_kwargs_for_generation, lm)
            applied.append("audioldm2: GPT2Model._update_model_kwargs_for_generation")
        if not hasattr(lm, "_get_initial_cache_position"):
            from transformers.generation.utils import GenerationMixin
            lm._get_initial_cache_position = types.MethodType(
                GenerationMixin._get_initial_cache_position, lm)
            applied.append("audioldm2: GPT2Model._get_initial_cache_position")
    elif pipeline_name == "musicldm":
        pipe._encode_prompt = types.MethodType(_musicldm_encode_prompt, pipe)
        pipe._clap_normalize_text = True
        applied.append("musicldm: _encode_prompt with normalized CLAP text embeddings")
    for name in applied:
        print(f"[PATCH] {name}")
    return applied


# ═══════════════════════════════════════════════════════════════════════════════
# Single Pipeline Call
# ═══════════════════════════════════════════════════════════════════════════════

def run_pipeline_call(pipe, prompt, num_inference_steps, audio_length_in_s,
                      guidance_scale, seed=None, device="cuda"):
    """Execute a single pipeline call with explicit parameters and optional seed.

    Parameters
    ----------
    pipe : diffusers pipeline
        A loaded and device-placed pipeline.
    prompt : str
        Text prompt.
    num_inference_steps : int
        Number of denoising steps.
    audio_length_in_s : float
        Requested audio duration in seconds.
    guidance_scale : float
        Classifier-free guidance scale.
    seed : int or None
        If provided, used to create a ``torch.Generator`` for deterministic output.
    device : str
        Device for the generator (``"cuda"``, ``"mps"``, ``"cpu"``).

    Returns
    -------
    audio : np.ndarray
        1-D float waveform.
    elapsed : float
        Wall-clock seconds for the pipeline call.
    """
    kwargs = {
        "num_inference_steps": num_inference_steps,
        "audio_length_in_s": audio_length_in_s,
        "guidance_scale": guidance_scale,
    }
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
        kwargs["generator"] = generator

    t0 = time.perf_counter()
    output = pipe(prompt, **kwargs)
    elapsed = time.perf_counter() - t0

    audio = output.audios[0]
    return audio, elapsed


# ═══════════════════════════════════════════════════════════════════════════════
# Verbose Progress Wrapper
# ═══════════════════════════════════════════════════════════════════════════════

# Module-level counters for verbose progress tracking
_call_counter = [0]
_fail_counter = [0]


def reset_counters():
    """Reset the module-level call and fail counters."""
    _call_counter[0] = 0
    _fail_counter[0] = 0


def run_pipeline_verbose(pipe, pipeline_name, prompt, params, seed,
                         total_calls, audio_path, spectrogram_path,
                         device="cuda"):
    """Execute a pipeline call with verbose per-call progress printing.

    Prints a progress line matching the pattern:
        [  3/45 ] AudioLDM2    | steps=10   guidance=3.5  dur=10.0  seed=42  | generating... ✅ 3.2s | RMS=0.0412

    Parameters
    ----------
    pipe : diffusers pipeline
        A loaded pipeline object.
    pipeline_name : str
        Display name for the pipeline.
    prompt : str
        Text prompt.
    params : dict
        Must contain ``num_inference_steps``, ``audio_length_in_s``, ``guidance_scale``.
    seed : int or None
        Random seed (None for unseeded baseline runs).
    total_calls : int
        Total expected pipeline calls (for progress display).
    audio_path : str or Path
        Destination WAV path.
    spectrogram_path : str or Path
        Destination spectrogram PNG path.
    device : str
        Device string.

    Returns
    -------
    audio : np.ndarray
        Generated waveform.
    elapsed : float
        Wall-clock seconds.
    stats : dict
        Audio statistics from ``get_audio_stats``.
    spectral_centroid : float
        Time-averaged spectral centroid in Hz.
    """
    _call_counter[0] += 1
    n = _call_counter[0]
    steps = params.get("num_inference_steps", "?")
    guidance = params.get("guidance_scale", "?")
    duration = params.get("audio_length_in_s", "?")
    seed_str = seed if seed is not None else "none"

    # Pipeline display name mapping
    display_names = {
        "audioldm2": "AudioLDM2",
        "audioldm": "AudioLDM",
        "musicldm": "MusicLDM",
    }
    display_name = display_names.get(pipeline_name, pipeline_name)

    print(f"  [{n:>4}/{total_calls:<4}] {display_name:<12s} | "
          f"steps={steps:<4} guidance={guidance:<4} dur={duration:<5} "
          f"seed={seed_str} | generating...", end="", flush=True)

    t0 = time.perf_counter()
    try:
        audio, elapsed = run_pipeline_call(
            pipe=pipe,
            prompt=prompt,
            num_inference_steps=params["num_inference_steps"],
            audio_length_in_s=params["audio_length_in_s"],
            guidance_scale=params["guidance_scale"],
            seed=seed,
            device=device,
        )

        rms = float(np.sqrt(np.mean(audio ** 2)))
        print(f" \u2705 {elapsed:.1f}s | RMS={rms:.4f}", flush=True)

        # Save audio and spectrogram
        save_audio(audio, audio_path, SAMPLE_RATE)
        save_spectrogram_figure(
            audio, spectrogram_path, SAMPLE_RATE,
            title=f"{display_name} | {Path(audio_path).stem}",
        )

        stats = get_audio_stats(audio, SAMPLE_RATE)
        spectral_centroid = compute_spectral_centroid(audio, SAMPLE_RATE)

        return audio, elapsed, stats, spectral_centroid

    except Exception as e:
        elapsed = time.perf_counter() - t0
        _fail_counter[0] += 1
        print(f" \u274c {elapsed:.1f}s | {e}", flush=True)
        raise


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment Loop with Checkpointing
# ═══════════════════════════════════════════════════════════════════════════════

def run_experiment_loop(configs, pipelines, csv_path, csv_header, checkpoint_path,
                        checkpoint_every=10, row_builder=None, device="cuda",
                        catch_errors=False):
    """Execute a list of experiment configs with checkpointing and crash recovery.

    Parameters
    ----------
    configs : list[dict]
        Each dict must have keys: ``label``, ``pipeline``, ``prompt``, ``params``,
        ``seed``, ``audio_path``, ``spectrogram_path``.
    pipelines : dict
        Mapping from pipeline name to loaded pipeline object.
    csv_path : str or Path
        Path to the experiment CSV.
    csv_header : list[str]
        CSV column header.
    checkpoint_path : str or Path
        Path to the checkpoint JSON file.
    checkpoint_every : int
        Save checkpoint every N pipeline calls.
    row_builder : callable or None
        Function ``(config, audio, elapsed, stats, spectral_centroid) -> list``
        that builds a CSV row. If None, a default builder is used.
    device : str
        Device string.
    catch_errors : bool
        If True, catch pipeline errors (e.g. OOM), log a failed row with
        sentinel values, and continue with the next config.

    Returns
    -------
    int
        Number of new calls executed (excluding skipped).
    """
    init_csv(csv_path, csv_header)

    ckpt = load_checkpoint(checkpoint_path)
    completed = set(ckpt.get("completed_labels", []))
    total_calls = len(configs)

    new_calls = 0
    for i, config in enumerate(configs):
        if config["label"] in completed:
            print(f"  [SKIP] {config['label']}")
            continue

        try:
            audio, elapsed, stats, spectral_centroid = run_pipeline_verbose(
                pipe=pipelines[config["pipeline"]],
                pipeline_name=config["pipeline"],
                prompt=config["prompt"],
                params=config["params"],
                seed=config["seed"],
                total_calls=total_calls,
                audio_path=config["audio_path"],
                spectrogram_path=config["spectrogram_path"],
                device=device,
            )
        except Exception as e:
            if not catch_errors:
                raise
            # Log failed row with sentinel values and continue
            audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
            elapsed = 0.0
            stats = {"duration_sec": 0.0, "rms": 0.0, "max_amplitude": 0.0, "sample_count": 0}
            spectral_centroid = 0.0
            print(f"  [CAUGHT] {config['label']}: {e} — logging failed row")

        # Build and append CSV row
        if row_builder is not None:
            row = row_builder(config, audio, elapsed, stats, spectral_centroid)
        else:
            row = _default_row_builder(config, audio, elapsed, stats, spectral_centroid)
        append_csv_row(csv_path, row)

        completed.add(config["label"])
        new_calls += 1

        if new_calls % checkpoint_every == 0:
            ckpt["completed_labels"] = sorted(completed)
            save_checkpoint(ckpt, checkpoint_path)
            print(f"  \u2500\u2500 checkpoint ({i+1}/{total_calls}) \u2500\u2500")

    # Final checkpoint save
    ckpt["completed_labels"] = sorted(completed)
    save_checkpoint(ckpt, checkpoint_path)

    return new_calls


def _default_row_builder(config, audio, elapsed, stats, spectral_centroid):
    """Fallback row builder used when no custom builder is provided."""
    return [
        config.get("experiment", ""),
        config.get("sub_experiment", ""),
        config.get("script", ""),
        config.get("pipeline", ""),
        config.get("checkpoint", ""),
        config.get("prompt", ""),
        config.get("prompt_tag", ""),
        config["params"].get("num_inference_steps", ""),
        config["params"].get("audio_length_in_s", ""),
        config["params"].get("guidance_scale", ""),
        config.get("seed", ""),
        str(config.get("audio_path", "")),
        str(config.get("spectrogram_path", "")),
        SAMPLE_RATE,
        stats["sample_count"],
        stats["duration_sec"],
        stats["rms"],
        round(spectral_centroid, 2),
        round(elapsed, 3),
        now_iso(),
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 1 — Baseline Reproduction
# ═══════════════════════════════════════════════════════════════════════════════

def run_baseline_experiment(pipelines, pipeline_configs, output_root, checkpoint_path,
                            checkpoint_every=10, device="cuda"):
    """Experiment 1: Baseline reproduction with original script defaults.

    Runs each pipeline once with its original parameters and no explicit seed.

    Parameters
    ----------
    pipelines : dict
        Mapping pipeline_name -> loaded pipeline.
    pipeline_configs : dict
        From kamp_hw15.PIPELINE_CONFIGS.
    output_root : Path
        Root for Group A experiments.
    checkpoint_path : str or Path
        Checkpoint file path.
    checkpoint_every : int
        Checkpoint interval.
    device : str
        Device string.

    Returns
    -------
    int
        Number of calls executed.
    """
    exp_dir = Path(output_root) / "exp1_baselines"
    audio_dir = exp_dir / "audio"
    spec_dir = exp_dir / "spectrograms"
    csv_path = exp_dir / "exp1_baselines.csv"

    prompt = "Techno music with a strong, upbeat tempo and high melodic riffs"

    csv_header = [
        "experiment", "script", "pipeline", "checkpoint", "prompt",
        "num_inference_steps", "audio_length_in_s", "guidance_scale", "seed",
        "output_audio_path", "output_spectrogram_path", "sample_rate",
        "waveform_samples", "waveform_duration_sec", "waveform_rms",
        "generation_time_sec", "timestamp",
    ]

    configs = []
    for pname, pcfg in pipeline_configs.items():
        label = f"exp1_baseline_{pname}"
        script_id = pcfg["script"].replace(".py", "").lower()
        audio_path = audio_dir / f"{script_id}_exp1_baseline.wav"
        spec_path = spec_dir / f"{script_id}_exp1_baseline_spectrogram.png"

        configs.append({
            "label": label,
            "experiment": "exp1_baselines",
            "script": pcfg["script"],
            "pipeline": pname,
            "checkpoint": pcfg["checkpoint"],
            "prompt": prompt,
            "prompt_tag": "techno_baseline",
            "seed": None,  # No seed for baseline — preserves original script behavior
            "audio_path": str(audio_path),
            "spectrogram_path": str(spec_path),
            "params": {
                "num_inference_steps": pcfg["default_steps"],
                "audio_length_in_s": pcfg["default_duration"],
                "guidance_scale": pcfg["default_guidance"],
            },
        })

    def row_builder(config, audio, elapsed, stats, spectral_centroid):
        return [
            config["experiment"],
            config["script"],
            config["pipeline"],
            config["checkpoint"],
            config["prompt"],
            config["params"]["num_inference_steps"],
            config["params"]["audio_length_in_s"],
            config["params"]["guidance_scale"],
            config["seed"] if config["seed"] is not None else "",
            str(config["audio_path"]),
            str(config["spectrogram_path"]),
            SAMPLE_RATE,
            stats["sample_count"],
            stats["duration_sec"],
            stats["rms"],
            round(elapsed, 3),
            now_iso(),
        ]

    print(f"\n[EXP 1] Baseline Reproduction — {len(configs)} calls")
    return run_experiment_loop(
        configs, pipelines, csv_path, csv_header, checkpoint_path,
        checkpoint_every, row_builder, device,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 2 — Step Count Sweep
# ═══════════════════════════════════════════════════════════════════════════════

def run_step_count_experiment(pipelines, pipeline_configs, step_values, seeds,
                              output_root, checkpoint_path, checkpoint_every=10,
                              device="cuda"):
    """Experiment 2: Denoising step count sweep.

    Parameters
    ----------
    pipelines : dict
        pipeline_name -> loaded pipeline.
    pipeline_configs : dict
        From kamp_hw15.PIPELINE_CONFIGS.
    step_values : list[int]
        Step counts to sweep.
    seeds : list[int]
        Seeds for repeated trials.
    output_root : Path
        Root for Group A experiments.
    checkpoint_path : str or Path
        Checkpoint path.
    checkpoint_every : int
        Checkpoint interval.
    device : str
        Device string.

    Returns
    -------
    int
        Number of calls executed.
    """
    exp_dir = Path(output_root) / "exp2_step_count"
    audio_dir = exp_dir / "audio"
    spec_dir = exp_dir / "spectrograms"
    csv_path = exp_dir / "exp2_step_count.csv"

    prompt = "Techno music with a strong, upbeat tempo and high melodic riffs"

    csv_header = [
        "experiment", "sub_experiment", "script", "pipeline", "checkpoint",
        "prompt", "prompt_tag", "num_inference_steps", "audio_length_in_s",
        "guidance_scale", "seed", "output_audio_path", "output_spectrogram_path",
        "sample_rate", "waveform_samples", "waveform_duration_sec", "waveform_rms",
        "spectral_centroid_hz", "generation_time_sec", "timestamp",
    ]

    configs = []
    for pname, pcfg in pipeline_configs.items():
        script_id = pcfg["script"].replace(".py", "").lower()
        for steps in step_values:
            for seed in seeds:
                label = f"exp2_{pname}_steps{steps}_seed{seed}"
                audio_path = audio_dir / f"{script_id}_exp2_steps{steps}_seed{seed}.wav"
                spec_path = spec_dir / f"{script_id}_exp2_steps{steps}_seed{seed}_spectrogram.png"

                configs.append({
                    "label": label,
                    "experiment": "exp2_step_count",
                    "sub_experiment": f"steps_{steps}",
                    "script": pcfg["script"],
                    "pipeline": pname,
                    "checkpoint": pcfg["checkpoint"],
                    "prompt": prompt,
                    "prompt_tag": "techno_baseline",
                    "seed": seed,
                    "audio_path": str(audio_path),
                    "spectrogram_path": str(spec_path),
                    "params": {
                        "num_inference_steps": steps,
                        "audio_length_in_s": pcfg["default_duration"],
                        "guidance_scale": pcfg["default_guidance"],
                    },
                })

    def row_builder(config, audio, elapsed, stats, spectral_centroid):
        return [
            config["experiment"],
            config["sub_experiment"],
            config["script"],
            config["pipeline"],
            config["checkpoint"],
            config["prompt"],
            config["prompt_tag"],
            config["params"]["num_inference_steps"],
            config["params"]["audio_length_in_s"],
            config["params"]["guidance_scale"],
            config["seed"],
            str(config["audio_path"]),
            str(config["spectrogram_path"]),
            SAMPLE_RATE,
            stats["sample_count"],
            stats["duration_sec"],
            stats["rms"],
            round(spectral_centroid, 2),
            round(elapsed, 3),
            now_iso(),
        ]

    print(f"\n[EXP 2] Step Count Sweep — {len(configs)} calls")
    return run_experiment_loop(
        configs, pipelines, csv_path, csv_header, checkpoint_path,
        checkpoint_every, row_builder, device,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 3 — Guidance Scale Sensitivity
# ═══════════════════════════════════════════════════════════════════════════════

def run_guidance_experiment(pipelines, pipeline_configs, guidance_values, seeds,
                            output_root, checkpoint_path, checkpoint_every=10,
                            device="cuda"):
    """Experiment 3: Guidance scale sensitivity sweep.

    Parameters
    ----------
    pipelines : dict
        pipeline_name -> loaded pipeline.
    pipeline_configs : dict
        From kamp_hw15.PIPELINE_CONFIGS.
    guidance_values : list[float]
        Guidance scales to sweep.
    seeds : list[int]
        Seeds for repeated trials.
    output_root : Path
        Root for Group A experiments.
    checkpoint_path : str or Path
        Checkpoint path.
    checkpoint_every : int
        Checkpoint interval.
    device : str
        Device string.

    Returns
    -------
    int
        Number of calls executed.
    """
    exp_dir = Path(output_root) / "exp3_guidance_scale"
    audio_dir = exp_dir / "audio"
    spec_dir = exp_dir / "spectrograms"
    csv_path = exp_dir / "exp3_guidance_scale.csv"

    prompt = "Techno music with a strong, upbeat tempo and high melodic riffs"

    csv_header = [
        "experiment", "sub_experiment", "script", "pipeline", "checkpoint",
        "prompt", "prompt_tag", "num_inference_steps", "audio_length_in_s",
        "guidance_scale", "seed", "output_audio_path", "output_spectrogram_path",
        "sample_rate", "waveform_samples", "waveform_duration_sec", "waveform_rms",
        "spectral_centroid_hz", "generation_time_sec", "timestamp",
    ]

    configs = []
    for pname, pcfg in pipeline_configs.items():
        script_id = pcfg["script"].replace(".py", "").lower()
        for guidance in guidance_values:
            # Format guidance for filenames: 3.5 -> "3p5"
            guidance_str = str(guidance).replace(".", "p")
            for seed in seeds:
                label = f"exp3_{pname}_guidance{guidance_str}_seed{seed}"
                audio_path = audio_dir / f"{script_id}_exp3_guidance{guidance_str}_seed{seed}.wav"
                spec_path = spec_dir / f"{script_id}_exp3_guidance{guidance_str}_seed{seed}_spectrogram.png"

                configs.append({
                    "label": label,
                    "experiment": "exp3_guidance_scale",
                    "sub_experiment": f"guidance_{guidance_str}",
                    "script": pcfg["script"],
                    "pipeline": pname,
                    "checkpoint": pcfg["checkpoint"],
                    "prompt": prompt,
                    "prompt_tag": "techno_baseline",
                    "seed": seed,
                    "audio_path": str(audio_path),
                    "spectrogram_path": str(spec_path),
                    "params": {
                        "num_inference_steps": pcfg["default_steps"],
                        "audio_length_in_s": pcfg["default_duration"],
                        "guidance_scale": guidance,
                    },
                })

    def row_builder(config, audio, elapsed, stats, spectral_centroid):
        return [
            config["experiment"],
            config["sub_experiment"],
            config["script"],
            config["pipeline"],
            config["checkpoint"],
            config["prompt"],
            config["prompt_tag"],
            config["params"]["num_inference_steps"],
            config["params"]["audio_length_in_s"],
            config["params"]["guidance_scale"],
            config["seed"],
            str(config["audio_path"]),
            str(config["spectrogram_path"]),
            SAMPLE_RATE,
            stats["sample_count"],
            stats["duration_sec"],
            stats["rms"],
            round(spectral_centroid, 2),
            round(elapsed, 3),
            now_iso(),
        ]

    print(f"\n[EXP 3] Guidance Scale Sensitivity — {len(configs)} calls")
    return run_experiment_loop(
        configs, pipelines, csv_path, csv_header, checkpoint_path,
        checkpoint_every, row_builder, device,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 4 — Text Prompt Variation
# ═══════════════════════════════════════════════════════════════════════════════

# Prompt complexity mapping for CSV logging
PROMPT_COMPLEXITY = {
    "techno_baseline": "Medium",
    "jazz_piano": "High",
    "ambient_synth": "Medium",
    "rock_guitar": "High",
    "simple_music": "Minimal",
}


def run_prompt_experiment(pipelines, pipeline_configs, prompt_bank, seeds,
                          output_root, checkpoint_path, checkpoint_every=10,
                          device="cuda"):
    """Experiment 4: Text prompt variation and compositional understanding.

    Parameters
    ----------
    pipelines : dict
        pipeline_name -> loaded pipeline.
    pipeline_configs : dict
        From kamp_hw15.PIPELINE_CONFIGS.
    prompt_bank : dict
        Mapping prompt_tag -> prompt text.
    seeds : list[int]
        Seeds for repeated trials.
    output_root : Path
        Root for Group A experiments.
    checkpoint_path : str or Path
        Checkpoint path.
    checkpoint_every : int
        Checkpoint interval.
    device : str
        Device string.

    Returns
    -------
    int
        Number of calls executed.
    """
    exp_dir = Path(output_root) / "exp4_prompt_variation"
    audio_dir = exp_dir / "audio"
    spec_dir = exp_dir / "spectrograms"
    csv_path = exp_dir / "exp4_prompt_variation.csv"

    csv_header = [
        "experiment", "sub_experiment", "script", "pipeline", "checkpoint",
        "prompt", "prompt_tag", "prompt_complexity",
        "num_inference_steps", "audio_length_in_s", "guidance_scale", "seed",
        "output_audio_path", "output_spectrogram_path",
        "sample_rate", "waveform_samples", "waveform_duration_sec", "waveform_rms",
        "spectral_centroid_hz", "generation_time_sec", "timestamp",
    ]

    configs = []
    for pname, pcfg in pipeline_configs.items():
        script_id = pcfg["script"].replace(".py", "").lower()
        for prompt_tag, prompt_text in prompt_bank.items():
            for seed in seeds:
                label = f"exp4_{pname}_{prompt_tag}_seed{seed}"
                audio_path = audio_dir / f"{script_id}_exp4_{prompt_tag}_seed{seed}.wav"
                spec_path = spec_dir / f"{script_id}_exp4_{prompt_tag}_seed{seed}_spectrogram.png"

                configs.append({
                    "label": label,
                    "experiment": "exp4_prompt_variation",
                    "sub_experiment": f"prompt_{prompt_tag}",
                    "script": pcfg["script"],
                    "pipeline": pname,
                    "checkpoint": pcfg["checkpoint"],
                    "prompt": prompt_text,
                    "prompt_tag": prompt_tag,
                    "prompt_complexity": PROMPT_COMPLEXITY.get(prompt_tag, "Unknown"),
                    "seed": seed,
                    "audio_path": str(audio_path),
                    "spectrogram_path": str(spec_path),
                    "params": {
                        "num_inference_steps": pcfg["default_steps"],
                        "audio_length_in_s": pcfg["default_duration"],
                        "guidance_scale": pcfg["default_guidance"],
                    },
                })

    def row_builder(config, audio, elapsed, stats, spectral_centroid):
        return [
            config["experiment"],
            config["sub_experiment"],
            config["script"],
            config["pipeline"],
            config["checkpoint"],
            config["prompt"],
            config["prompt_tag"],
            config.get("prompt_complexity", ""),
            config["params"]["num_inference_steps"],
            config["params"]["audio_length_in_s"],
            config["params"]["guidance_scale"],
            config["seed"],
            str(config["audio_path"]),
            str(config["spectrogram_path"]),
            SAMPLE_RATE,
            stats["sample_count"],
            stats["duration_sec"],
            stats["rms"],
            round(spectral_centroid, 2),
            round(elapsed, 3),
            now_iso(),
        ]

    print(f"\n[EXP 4] Prompt Variation — {len(configs)} calls")
    return run_experiment_loop(
        configs, pipelines, csv_path, csv_header, checkpoint_path,
        checkpoint_every, row_builder, device,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 5 — Audio Duration Sweep
# ═══════════════════════════════════════════════════════════════════════════════

def run_duration_experiment(pipelines, pipeline_configs, duration_values, seeds,
                            output_root, checkpoint_path, checkpoint_every=10,
                            device="cuda"):
    """Experiment 5: Audio duration sweep.

    Parameters
    ----------
    pipelines : dict
        pipeline_name -> loaded pipeline.
    pipeline_configs : dict
        From kamp_hw15.PIPELINE_CONFIGS.
    duration_values : list[float]
        Durations to sweep (seconds).
    seeds : list[int]
        Seeds for repeated trials.
    output_root : Path
        Root for Group B experiments.
    checkpoint_path : str or Path
        Checkpoint path.
    checkpoint_every : int
        Checkpoint interval.
    device : str
        Device string.

    Returns
    -------
    int
        Number of calls executed.
    """
    exp_dir = Path(output_root) / "exp5_duration"
    audio_dir = exp_dir / "audio"
    spec_dir = exp_dir / "spectrograms"
    csv_path = exp_dir / "exp5_duration.csv"

    prompt = "Techno music with a strong, upbeat tempo and high melodic riffs"

    csv_header = [
        "experiment", "sub_experiment", "script", "pipeline", "checkpoint",
        "prompt", "prompt_tag", "num_inference_steps", "audio_length_in_s",
        "guidance_scale", "seed", "output_audio_path", "output_spectrogram_path",
        "sample_rate", "waveform_samples", "waveform_duration_sec",
        "actual_vs_requested_duration_ratio", "waveform_rms",
        "spectral_centroid_hz", "generation_time_sec", "timestamp",
    ]

    configs = []
    for pname, pcfg in pipeline_configs.items():
        script_id = pcfg["script"].replace(".py", "").lower()
        for dur in duration_values:
            dur_str = str(dur).replace(".", "p")
            for seed in seeds:
                label = f"exp5_{pname}_dur{dur_str}_seed{seed}"
                audio_path = audio_dir / f"{script_id}_exp5_dur{dur_str}_seed{seed}.wav"
                spec_path = spec_dir / f"{script_id}_exp5_dur{dur_str}_seed{seed}_spectrogram.png"

                configs.append({
                    "label": label,
                    "experiment": "exp5_duration",
                    "sub_experiment": f"dur_{dur_str}",
                    "script": pcfg["script"],
                    "pipeline": pname,
                    "checkpoint": pcfg["checkpoint"],
                    "prompt": prompt,
                    "prompt_tag": "techno_baseline",
                    "seed": seed,
                    "audio_path": str(audio_path),
                    "spectrogram_path": str(spec_path),
                    "requested_duration": dur,
                    "params": {
                        "num_inference_steps": pcfg["default_steps"],
                        "audio_length_in_s": dur,
                        "guidance_scale": pcfg["default_guidance"],
                    },
                })

    def row_builder(config, audio, elapsed, stats, spectral_centroid):
        requested = config.get("requested_duration", config["params"]["audio_length_in_s"])
        actual_ratio = round(stats["duration_sec"] / requested, 4) if requested > 0 else 0.0
        return [
            config["experiment"],
            config["sub_experiment"],
            config["script"],
            config["pipeline"],
            config["checkpoint"],
            config["prompt"],
            config["prompt_tag"],
            config["params"]["num_inference_steps"],
            config["params"]["audio_length_in_s"],
            config["params"]["guidance_scale"],
            config["seed"],
            str(config["audio_path"]),
            str(config["spectrogram_path"]),
            SAMPLE_RATE,
            stats["sample_count"],
            stats["duration_sec"],
            actual_ratio,
            stats["rms"],
            round(spectral_centroid, 2),
            round(elapsed, 3),
            now_iso(),
        ]

    print(f"\n[EXP 5] Duration Sweep — {len(configs)} calls")
    return run_experiment_loop(
        configs, pipelines, csv_path, csv_header, checkpoint_path,
        checkpoint_every, row_builder, device, catch_errors=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 6 — Seed Reproducibility
# ═══════════════════════════════════════════════════════════════════════════════

def run_seed_experiment(pipelines, pipeline_configs, seeds, output_root,
                        checkpoint_path, checkpoint_every=10, device="cuda"):
    """Experiment 6: Seed reproducibility.

    Each (pipeline, seed) combination is run twice. L2 comparison is post-hoc.

    Parameters
    ----------
    pipelines : dict
        pipeline_name -> loaded pipeline.
    pipeline_configs : dict
        From kamp_hw15.PIPELINE_CONFIGS.
    seeds : list[int]
        Seeds to test.
    output_root : Path
        Root for Group B experiments.
    checkpoint_path : str or Path
        Checkpoint path.
    checkpoint_every : int
        Checkpoint interval.
    device : str
        Device string.

    Returns
    -------
    int
        Number of calls executed.
    """
    exp_dir = Path(output_root) / "exp6_seed_reproducibility"
    audio_dir = exp_dir / "audio"
    spec_dir = exp_dir / "spectrograms"
    csv_path = exp_dir / "exp6_seed_reproducibility.csv"

    prompt = "Techno music with a strong, upbeat tempo and high melodic riffs"

    csv_header = [
        "experiment", "sub_experiment", "script", "pipeline", "checkpoint",
        "prompt", "prompt_tag", "num_inference_steps", "audio_length_in_s",
        "guidance_scale", "seed", "run_index",
        "output_audio_path", "output_spectrogram_path",
        "sample_rate", "waveform_samples", "waveform_duration_sec", "waveform_rms",
        "spectral_centroid_hz", "generation_time_sec", "timestamp",
    ]

    configs = []
    for pname, pcfg in pipeline_configs.items():
        script_id = pcfg["script"].replace(".py", "").lower()
        for seed in seeds:
            for run_idx in [1, 2]:
                label = f"exp6_{pname}_seed{seed}_run{run_idx}"
                audio_path = audio_dir / f"{script_id}_exp6_seed{seed}_run{run_idx}.wav"
                spec_path = spec_dir / f"{script_id}_exp6_seed{seed}_run{run_idx}_spectrogram.png"

                configs.append({
                    "label": label,
                    "experiment": "exp6_seed_reproducibility",
                    "sub_experiment": f"seed{seed}_run{run_idx}",
                    "script": pcfg["script"],
                    "pipeline": pname,
                    "checkpoint": pcfg["checkpoint"],
                    "prompt": prompt,
                    "prompt_tag": "techno_baseline",
                    "seed": seed,
                    "run_index": run_idx,
                    "audio_path": str(audio_path),
                    "spectrogram_path": str(spec_path),
                    "params": {
                        "num_inference_steps": pcfg["default_steps"],
                        "audio_length_in_s": pcfg["default_duration"],
                        "guidance_scale": pcfg["default_guidance"],
                    },
                })

    def row_builder(config, audio, elapsed, stats, spectral_centroid):
        return [
            config["experiment"],
            config["sub_experiment"],
            config["script"],
            config["pipeline"],
            config["checkpoint"],
            config["prompt"],
            config["prompt_tag"],
            config["params"]["num_inference_steps"],
            config["params"]["audio_length_in_s"],
            config["params"]["guidance_scale"],
            config["seed"],
            config["run_index"],
            str(config["audio_path"]),
            str(config["spectrogram_path"]),
            SAMPLE_RATE,
            stats["sample_count"],
            stats["duration_sec"],
            stats["rms"],
            round(spectral_centroid, 2),
            round(elapsed, 3),
            now_iso(),
        ]

    print(f"\n[EXP 6] Seed Reproducibility — {len(configs)} calls")
    return run_experiment_loop(
        configs, pipelines, csv_path, csv_header, checkpoint_path,
        checkpoint_every, row_builder, device,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 7 — Cross-Pipeline Comparative Synthesis
# ═══════════════════════════════════════════════════════════════════════════════

def run_cross_pipeline_experiment(pipelines, pipeline_configs, prompt_bank,
                                  output_root, checkpoint_path,
                                  checkpoint_every=10, device="cuda",
                                  best_settings=None):
    """Experiment 7: Cross-pipeline comparative synthesis.

    Uses the per-pipeline step count and guidance scale passed in ``best_settings``
    (the Group B notebook picks those with the highest mean RMS in Experiments 2
    and 3), otherwise pipeline defaults with 100 steps.

    Parameters
    ----------
    pipelines : dict
        pipeline_name -> loaded pipeline.
    pipeline_configs : dict
        From kamp_hw15.PIPELINE_CONFIGS.
    prompt_bank : dict
        Full prompt bank; only 3 prompts are used (techno_baseline, jazz_piano, ambient_synth).
    output_root : Path
        Root for Group B experiments.
    checkpoint_path : str or Path
        Checkpoint path.
    checkpoint_every : int
        Checkpoint interval.
    device : str
        Device string.
    best_settings : dict or None
        Optional per-pipeline Exp 7 settings. If None, uses defaults with 100 steps.
        Format: ``{pipeline_name: {"steps": int, "guidance": float}}``.

    Returns
    -------
    int
        Number of calls executed.
    """
    exp_dir = Path(output_root) / "exp7_cross_pipeline"
    audio_dir = exp_dir / "audio"
    spec_dir = exp_dir / "spectrograms"
    csv_path = exp_dir / "exp7_cross_pipeline.csv"

    # Use representative prompts for cross-pipeline comparison
    # In dry-run mode, prompt_bank may only contain a subset
    target_keys = ["techno_baseline", "jazz_piano", "ambient_synth"]
    cross_prompts = {k: prompt_bank[k] for k in target_keys if k in prompt_bank}

    csv_header = [
        "experiment", "script", "pipeline", "checkpoint", "prompt", "prompt_tag",
        "num_inference_steps", "audio_length_in_s", "guidance_scale", "seed",
        "output_audio_path", "output_spectrogram_path",
        "sample_rate", "waveform_samples", "waveform_duration_sec", "waveform_rms",
        "spectral_centroid_hz", "generation_time_sec",
        "reused_from_experiment", "timestamp",
    ]

    seed = 42  # Fixed seed for cross-pipeline comparison

    configs = []
    for pname, pcfg in pipeline_configs.items():
        script_id = pcfg["script"].replace(".py", "").lower()

        # Determine settings for this pipeline
        if best_settings and pname in best_settings:
            steps = best_settings[pname].get("steps", 100)
            guidance = best_settings[pname].get("guidance", pcfg["default_guidance"])
        else:
            steps = 100
            guidance = pcfg["default_guidance"]

        for prompt_tag, prompt_text in cross_prompts.items():
            label = f"exp7_{pname}_{prompt_tag}_seed{seed}"
            audio_path = audio_dir / f"{script_id}_exp7_{prompt_tag}_seed{seed}.wav"
            spec_path = spec_dir / f"{script_id}_exp7_{prompt_tag}_seed{seed}_spectrogram.png"

            configs.append({
                "label": label,
                "experiment": "exp7_cross_pipeline",
                "script": pcfg["script"],
                "pipeline": pname,
                "checkpoint": pcfg["checkpoint"],
                "prompt": prompt_text,
                "prompt_tag": prompt_tag,
                "seed": seed,
                "audio_path": str(audio_path),
                "spectrogram_path": str(spec_path),
                "reused_from_experiment": "",
                "params": {
                    "num_inference_steps": steps,
                    "audio_length_in_s": pcfg["default_duration"],
                    "guidance_scale": guidance,
                },
            })

    def row_builder(config, audio, elapsed, stats, spectral_centroid):
        return [
            config["experiment"],
            config["script"],
            config["pipeline"],
            config["checkpoint"],
            config["prompt"],
            config["prompt_tag"],
            config["params"]["num_inference_steps"],
            config["params"]["audio_length_in_s"],
            config["params"]["guidance_scale"],
            config["seed"],
            str(config["audio_path"]),
            str(config["spectrogram_path"]),
            SAMPLE_RATE,
            stats["sample_count"],
            stats["duration_sec"],
            stats["rms"],
            round(spectral_centroid, 2),
            round(elapsed, 3),
            config.get("reused_from_experiment", ""),
            now_iso(),
        ]

    print(f"\n[EXP 7] Cross-Pipeline Synthesis — {len(configs)} calls")
    return run_experiment_loop(
        configs, pipelines, csv_path, csv_header, checkpoint_path,
        checkpoint_every, row_builder, device,
    )
