# hw15_scripts/implementation_scripts/kamp_hw15.py
"""
HW15 Orchestrator — Pipeline configurations, experiment constants, prompt bank,
config builders, and group entry points.

Main entry point for HW15 text-to-audio latent diffusion experiments.
"""

from pathlib import Path

from hw15_data_utils import (
    PROJECT_ROOT,
    EXPERIMENTS_DIR,
    PRINTOUTS_DIR,
    SAMPLE_RATE,
    TeeLogger,
    save_checkpoint,
    load_checkpoint,
    bundle_results,
    cleanup_model,
    now_iso,
)
from hw15_experiment_runner import (
    load_pipeline,
    reset_counters,
    run_baseline_experiment,
    run_step_count_experiment,
    run_guidance_experiment,
    run_prompt_experiment,
    run_duration_experiment,
    run_seed_experiment,
    run_cross_pipeline_experiment,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline Configurations
# ═══════════════════════════════════════════════════════════════════════════════

PIPELINE_CONFIGS = {
    "audioldm2": {
        "pipeline_class": "AudioLDM2Pipeline",
        "checkpoint": "cvssp/audioldm2-music",
        "script": "GA22B.py",
        "default_steps": 100,
        "default_duration": 10.0,
        "default_guidance": 3.5,
    },
    "audioldm": {
        "pipeline_class": "AudioLDMPipeline",
        "checkpoint": "cvssp/audioldm-s-full-v2",
        "script": "GA22C.py",
        "default_steps": 100,
        "default_duration": 5.0,
        "default_guidance": 2.5,
    },
    "musicldm": {
        "pipeline_class": "MusicLDMPipeline",
        "checkpoint": "ucsd-reach/musicldm",
        "revision": "b8135e32e6b85e752c513d2e2ad44269e46024f7",
        "script": "GA22D.py",
        "default_steps": 10,
        "default_duration": 5.0,
        "default_guidance": 2.0,
    },
}


# ═══════════════════════════════════════════════════════════════════════════════
# Prompt Bank
# ═══════════════════════════════════════════════════════════════════════════════

PROMPT_BANK = {
    "techno_baseline": "Techno music with a strong, upbeat tempo and high melodic riffs",
    "jazz_piano": "A slow jazz piano melody with soft brush drums and walking bass",
    "ambient_synth": "Calm ambient electronic music with evolving synthesizer pads",
    "rock_guitar": "Energetic rock music with distorted electric guitar and heavy drums",
    "simple_music": "Music",
}


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment Constants
# ═══════════════════════════════════════════════════════════════════════════════

STEP_COUNT_VALUES = [10, 25, 50, 100, 200]
GUIDANCE_SCALE_VALUES = [1.0, 2.0, 3.5, 5.0, 7.5]
DURATION_VALUES = [2.5, 5.0, 10.0, 15.0, 20.0]
DEFAULT_SEEDS = [42, 123, 456]
CHECKPOINT_EVERY = 10


# ═══════════════════════════════════════════════════════════════════════════════
# Config Builder
# ═══════════════════════════════════════════════════════════════════════════════

def build_experiment_configs(experiment_id, mode="full"):
    """Generate experiment condition dictionaries for a given experiment.

    Parameters
    ----------
    experiment_id : int
        Experiment number (1–7).
    mode : str
        ``"full"`` for complete sweep, ``"dry_run"`` for minimal validation.

    Returns
    -------
    dict
        Configuration parameters for the requested experiment. Keys vary by
        experiment but always include ``seeds`` and ``pipeline_configs``.
    """
    if mode == "dry_run":
        seeds = [DEFAULT_SEEDS[0]]  # Single seed for dry runs
    else:
        seeds = list(DEFAULT_SEEDS)

    config = {
        "pipeline_configs": PIPELINE_CONFIGS,
        "prompt_bank": PROMPT_BANK,
        "seeds": seeds,
    }

    if experiment_id == 1:
        # Baseline: no sweep needed, uses pipeline defaults
        pass

    elif experiment_id == 2:
        if mode == "dry_run":
            config["step_values"] = [STEP_COUNT_VALUES[0]]  # Just 10 steps
        else:
            config["step_values"] = list(STEP_COUNT_VALUES)

    elif experiment_id == 3:
        if mode == "dry_run":
            config["guidance_values"] = [GUIDANCE_SCALE_VALUES[0]]  # Just 1.0
        else:
            config["guidance_values"] = list(GUIDANCE_SCALE_VALUES)

    elif experiment_id == 4:
        if mode == "dry_run":
            # Single prompt for dry run
            config["prompt_bank"] = {
                "techno_baseline": PROMPT_BANK["techno_baseline"],
            }
        else:
            config["prompt_bank"] = dict(PROMPT_BANK)

    elif experiment_id == 5:
        if mode == "dry_run":
            config["duration_values"] = [DURATION_VALUES[1]]  # 5.0s only
        else:
            config["duration_values"] = list(DURATION_VALUES)

    elif experiment_id == 6:
        if mode == "dry_run":
            config["seeds"] = [DEFAULT_SEEDS[0]]  # Single seed, still 2 runs each
        else:
            config["seeds"] = list(DEFAULT_SEEDS)

    elif experiment_id == 7:
        config["seeds"] = [42]  # Fixed seed for cross-pipeline
        if mode == "dry_run":
            config["prompt_bank"] = {
                "techno_baseline": PROMPT_BANK["techno_baseline"],
            }
        else:
            # Cross-pipeline uses 3 prompts
            config["prompt_bank"] = {
                "techno_baseline": PROMPT_BANK["techno_baseline"],
                "jazz_piano": PROMPT_BANK["jazz_piano"],
                "ambient_synth": PROMPT_BANK["ambient_synth"],
            }

    return config


# ═══════════════════════════════════════════════════════════════════════════════
# Group Entry Points
# ═══════════════════════════════════════════════════════════════════════════════

def run_group_a(mode="dry_run", output_root=None, device="cuda", pipelines=None):
    """Execute Group A experiments (Exp 1–4): baselines, step count, guidance, prompts.

    Parameters
    ----------
    mode : str
        ``"dry_run"`` or ``"full"``.
    output_root : str or Path or None
        Override for the Group A experiment directory. Defaults to
        ``hw15_experiments/group_a_audio_diffusion/<mode>/``.
    device : str
        Target device.
    pipelines : dict or None
        Pre-loaded pipelines. If None, pipelines are loaded here.

    Returns
    -------
    dict
        Summary with call counts per experiment.
    """
    if output_root is None:
        output_root = EXPERIMENTS_DIR / "group_a_audio_diffusion"

    output_root = Path(output_root)
    checkpoint_path = output_root / "checkpoint.json"
    log_path = PRINTOUTS_DIR / f"group_a_{mode}_log.txt"

    # Load pipelines if not provided
    own_pipelines = pipelines is None
    if own_pipelines:
        pipelines = {}
        for pname in PIPELINE_CONFIGS:
            pipelines[pname] = load_pipeline(pname, PIPELINE_CONFIGS, device)

    reset_counters()
    summary = {}

    try:
        with TeeLogger(log_path):
            print(f"\n{'='*70}")
            print(f"[GROUP A] Starting — mode={mode}")
            print(f"[GROUP A] Output root: {output_root}")
            print(f"[GROUP A] Timestamp: {now_iso()}")
            print(f"{'='*70}")

            # Experiment 1 — Baselines
            cfg1 = build_experiment_configs(1, mode)
            calls_1 = run_baseline_experiment(
                pipelines, cfg1["pipeline_configs"], output_root,
                checkpoint_path, CHECKPOINT_EVERY, device,
            )
            summary["exp1_baselines"] = calls_1

            # Experiment 2 — Step Count Sweep
            cfg2 = build_experiment_configs(2, mode)
            calls_2 = run_step_count_experiment(
                pipelines, cfg2["pipeline_configs"], cfg2["step_values"],
                cfg2["seeds"], output_root, checkpoint_path,
                CHECKPOINT_EVERY, device,
            )
            summary["exp2_step_count"] = calls_2

            # Experiment 3 — Guidance Scale
            cfg3 = build_experiment_configs(3, mode)
            calls_3 = run_guidance_experiment(
                pipelines, cfg3["pipeline_configs"], cfg3["guidance_values"],
                cfg3["seeds"], output_root, checkpoint_path,
                CHECKPOINT_EVERY, device,
            )
            summary["exp3_guidance_scale"] = calls_3

            # Experiment 4 — Prompt Variation
            cfg4 = build_experiment_configs(4, mode)
            calls_4 = run_prompt_experiment(
                pipelines, cfg4["pipeline_configs"], cfg4["prompt_bank"],
                cfg4["seeds"], output_root, checkpoint_path,
                CHECKPOINT_EVERY, device,
            )
            summary["exp4_prompt_variation"] = calls_4

            total = sum(summary.values())
            print(f"\n{'='*70}")
            print(f"[GROUP A] Complete — {total} total calls")
            print(f"[GROUP A] Timestamp: {now_iso()}")
            print(f"{'='*70}")

    finally:
        if own_pipelines:
            cleanup_model(*pipelines.values())

    return summary


def run_group_b(mode="dry_run", output_root=None, device="cuda", pipelines=None,
                best_settings=None):
    """Execute Group B experiments (Exp 5–7): duration, seed, cross-pipeline.

    Parameters
    ----------
    mode : str
        ``"dry_run"`` or ``"full"``.
    output_root : str or Path or None
        Override for the Group B experiment directory. Defaults to
        ``hw15_experiments/group_b_duration_seed_cross/<mode>/``.
    device : str
        Target device.
    pipelines : dict or None
        Pre-loaded pipelines. If None, pipelines are loaded here.
    best_settings : dict or None
        Per-pipeline Exp 7 settings (steps and guidance) from Group A. Passed to Exp 7.

    Returns
    -------
    dict
        Summary with call counts per experiment.
    """
    if output_root is None:
        output_root = EXPERIMENTS_DIR / "group_b_duration_seed_cross"

    output_root = Path(output_root)
    checkpoint_path = output_root / "checkpoint.json"
    log_path = PRINTOUTS_DIR / f"group_b_{mode}_log.txt"

    # Load pipelines if not provided
    own_pipelines = pipelines is None
    if own_pipelines:
        pipelines = {}
        for pname in PIPELINE_CONFIGS:
            pipelines[pname] = load_pipeline(pname, PIPELINE_CONFIGS, device)

    reset_counters()
    summary = {}

    try:
        with TeeLogger(log_path):
            print(f"\n{'='*70}")
            print(f"[GROUP B] Starting — mode={mode}")
            print(f"[GROUP B] Output root: {output_root}")
            print(f"[GROUP B] Timestamp: {now_iso()}")
            print(f"{'='*70}")

            # Experiment 5 — Duration Sweep
            cfg5 = build_experiment_configs(5, mode)
            calls_5 = run_duration_experiment(
                pipelines, cfg5["pipeline_configs"], cfg5["duration_values"],
                cfg5["seeds"], output_root, checkpoint_path,
                CHECKPOINT_EVERY, device,
            )
            summary["exp5_duration"] = calls_5

            # Experiment 6 — Seed Reproducibility
            cfg6 = build_experiment_configs(6, mode)
            calls_6 = run_seed_experiment(
                pipelines, cfg6["pipeline_configs"], cfg6["seeds"],
                output_root, checkpoint_path, CHECKPOINT_EVERY, device,
            )
            summary["exp6_seed_reproducibility"] = calls_6

            # Experiment 7 — Cross-Pipeline Synthesis
            cfg7 = build_experiment_configs(7, mode)
            calls_7 = run_cross_pipeline_experiment(
                pipelines, cfg7["pipeline_configs"], cfg7["prompt_bank"],
                output_root, checkpoint_path, CHECKPOINT_EVERY, device,
                best_settings=best_settings,
            )
            summary["exp7_cross_pipeline"] = calls_7

            total = sum(summary.values())
            print(f"\n{'='*70}")
            print(f"[GROUP B] Complete — {total} total calls")
            print(f"[GROUP B] Timestamp: {now_iso()}")
            print(f"{'='*70}")

    finally:
        if own_pipelines:
            cleanup_model(*pipelines.values())

    return summary


# ═══════════════════════════════════════════════════════════════════════════════
# Main Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

def main(group=None, mode="dry_run", device="cuda", pipelines=None,
         best_settings=None):
    """CLI or notebook-callable entry point.

    Parameters
    ----------
    group : str or None
        ``"a"``, ``"b"``, or ``None`` (runs both).
    mode : str
        ``"dry_run"`` or ``"full"``.
    device : str
        Target device.
    pipelines : dict or None
        Pre-loaded pipelines.
    best_settings : dict or None
        Per-pipeline Exp 7 settings (steps and guidance).

    Returns
    -------
    dict
        Combined summary from all executed groups.
    """
    results = {}

    if group is None or group.lower() == "a":
        results["group_a"] = run_group_a(mode=mode, device=device,
                                         pipelines=pipelines)

    if group is None or group.lower() == "b":
        results["group_b"] = run_group_b(mode=mode, device=device,
                                         pipelines=pipelines,
                                         best_settings=best_settings)

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="HW15 Experiment Orchestrator")
    parser.add_argument("--group", choices=["a", "b"], default=None,
                        help="Run only group A or B (default: both)")
    parser.add_argument("--mode", choices=["dry_run", "full"], default="dry_run",
                        help="Execution mode (default: dry_run)")
    parser.add_argument("--device", default="cuda",
                        help="Device for pipeline execution (default: cuda)")
    args = parser.parse_args()

    main(group=args.group, mode=args.mode, device=args.device)
