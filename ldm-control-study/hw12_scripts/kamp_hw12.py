"""
HW12 Main Orchestrator — Controllable Generation with Latent Diffusion Models
Course: CS6078 Generative AI, University of Cincinnati, Spring 2026
Author: Ryan Kamp

This script coordinates all experimental runs for the HW12 project.
Experiments are grouped by model to minimize loading overhead.
Supports checkpoint-based resumption for Colab session resilience.
"""

import argparse
import torch
import sys
from pathlib import Path

# Project setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "hw12_scripts"))

from hw12_data_utils import (
    EXPERIMENTS_DIR, PRINTOUTS_DIR, timer, init_csv, append_csv_row,
    save_checkpoint, load_checkpoint, cleanup_pipeline, TeeLogger,
    load_cached_image, now_iso
)
from hw12_experiment_runner import (
    run_ga17a, run_ga17b, run_ga17c, run_ga17d, run_ga17e, make_generator
)

# --- Shared seed sets ---
SEEDS_2 = [42, 123]
SEEDS_3 = [42, 123, 456]
SEEDS_10 = [42, 123, 456, 789, 1024, 2048, 3000, 4096, 5555, 9999]

# --- GA17C (SDXL Base 1.0 + Compel) model, prompts, and weights ---
COMPEL_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
COMPEL_MODEL_REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
COMPEL_CONTENT_PROMPT = "a humanoid robot eating pasta"
COMPEL_STYLE_PROMPTS = ["a van gogh painting", "a pencil sketch", "a watercolor painting"]
COMPEL_4B_CONTENT_WEIGHTS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
COMPEL_4C_RATIOS = [(0.8, 0.2), (0.5, 0.5), (0.2, 0.8)]
COMPEL_STEPS = 30


def compel_pair_prompt(content, style, w1, w2, operator="blend", brackets=False):
    """Compel syntax for two weighted prompts.

    Compel parses .blend() and .and() only after a parenthesized list. With
    brackets=True this returns the square-bracket form used in the March 2026
    run, which Compel reads as one literal prompt with no weights.
    """
    left, right = ("[", "]") if brackets else ("(", ")")
    return f'{left}"{content}", "{style}"{right}.{operator}({w1}, {w2})'

# --- Console capture ---
LOG_PATH = PRINTOUTS_DIR / "kamp_hw12_execution_log.txt"

# --- Exp 1 baseline CSV (shared across groups) ---
EXP1_DIR = EXPERIMENTS_DIR / "exp1_baselines"
EXP1_CSV_HEADER = [
    "experiment", "script", "seed", "prompt", "strength",
    "num_inference_steps", "guidance_scale", "image_path",
    "generation_time_sec", "timestamp"
]

# --- Exp 7 seed sensitivity CSV (shared across groups) ---
EXP7_DIR = EXPERIMENTS_DIR / "exp7_seed_sensitivity"
EXP7_CSV_HEADER = [
    "experiment", "script", "seed", "prompt", "parameters_json",
    "image_path", "generation_time_sec", "timestamp"
]


def parse_args():
    """Parse CLI arguments for selective execution."""
    parser = argparse.ArgumentParser(
        description="HW12 Experiment Orchestrator — Controllable Diffusion Model Generation"
    )
    parser.add_argument(
        "--groups", nargs="+", default=["A", "B", "C", "D", "E"],
        choices=["A", "B", "C", "D", "E"],
        help="Execution groups to run (default: all). E.g., --groups A C"
    )
    parser.add_argument(
        "--experiments", nargs="+", type=int, default=None,
        help="Specific experiment numbers to run within groups (default: all). "
             "E.g., --experiments 1 2 7"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from last checkpoint"
    )
    parser.add_argument(
        "--no-log", action="store_true",
        help="Disable TeeLogger console capture"
    )
    return parser.parse_args()


def main():
    """Main entry point. Runs execution groups with checkpointing."""
    args = parse_args()

    tee = None
    if not args.no_log:
        tee = TeeLogger(LOG_PATH).start()

    print(f"[ORCHESTRATOR] Started: {now_iso()}")
    print(f"[ORCHESTRATOR] CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[ORCHESTRATOR] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[ORCHESTRATOR] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"[ORCHESTRATOR] Groups: {args.groups}")
    print(f"[ORCHESTRATOR] Experiments filter: {args.experiments or 'all'}")

    # Check for checkpoint
    completed_groups = set()
    if args.resume:
        checkpoint = load_checkpoint()
        if checkpoint:
            completed_groups = set(checkpoint.get("completed_groups", []))
            print(f"[ORCHESTRATOR] Resuming. Completed groups: {completed_groups}")

    try:
        for group in args.groups:
            if group in completed_groups:
                print(f"[ORCHESTRATOR] Skipping Group {group} (already completed)")
                continue

            group_func = {
                "A": run_group_a,
                "B": run_group_b,
                "C": run_group_c,
                "D": run_group_d,
                "E": run_group_e,
            }[group]

            group_func(experiment_filter=args.experiments)
            completed_groups.add(group)
            save_checkpoint({
                "completed_groups": sorted(list(completed_groups)),
                "last_completed_step": f"Group {group}"
            })

        print(f"\n[ORCHESTRATOR] All requested experiments complete: {now_iso()}")

    except Exception as e:
        print(f"\n[ORCHESTRATOR] ERROR: {e}")
        import traceback
        traceback.print_exc()
        save_checkpoint({
            "completed_groups": sorted(list(completed_groups)),
            "error": str(e)
        })
        raise
    finally:
        if tee:
            tee.stop()


# ========================================================================
# EXECUTION GROUP A — SDXL Refiner 1.0
# Experiments: 1 (GA17A baseline), 2 (strength sweep), 7 (GA17A seeds)
# ========================================================================

def run_group_a(experiment_filter=None):
    """Group A: SDXL Refiner 1.0 — Exp 1 (GA17A), Exp 2 (full), Exp 7 (GA17A seeds)"""
    from diffusers import StableDiffusionXLImg2ImgPipeline
    print(f"\n{'='*60}")
    print(f"[GROUP A] Loading SDXL Refiner 1.0...")

    pipeline = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-refiner-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
    ).to("cuda")
    print("[GROUP A] Model loaded.")

    init_image = load_cached_image("toy_astronauts")
    alt_image = load_cached_image("dog_bench_image")
    default_prompt = "Astronaut in a jungle, cold color palette, muted colors, detailed, 8k"

    run_exps = experiment_filter or [1, 2, 7]

    # --- Exp 1: GA17A Baseline ---
    if 1 in run_exps:
        print("\n[GROUP A] Exp 1: GA17A Baseline")
        exp1_csv = init_csv(EXP1_DIR / "exp1_baselines.csv", EXP1_CSV_HEADER)
        run_ga17a(pipeline, default_prompt, init_image, 0.5, 42,
                  EXP1_DIR, exp1_csv, sub_experiment="baseline",
                  extra_meta={"experiment": "exp1", "prompt_type": "default"})

    # --- Exp 2: Strength–Semantics Trade-Off ---
    if 2 in run_exps:
        print("\n[GROUP A] Exp 2: Strength sweep")
        exp2_dir = EXPERIMENTS_DIR / "exp2_ga17a_strength"
        exp2_csv = init_csv(exp2_dir / "exp2_ga17a_strength.csv", [
            "experiment", "sub_experiment", "script", "seed", "prompt", "prompt_type",
            "input_image", "strength", "guidance_scale", "num_inference_steps",
            "image_path", "generation_time_sec", "timestamp"
        ])

        # Sub-experiment 2A: Strength sweep (10 values x 3 seeds = 30 images)
        print("  [2A] Strength sweep: 10 values x 3 seeds")
        strengths = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        for s in strengths:
            for seed in SEEDS_3:
                run_ga17a(pipeline, default_prompt, init_image, s, seed,
                          exp2_dir, exp2_csv, sub_experiment="2a",
                          extra_meta={"experiment": "exp2", "prompt_type": "default"})

        # Sub-experiment 2B: Prompt variation (3 prompts x 3 strengths x 2 seeds = 18 images)
        print("  [2B] Prompt variation: 3 prompts x 3 strengths x 2 seeds")
        prompts_2b = {
            "minimal": "jungle scene",
            "default": default_prompt,
            "detailed": "A photorealistic astronaut exploring a dense tropical jungle, "
                        "bioluminescent plants, dramatic volumetric lighting, cold blue-green "
                        "color palette, ultra-detailed, 8k resolution",
        }
        for ptype, prompt in prompts_2b.items():
            for s in [0.3, 0.5, 0.7]:
                for seed in SEEDS_2:
                    run_ga17a(pipeline, prompt, init_image, s, seed,
                              exp2_dir, exp2_csv, sub_experiment=f"2b_{ptype}",
                              extra_meta={"experiment": "exp2", "prompt_type": ptype})

        # Sub-experiment 2C: Alternative input image (4 strengths x 2 seeds = 8 images)
        print("  [2C] Alternative input: 4 strengths x 2 seeds")
        for s in [0.3, 0.5, 0.7, 0.9]:
            for seed in SEEDS_2:
                run_ga17a(pipeline, default_prompt, alt_image, s, seed,
                          exp2_dir, exp2_csv, sub_experiment="2c",
                          extra_meta={"experiment": "exp2", "prompt_type": "default",
                                      "input_image": "dog_bench_image"})

    # --- Exp 7: Seed Sensitivity (GA17A) ---
    if 7 in run_exps:
        print("\n[GROUP A] Exp 7: Seed sensitivity (GA17A)")
        exp7_csv = init_csv(EXP7_DIR / "exp7_seed_sensitivity.csv", EXP7_CSV_HEADER)
        for seed in SEEDS_10:
            run_ga17a(pipeline, default_prompt, init_image, 0.5, seed,
                      EXP7_DIR, exp7_csv, sub_experiment="seed",
                      extra_meta={"experiment": "exp7"})

    # Unload
    cleanup_pipeline(pipeline, "SDXL Refiner 1.0")
    print(f"[GROUP A] Complete.")


# ========================================================================
# EXECUTION GROUP B — SDXL Base 1.0 (Inpaint)
# Experiments: 1 (GA17B baseline), 3 (inpainting params), 7 (GA17B seeds)
# ========================================================================

def run_group_b(experiment_filter=None):
    """Group B: SDXL Base 1.0 Inpaint — Exp 1 (GA17B), Exp 3 (full), Exp 7 (GA17B seeds)"""
    from diffusers import StableDiffusionXLInpaintPipeline
    print(f"\n{'='*60}")
    print(f"[GROUP B] Loading SDXL Base 1.0 (Inpaint)...")

    pipeline = StableDiffusionXLInpaintPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
    ).to("cuda")
    print("[GROUP B] Model loaded.")

    init_image = load_cached_image("dog_bench_image").resize((512, 512))
    mask_image = load_cached_image("dog_bench_mask").resize((512, 512))
    default_prompt = "A majestic tiger sitting on a bench"

    run_exps = experiment_filter or [1, 3, 7]

    # --- Exp 1: GA17B Baseline ---
    if 1 in run_exps:
        print("\n[GROUP B] Exp 1: GA17B Baseline")
        exp1_csv = init_csv(EXP1_DIR / "exp1_baselines.csv", EXP1_CSV_HEADER)
        run_ga17b(pipeline, default_prompt, init_image, mask_image,
                  0.80, 50, 42, EXP1_DIR, exp1_csv, sub_experiment="baseline",
                  extra_meta={"experiment": "exp1", "prompt_type": "default"})

    # --- Exp 3: Inpainting Parameter Interactions ---
    if 3 in run_exps:
        print("\n[GROUP B] Exp 3: Inpainting parameter sweeps")
        exp3_dir = EXPERIMENTS_DIR / "exp3_ga17b_inpainting"
        exp3_csv = init_csv(exp3_dir / "exp3_ga17b_inpainting.csv", [
            "experiment", "sub_experiment", "script", "seed", "prompt", "prompt_type",
            "strength", "num_inference_steps", "effective_steps", "guidance_scale",
            "image_path", "generation_time_sec", "timestamp"
        ])

        # Sub-experiment 3A: Strength sweep (6 x 3 = 18)
        print("  [3A] Strength sweep: 6 values x 3 seeds")
        for s in [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]:
            for seed in SEEDS_3:
                run_ga17b(pipeline, default_prompt, init_image, mask_image,
                          s, 50, seed, exp3_dir, exp3_csv, sub_experiment="3a")

        # Sub-experiment 3B: Inference steps sweep (5 x 2 = 10)
        print("  [3B] Inference steps sweep: 5 values x 2 seeds")
        for steps in [20, 35, 50, 75, 100]:
            for seed in SEEDS_2:
                run_ga17b(pipeline, default_prompt, init_image, mask_image,
                          0.80, steps, seed, exp3_dir, exp3_csv, sub_experiment="3b")

        # Sub-experiment 3C: Prompt specificity (3 x 2 = 6)
        print("  [3C] Prompt specificity: 3 prompts x 2 seeds")
        prompts_3c = {
            "minimal": "A tiger",
            "default": "A majestic tiger sitting on a bench",
            "detailed": "A majestic Bengal tiger with vivid orange fur and black stripes "
                        "sitting regally on a wooden park bench, photorealistic, natural lighting",
        }
        for ptype, prompt in prompts_3c.items():
            for seed in SEEDS_2:
                run_ga17b(pipeline, prompt, init_image, mask_image,
                          0.80, 50, seed, exp3_dir, exp3_csv, sub_experiment=f"3c_{ptype}",
                          extra_meta={"prompt_type": ptype})

        # Sub-experiment 3D: Equivalent denoising budget (5 x 2 = 10)
        print("  [3D] Iso-budget pairs: 5 pairs x 2 seeds")
        iso_budget_pairs = [(0.80, 50), (0.67, 60), (0.57, 70), (0.50, 80), (1.00, 40)]
        for s, steps in iso_budget_pairs:
            for seed in SEEDS_2:
                run_ga17b(pipeline, default_prompt, init_image, mask_image,
                          s, steps, seed, exp3_dir, exp3_csv, sub_experiment="3d")

        # Sub-experiment 3E: Multi-prompt inpainting (5 x 2 = 10)
        print("  [3E] Multi-prompt inpainting: 5 prompts x 2 seeds")
        prompts_3e = [
            "A majestic tiger sitting on a bench",
            "A fluffy white cat sitting on a bench",
            "A colorful parrot perched on a bench",
            "An empty bench in a park",
            "A small child sitting on a bench",
        ]
        for prompt in prompts_3e:
            for seed in SEEDS_2:
                run_ga17b(pipeline, prompt, init_image, mask_image,
                          0.80, 50, seed, exp3_dir, exp3_csv, sub_experiment="3e")

    # --- Exp 7: Seed Sensitivity (GA17B) ---
    if 7 in run_exps:
        print("\n[GROUP B] Exp 7: Seed sensitivity (GA17B)")
        exp7_csv = init_csv(EXP7_DIR / "exp7_seed_sensitivity.csv", EXP7_CSV_HEADER)
        for seed in SEEDS_10:
            run_ga17b(pipeline, default_prompt, init_image, mask_image,
                      0.80, 50, seed, EXP7_DIR, exp7_csv, sub_experiment="seed",
                      extra_meta={"experiment": "exp7"})

    cleanup_pipeline(pipeline, "SDXL Base 1.0 (Inpaint)")
    print(f"[GROUP B] Complete.")


# ========================================================================
# EXECUTION GROUP C — SDXL Base 1.0 + Compel
# Experiments: 1 (GA17C baseline), 4 (prompt weighting), 7 (GA17C seeds)
# ========================================================================

def run_group_c(experiment_filter=None):
    """Group C: SDXL Base 1.0 + Compel — Exp 1 (GA17C), Exp 4 (full), Exp 7 (GA17C seeds)"""
    from diffusers import DiffusionPipeline
    from compel_weighting import SDXLPromptEncoder
    print(f"\n{'='*60}")
    print(f"[GROUP C] Loading SDXL Base 1.0 + Compel...")

    pipeline = DiffusionPipeline.from_pretrained(
        COMPEL_MODEL_ID,
        revision=COMPEL_MODEL_REVISION,
        torch_dtype=torch.float16,
        variant="fp16",
    ).to("cuda")

    # Compel with penultimate hidden states and the pooled embedding of the
    # second text encoder; .blend() and .and() weights are applied (compel_weighting.py).
    compel = SDXLPromptEncoder.from_pipeline(pipeline)
    print("[GROUP C] Model + Compel loaded.")

    run_exps = experiment_filter or [1, 4, 7]

    # --- Exp 1: GA17C Baseline (3 images: plain, emphasis, two-prompt conjunction) ---
    if 1 in run_exps:
        print("\n[GROUP C] Exp 1: GA17C Baseline (3 prompts)")
        exp1_csv = init_csv(EXP1_DIR / "exp1_baselines.csv", EXP1_CSV_HEADER)
        baseline_prompts = [
            COMPEL_CONTENT_PROMPT,
            "a humanoid+++ robot eating pasta",
            compel_pair_prompt(COMPEL_CONTENT_PROMPT, "a van gogh painting", 0.8, 0.2, "and"),
        ]
        for i, prompt_raw in enumerate(baseline_prompts):
            run_ga17c(pipeline, compel, prompt_raw, 42, 30,
                      EXP1_DIR, exp1_csv, sub_experiment=f"baseline_c{i+1}",
                      extra_meta={"experiment": "exp1"})

    # --- Exp 4: Prompt Weighting and Embedding Blending ---
    if 4 in run_exps:
        print("\n[GROUP C] Exp 4: Prompt weighting experiments")
        exp4_dir = EXPERIMENTS_DIR / "exp4_ga17c_compel"
        exp4_csv = init_csv(exp4_dir / "exp4_ga17c_compel.csv", [
            "experiment", "sub_experiment", "script", "seed", "prompt_raw",
            "content_prompt", "style_prompt", "weight_content", "weight_style",
            "token_emphasis", "approximate_scale_factor", "num_inference_steps",
            "image_path", "generation_time_sec", "timestamp"
        ])

        # Sub-experiment 4A: Token emphasis sweep (9 levels x 3 seeds = 27)
        # Compel multiplies the word's weight by 1.1 per "+" and 0.9 per "-".
        print("  [4A] Token emphasis: 9 levels x 3 seeds")
        emphasis_levels = {
            "---": ("a humanoid--- robot eating pasta", round(0.9 ** 3, 4)),
            "--": ("a humanoid-- robot eating pasta", round(0.9 ** 2, 4)),
            "-": ("a humanoid- robot eating pasta", 0.9),
            "baseline": ("a humanoid robot eating pasta", 1.0),
            "+": ("a humanoid+ robot eating pasta", 1.1),
            "++": ("a humanoid++ robot eating pasta", round(1.1 ** 2, 4)),
            "+++": ("a humanoid+++ robot eating pasta", round(1.1 ** 3, 4)),
            "++++": ("a humanoid++++ robot eating pasta", round(1.1 ** 4, 4)),
            "+++++": ("a humanoid+++++ robot eating pasta", round(1.1 ** 5, 4)),
        }
        for emph_label, (prompt_raw, scale) in emphasis_levels.items():
            for seed in SEEDS_3:
                run_ga17c(pipeline, compel, prompt_raw, seed, 30,
                          exp4_dir, exp4_csv, sub_experiment=f"4a_{emph_label}",
                          extra_meta={"token_emphasis": emph_label, "approx_scale": scale})

        # Sub-experiment 4B: Blending ratio sweep (9 ratios x 2 seeds = 18)
        print("  [4B] Blending ratio sweep: 9 ratios x 2 seeds")
        content_prompt = COMPEL_CONTENT_PROMPT
        style_prompt = COMPEL_STYLE_PROMPTS[0]
        for w1 in COMPEL_4B_CONTENT_WEIGHTS:
            w2 = round(1.0 - w1, 1)
            blend_raw = compel_pair_prompt(content_prompt, style_prompt, w1, w2, "blend")
            for seed in SEEDS_2:
                run_ga17c(pipeline, compel, blend_raw, seed, 30,
                          exp4_dir, exp4_csv, sub_experiment=f"4b_w{w1:.1f}",
                          extra_meta={"content_prompt": content_prompt,
                                      "style_prompt": style_prompt,
                                      "weight_content": w1, "weight_style": w2})

        # Sub-experiment 4C: Alternative style prompts (3 styles x 3 ratios x 2 seeds = 18)
        print("  [4C] Alternative styles: 3 styles x 3 ratios x 2 seeds")
        for style in COMPEL_STYLE_PROMPTS:
            for w1, w2 in COMPEL_4C_RATIOS:
                blend_raw = compel_pair_prompt(content_prompt, style, w1, w2, "blend")
                for seed in SEEDS_2:
                    run_ga17c(pipeline, compel, blend_raw, seed, 30,
                              exp4_dir, exp4_csv, sub_experiment=f"4c_{style[:6]}_{w1:.1f}",
                              extra_meta={"content_prompt": content_prompt,
                                          "style_prompt": style,
                                          "weight_content": w1, "weight_style": w2})

    # --- Exp 7: Seed Sensitivity (GA17C) ---
    if 7 in run_exps:
        print("\n[GROUP C] Exp 7: Seed sensitivity (GA17C)")
        exp7_csv = init_csv(EXP7_DIR / "exp7_seed_sensitivity.csv", EXP7_CSV_HEADER)
        baseline_prompt = "a humanoid robot eating pasta"
        for seed in SEEDS_10:
            run_ga17c(pipeline, compel, baseline_prompt, seed, 30,
                      EXP7_DIR, exp7_csv, sub_experiment="seed",
                      extra_meta={"experiment": "exp7"})

    cleanup_pipeline(pipeline, "SDXL Base 1.0 (Compel)")
    print(f"[GROUP C] Complete.")


# ========================================================================
# EXECUTION GROUP D — SD v1.4 (SEGA)
# Experiments: 1 (GA17D baseline), 5 (SEGA sensitivity), 7 (GA17D seeds)
# ========================================================================

def run_group_d(experiment_filter=None):
    """Group D: SD v1.4 SEGA — Exp 1 (GA17D), Exp 5 (full), Exp 7 (GA17D seeds)"""
    from diffusers import SemanticStableDiffusionPipeline
    print(f"\n{'='*60}")
    print(f"[GROUP D] Loading SD v1.4 (SEGA)...")

    pipeline = SemanticStableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4",
        torch_dtype=torch.float16,
        variant="fp16",
    ).to("cuda")
    print("[GROUP D] Model loaded.")

    base_prompt = "a photo of the face of a man"
    neg_prompt = "low quality, deformed"
    # Defaults from the course's GA17D script
    DEFAULT_WARMUP = 10
    DEFAULT_THRESHOLD = 0.99
    DEFAULT_MOMENTUM = 0.3
    DEFAULT_MOM_BETA = 0.6

    run_exps = experiment_filter or [1, 5, 7]

    # --- Exp 1: GA17D Baseline (4 images: no edit, smile, glasses, smile+glasses) ---
    if 1 in run_exps:
        print("\n[GROUP D] Exp 1: GA17D Baseline (4 variants)")
        exp1_csv = init_csv(EXP1_DIR / "exp1_baselines.csv", EXP1_CSV_HEADER)

        # 1. No editing (baseline face)
        run_ga17d(pipeline, base_prompt, neg_prompt,
                  None, None, None, None,  # no editing params
                  None, None, None,
                  96, 50, EXP1_DIR, exp1_csv, sub_experiment="baseline_d1_noedit",
                  extra_meta={"experiment": "exp1"})

        # 2. Smile
        run_ga17d(pipeline, base_prompt, neg_prompt,
                  "smiling, smile", 4, 10, 0.99,
                  0.3, 0.6, False,
                  96, 50, EXP1_DIR, exp1_csv, sub_experiment="baseline_d2_smile",
                  extra_meta={"experiment": "exp1"})

        # 3. Glasses
        run_ga17d(pipeline, base_prompt, neg_prompt,
                  "glasses, wearing glasses", 4, 10, 0.99,
                  0.3, 0.6, False,
                  96, 50, EXP1_DIR, exp1_csv, sub_experiment="baseline_d3_glasses",
                  extra_meta={"experiment": "exp1"})

        # 4. Smile + Glasses (dual edit)
        run_ga17d(pipeline, base_prompt, neg_prompt,
                  ["smiling, smile", "glasses, wearing glasses"],
                  [6, 6], [10, 10], [0.99, 0.99],
                  0.3, 0.6, [False, False],
                  96, 50, EXP1_DIR, exp1_csv, sub_experiment="baseline_d4_both",
                  extra_meta={"experiment": "exp1"})

    # --- Exp 5: SEGA Parameter Sensitivity ---
    if 5 in run_exps:
        print("\n[GROUP D] Exp 5: SEGA parameter sensitivity")
        exp5_dir = EXPERIMENTS_DIR / "exp5_ga17d_sega"
        exp5_csv = init_csv(exp5_dir / "exp5_ga17d_sega.csv", [
            "experiment", "sub_experiment", "script", "seed", "base_prompt",
            "edit_concepts", "edit_guidance_scale", "edit_warmup_steps",
            "edit_threshold", "edit_momentum_scale", "edit_mom_beta",
            "reverse_editing_direction", "num_inference_steps",
            "image_path", "generation_time_sec", "timestamp"
        ])

        # Sub-experiment 5A: Guidance scale sweep (8 x 3 = 24)
        print("  [5A] Guidance scale sweep: 8 values x 3 seeds")
        for gs in [1, 2, 4, 6, 8, 12, 16, 20]:
            for seed in SEEDS_3:
                run_ga17d(pipeline, base_prompt, neg_prompt,
                          "smiling, smile", gs, DEFAULT_WARMUP, DEFAULT_THRESHOLD,
                          DEFAULT_MOMENTUM, DEFAULT_MOM_BETA, False,
                          seed, 50, exp5_dir, exp5_csv, sub_experiment=f"5a_gs{gs}")

        # Sub-experiment 5B: Threshold sweep (5 x 2 = 10)
        print("  [5B] Threshold sweep: 5 values x 2 seeds")
        for thresh in [0.75, 0.85, 0.90, 0.95, 0.99]:
            for seed in [96, 42]:
                run_ga17d(pipeline, base_prompt, neg_prompt,
                          "smiling, smile", 4, DEFAULT_WARMUP, thresh,
                          DEFAULT_MOMENTUM, DEFAULT_MOM_BETA, False,
                          seed, 50, exp5_dir, exp5_csv, sub_experiment=f"5b_t{thresh}")

        # Sub-experiment 5C: Warmup steps sweep (7 x 2 = 14)
        print("  [5C] Warmup steps sweep: 7 values x 2 seeds")
        for warmup in [0, 1, 3, 5, 8, 12, 20]:
            for seed in [96, 42]:
                run_ga17d(pipeline, base_prompt, neg_prompt,
                          "smiling, smile", 4, warmup, DEFAULT_THRESHOLD,
                          DEFAULT_MOMENTUM, DEFAULT_MOM_BETA, False,
                          seed, 50, exp5_dir, exp5_csv, sub_experiment=f"5c_w{warmup}")

        # Sub-experiment 5D: Attribute removal — glasses (5 x 2 = 10)
        print("  [5D] Attribute removal (glasses): 5 scales x 2 seeds")
        for gs in [2, 4, 6, 8, 12]:
            for seed in [96, 42]:
                run_ga17d(pipeline, base_prompt, neg_prompt,
                          "glasses, wearing glasses", gs, 1, DEFAULT_THRESHOLD,
                          DEFAULT_MOMENTUM, DEFAULT_MOM_BETA, True,
                          seed, 50, exp5_dir, exp5_csv, sub_experiment=f"5d_gs{gs}")

        # Sub-experiment 5E: Multi-attribute composition (7 x 2 = 14)
        print("  [5E] Multi-attribute composition: 7 combos x 2 seeds")
        multi_combos = [(2, 2), (4, 4), (6, 6), (8, 8), (4, 8), (8, 4), (2, 6)]
        for gs_smile, gs_glasses in multi_combos:
            for seed in [96, 42]:
                run_ga17d(pipeline, base_prompt, neg_prompt,
                          ["smiling, smile", "glasses, wearing glasses"],
                          [gs_smile, gs_glasses],
                          [DEFAULT_WARMUP, DEFAULT_WARMUP],
                          [DEFAULT_THRESHOLD, DEFAULT_THRESHOLD],
                          DEFAULT_MOMENTUM, DEFAULT_MOM_BETA,
                          [False, False],
                          seed, 50, exp5_dir, exp5_csv,
                          sub_experiment=f"5e_gs{gs_smile}_{gs_glasses}")

        # Sub-experiment 5F: Alternative concepts (3 x 1 = 3)
        print("  [5F] Alternative concepts: 3 concepts x 1 seed")
        alt_concepts = ["beard, facial hair", "young, youthful", "angry, frowning"]
        for concept in alt_concepts:
            run_ga17d(pipeline, base_prompt, neg_prompt,
                      concept, 4, DEFAULT_WARMUP, DEFAULT_THRESHOLD,
                      DEFAULT_MOMENTUM, DEFAULT_MOM_BETA, False,
                      96, 50, exp5_dir, exp5_csv,
                      sub_experiment=f"5f_{concept.split(',')[0]}")

    # --- Exp 7: Seed Sensitivity (GA17D) ---
    if 7 in run_exps:
        print("\n[GROUP D] Exp 7: Seed sensitivity (GA17D)")
        exp7_csv = init_csv(EXP7_DIR / "exp7_seed_sensitivity.csv", EXP7_CSV_HEADER)
        for seed in SEEDS_10:
            run_ga17d(pipeline, base_prompt, neg_prompt,
                      "smiling, smile", 4, DEFAULT_WARMUP, DEFAULT_THRESHOLD,
                      DEFAULT_MOMENTUM, DEFAULT_MOM_BETA, False,
                      seed, 50, EXP7_DIR, exp7_csv,
                      sub_experiment="seed", extra_meta={"experiment": "exp7"})

    cleanup_pipeline(pipeline, "SD v1.4 (SEGA)")
    print(f"[GROUP D] Complete.")


# ========================================================================
# EXECUTION GROUP E — SD v1.5 (LEDITS++)
# Experiments: 1 (GA17E baseline), 6 (LEDITS++ trade-off), 7 (GA17E seeds)
# ========================================================================

def run_group_e(experiment_filter=None):
    """Group E: SD v1.5 LEDITS++ — Exp 1 (GA17E), Exp 6 (full), Exp 7 (GA17E seeds)"""
    from diffusers import LEditsPPPipelineStableDiffusion
    print(f"\n{'='*60}")
    print(f"[GROUP E] Loading SD v1.5 (LEDITS++)...")

    pipeline = LEditsPPPipelineStableDiffusion.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        torch_dtype=torch.float16,
        variant="fp16",
    ).to("cuda")
    print("[GROUP E] Model loaded.")

    input_image = load_cached_image("man_in_glasses")

    run_exps = experiment_filter or [1, 6, 7]

    # --- Exp 1: GA17E Baseline ---
    if 1 in run_exps:
        print("\n[GROUP E] Exp 1: GA17E Baseline")
        exp1_csv = init_csv(EXP1_DIR / "exp1_baselines.csv", EXP1_CSV_HEADER)
        run_ga17e(pipeline, input_image,
                  ["glasses"], [True], [1.5], [0.95],
                  50, 0.2, 42,
                  EXP1_DIR, exp1_csv, sub_experiment="baseline",
                  extra_meta={"experiment": "exp1"})

    # --- Exp 6: LEDITS++ Inversion–Edit Trade-Off ---
    if 6 in run_exps:
        print("\n[GROUP E] Exp 6: LEDITS++ parameter sweeps")
        exp6_dir = EXPERIMENTS_DIR / "exp6_ga17e_ledits"
        exp6_csv = init_csv(exp6_dir / "exp6_ga17e_ledits.csv", [
            "experiment", "sub_experiment", "script", "seed", "input_image",
            "edit_concepts", "reverse_editing_direction", "skip",
            "num_inversion_steps", "edit_guidance_scale", "edit_threshold",
            "image_path", "inversion_time_sec", "editing_time_sec",
            "total_time_sec", "timestamp"
        ])

        # Sub-experiment 6A: Skip parameter sweep (7 x 3 = 21)
        print("  [6A] Skip sweep: 7 values x 3 seeds")
        for skip_val in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
            for seed in SEEDS_3:
                run_ga17e(pipeline, input_image,
                          ["glasses"], [True], [1.5], [0.95],
                          50, skip_val, seed,
                          exp6_dir, exp6_csv, sub_experiment=f"6a_skip{skip_val:.1f}")

        # Sub-experiment 6B: Inversion steps sweep (6 x 2 = 12)
        print("  [6B] Inversion steps sweep: 6 values x 2 seeds")
        for inv_steps in [10, 20, 30, 50, 75, 100]:
            for seed in SEEDS_2:
                run_ga17e(pipeline, input_image,
                          ["glasses"], [True], [1.5], [0.95],
                          inv_steps, 0.2, seed,
                          exp6_dir, exp6_csv, sub_experiment=f"6b_inv{inv_steps}")

        # Sub-experiment 6C: Edit guidance scale sweep (7 x 2 = 14)
        print("  [6C] Edit guidance scale: 7 values x 2 seeds")
        for egs in [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]:
            for seed in SEEDS_2:
                run_ga17e(pipeline, input_image,
                          ["glasses"], [True], [egs], [0.95],
                          50, 0.2, seed,
                          exp6_dir, exp6_csv, sub_experiment=f"6c_egs{egs}")

        # Sub-experiment 6D: Edit threshold sweep (5 x 2 = 10)
        print("  [6D] Edit threshold sweep: 5 values x 2 seeds")
        for thresh in [0.75, 0.85, 0.90, 0.95, 0.99]:
            for seed in SEEDS_2:
                run_ga17e(pipeline, input_image,
                          ["glasses"], [True], [1.5], [thresh],
                          50, 0.2, seed,
                          exp6_dir, exp6_csv, sub_experiment=f"6d_t{thresh}")

        # Sub-experiment 6E: Reconstruction fidelity (no edit) (6 x 1 = 6)
        print("  [6E] Reconstruction fidelity: 6 skip values")
        for skip_val in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
            run_ga17e(pipeline, input_image,
                      [], [], [], [],
                      50, skip_val, 42,
                      exp6_dir, exp6_csv, sub_experiment=f"6e_recon_skip{skip_val:.1f}",
                      apply_edit=False)

    # --- Exp 7: Seed Sensitivity (GA17E) ---
    if 7 in run_exps:
        print("\n[GROUP E] Exp 7: Seed sensitivity (GA17E)")
        exp7_csv = init_csv(EXP7_DIR / "exp7_seed_sensitivity.csv", EXP7_CSV_HEADER)
        for seed in SEEDS_10:
            run_ga17e(pipeline, input_image,
                      ["glasses"], [True], [1.5], [0.95],
                      50, 0.2, seed,
                      EXP7_DIR, exp7_csv, sub_experiment="seed",
                      extra_meta={"experiment": "exp7"})

    cleanup_pipeline(pipeline, "SD v1.5 (LEDITS++)")
    print(f"[GROUP E] Complete.")


if __name__ == "__main__":
    main()
