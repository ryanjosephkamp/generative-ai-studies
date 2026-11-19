# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 9 – Denoising and Classifier-Free Guidance with Stable Diffusion
# Date: February 26, 2026
# kamp_hw9.py

"""
Main orchestrator script for the HW9 Stable Diffusion parametric study.
Runs a comprehensive experiment varying num_inference_steps and guidance_scale,
generates analysis visualizations, and produces academic reports (Markdown + LaTeX).

Usage:
    python kamp_hw9.py                          # Minimal preset (4 cases)
    python kamp_hw9.py --preset full            # Full sweep (961 cases)
    python kamp_hw9.py --preset custom \\
        --min-steps 0 --max-steps 30 --step-inc 5 \\
        --min-guidance 0 --max-guidance 15 --guidance-inc 2.5
"""

import os
import sys
import argparse
import json
import time
import datetime

# Ensure the hw9_scripts directory is on the path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from config import (
    AUTHOR_INFO, COURSE_INFO, DEFAULT_PARAMS,
    MINIMAL_PRESET, FULL_PRESET,
    get_console_banner, generate_param_grid, get_preset,
)
from utils import (
    TeeLogger, setup_experiment_dir,
    print_section_header, print_subsection_header,
    format_time, get_device_info,
)
from sd_experiment import load_pipeline, run_experiment
from sd_analysis import run_analysis
from report_generator import generate_reports


# ============================================================================
# Argument Parsing
# ============================================================================

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="HW9: Stable Diffusion Denoising & Classifier-Free Guidance Parametric Study",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python kamp_hw9.py                                    # Minimal (4 cases)
  python kamp_hw9.py --preset full                      # Full sweep (961 cases)
  python kamp_hw9.py --preset custom --min-steps 0 --max-steps 20 --step-inc 10
        """,
    )

    # Preset selection
    parser.add_argument(
        "--preset", type=str, default="minimal",
        choices=["minimal", "full", "custom"],
        help="Parameter preset: 'minimal' (4 cases), 'full' (961 cases), 'custom'",
    )

    # Custom parameter ranges
    parser.add_argument("--min-steps", type=int, default=None, help="Min num_inference_steps")
    parser.add_argument("--max-steps", type=int, default=None, help="Max num_inference_steps")
    parser.add_argument("--step-inc", type=int, default=None, help="Step increment")
    parser.add_argument("--min-guidance", type=float, default=None, help="Min guidance_scale")
    parser.add_argument("--max-guidance", type=float, default=None, help="Max guidance_scale")
    parser.add_argument("--guidance-inc", type=float, default=None, help="Guidance increment")

    # Generation settings
    parser.add_argument("--seed", type=int, default=DEFAULT_PARAMS["seed"], help="Random seed")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PARAMS["prompt"], help="Text prompt")
    parser.add_argument("--height", type=int, default=DEFAULT_PARAMS["height"], help="Image height")
    parser.add_argument("--width", type=int, default=DEFAULT_PARAMS["width"], help="Image width")
    parser.add_argument("--model-id", type=str, default=DEFAULT_PARAMS["model_id"], help="Model ID")

    # Output settings
    parser.add_argument(
        "--output-dir", type=str, default="hw9_experiments",
        help="Base output directory",
    )

    # Flags
    parser.add_argument("--verbose", action="store_true", help="Verbose output per case")

    return parser.parse_args()


def resolve_params(args) -> dict:
    """Resolve CLI arguments into a parameter configuration dict."""
    # Start with preset defaults
    if args.preset == "full":
        preset = FULL_PRESET.copy()
    elif args.preset == "custom":
        preset = MINIMAL_PRESET.copy()
    else:
        preset = MINIMAL_PRESET.copy()

    # Override with any explicitly provided CLI args
    if args.min_steps is not None:
        preset["min_steps"] = args.min_steps
    if args.max_steps is not None:
        preset["max_steps"] = args.max_steps
    if args.step_inc is not None:
        preset["step_inc"] = args.step_inc
    if args.min_guidance is not None:
        preset["min_guidance"] = args.min_guidance
    if args.max_guidance is not None:
        preset["max_guidance"] = args.max_guidance
    if args.guidance_inc is not None:
        preset["guidance_inc"] = args.guidance_inc

    return preset


# ============================================================================
# Main Orchestrator
# ============================================================================

def main():
    """Main entry point."""
    total_start = time.time()
    args = parse_args()

    # ---- 1. Print banner ----
    print(get_console_banner("kamp_hw9"))
    print()

    # ---- 2. Resolve parameters ----
    params = resolve_params(args)
    param_grid = generate_param_grid(
        params["min_steps"], params["max_steps"], params["step_inc"],
        params["min_guidance"], params["max_guidance"], params["guidance_inc"],
    )

    print_section_header("Experiment Configuration")
    print(f"  Preset:            {args.preset}")
    print(f"  Steps range:       {params['min_steps']} to {params['max_steps']} (inc={params['step_inc']})")
    print(f"  Guidance range:    {params['min_guidance']:.1f} to {params['max_guidance']:.1f} (inc={params['guidance_inc']:.1f})")
    print(f"  Total cases:       {len(param_grid)}")
    print(f"  Prompt:            \"{args.prompt}\"")
    print(f"  Seed:              {args.seed}")
    print(f"  Image size:        {args.height}×{args.width}")
    print(f"  Model:             {args.model_id}")
    print()

    # ---- 3. Setup experiment directory ----
    # Resolve output dir relative to the parent of hw9_scripts (i.e., kamp_hw9/)
    project_root = os.path.dirname(SCRIPT_DIR)
    output_base = os.path.join(project_root, args.output_dir)
    exp_dir = setup_experiment_dir(output_base)

    print(f"  Output directory:  {exp_dir}")
    print()

    # ---- 4. Start TeeLogger ----
    log_path = os.path.join(exp_dir, "console_printout.md")
    logger = TeeLogger(log_path)

    # Re-print the banner to ensure it's captured in the log
    print(get_console_banner("kamp_hw9"))
    print()

    # ---- 5. Device info ----
    print_section_header("System Information")
    device_info = get_device_info()
    for k, v in device_info.items():
        print(f"  {k}: {v}")
    print()

    # ---- 6. Save experiment config ----
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    config = {
        "timestamp": timestamp,
        "preset": args.preset,
        "param_grid_info": {
            "min_steps": params["min_steps"],
            "max_steps": params["max_steps"],
            "step_inc": params["step_inc"],
            "min_guidance": params["min_guidance"],
            "max_guidance": params["max_guidance"],
            "guidance_inc": params["guidance_inc"],
        },
        "total_cases": len(param_grid),
        "prompt": args.prompt,
        "seed": args.seed,
        "height": args.height,
        "width": args.width,
        "model_id": args.model_id,
        "platform": "Google Colab / Local",
        **device_info,
    }

    config_path = os.path.join(exp_dir, "experiment_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, default=str)
    print(f"  Config saved: {config_path}")
    print()

    # ---- 7. Load pipeline ----
    print_section_header("Loading Stable Diffusion Pipeline")
    pipe, device = load_pipeline(args.model_id)
    config["device"] = device
    print()

    # ---- 8. Run experiment ----
    metrics_df = run_experiment(
        pipe=pipe,
        param_grid=param_grid,
        prompt=args.prompt,
        seed=args.seed,
        height=args.height,
        width=args.width,
        exp_dir=exp_dir,
        device=device,
        verbose=args.verbose,
    )

    # ---- 9. Run analysis ----
    metrics_csv = os.path.join(exp_dir, "data", "metrics.csv")
    figure_paths = run_analysis(exp_dir, metrics_csv)

    # ---- 10. Generate experiment report ----
    report_paths = generate_reports(exp_dir, metrics_csv, figure_paths, config)

    # ---- 11. Summary ----
    total_elapsed = time.time() - total_start
    print_section_header("Experiment Complete")
    print(f"  Total cases:       {len(param_grid)}")
    print(f"  Total time:        {format_time(total_elapsed)}")
    print(f"  Experiment dir:    {exp_dir}")
    print(f"  Metrics CSV:       {metrics_csv}")
    print(f"  Experiment Report: {report_paths.get('experiment_report', 'N/A')}")
    print(f"  Console log:       {log_path}")
    print()
    print("  All outputs saved successfully.")
    print()
    print("  NOTE: Comprehensive IEEE markdown and LaTeX reports are")
    print("  composed separately after reviewing experiment results.")
    print()

    # ---- 12. Close logger ----
    logger.close()

    return exp_dir


if __name__ == "__main__":
    main()
