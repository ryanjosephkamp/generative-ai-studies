#!/usr/bin/env python3
"""
kamp_hw4.py - Main Orchestrator Script for AutoEncoder Experiments
CS6078 Generative AI - Homework 4
University of Cincinnati

This script provides a unified interface to run one or more of the three
AutoEncoder experiments:
    1. Experiment 1 (kamp_hw4_1.py): Batch size variations
    2. Experiment 2 (kamp_hw4_2.py): Multiple epochs training
    3. Experiment 3 (kamp_hw4_3.py): Advanced experiments (all suggested ideas)

Usage:
    python kamp_hw4.py --experiments 1 2 3
    python kamp_hw4.py --experiments 1 --batch_size 128
    python kamp_hw4.py --experiments 2 --epochs 5
    python kamp_hw4.py --experiments 3 --ideas latent sigmoid lr_decay depth eval_loss

Author: Ryan Kamp
Date: January 23, 2026
"""

import argparse
import subprocess
import sys
import os
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Run each experiment from the project folder (the parent of scripts/) so results land in results/.
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

def print_header(text: str) -> None:
    """Print a formatted header."""
    width = 80
    print("\n" + "=" * width)
    print(f" {text} ".center(width))
    print("=" * width + "\n")

def print_section(text: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'─' * 40}")
    print(f"  {text}")
    print(f"{'─' * 40}\n")

def get_timestamp() -> str:
    """Get current timestamp for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def run_experiment_1(args: argparse.Namespace) -> int:
    """Run Experiment 1: Batch Size Variations."""
    print_header("EXPERIMENT 1: Batch Size Variations")
    
    cmd = [sys.executable, os.path.join(SCRIPT_DIR, "kamp_hw4_1.py")]
    
    if hasattr(args, 'batch_size') and args.batch_size:
        cmd.extend(["--batch_size", str(args.batch_size)])
    if hasattr(args, 'epochs') and args.epochs:
        cmd.extend(["--epochs", str(args.epochs)])
    if hasattr(args, 'learning_rate') and args.learning_rate:
        cmd.extend(["--learning_rate", str(args.learning_rate)])
    
    print(f"Running command: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=REPO_ROOT)
    return result.returncode

def run_experiment_2(args: argparse.Namespace) -> int:
    """Run Experiment 2: Multiple Epochs Training."""
    print_header("EXPERIMENT 2: Multiple Epochs Training")
    
    cmd = [sys.executable, os.path.join(SCRIPT_DIR, "kamp_hw4_2.py")]
    
    if hasattr(args, 'epochs') and args.epochs:
        cmd.extend(["--epochs", str(args.epochs)])
    if hasattr(args, 'batch_size') and args.batch_size:
        cmd.extend(["--batch_size", str(args.batch_size)])
    if hasattr(args, 'learning_rate') and args.learning_rate:
        cmd.extend(["--learning_rate", str(args.learning_rate)])
    if hasattr(args, 'load_checkpoint') and args.load_checkpoint:
        cmd.extend(["--load_checkpoint", args.load_checkpoint])
    
    print(f"Running command: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=REPO_ROOT)
    return result.returncode

def run_experiment_3(args: argparse.Namespace) -> int:
    """Run Experiment 3: Advanced Experiments (All Suggested Ideas)."""
    print_header("EXPERIMENT 3: Advanced Experiments")
    
    cmd = [sys.executable, os.path.join(SCRIPT_DIR, "kamp_hw4_3.py")]
    
    if hasattr(args, 'ideas') and args.ideas:
        cmd.extend(["--ideas"] + args.ideas)
    if hasattr(args, 'epochs') and args.epochs:
        cmd.extend(["--epochs", str(args.epochs)])
    if hasattr(args, 'batch_size') and args.batch_size:
        cmd.extend(["--batch_size", str(args.batch_size)])
    
    print(f"Running command: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=REPO_ROOT)
    return result.returncode

def main():
    """Main entry point for the orchestrator script."""
    parser = argparse.ArgumentParser(
        description="AutoEncoder Experiments Orchestrator - CS6078 HW4",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run all experiments with default settings
    python kamp_hw4.py --experiments 1 2 3

    # Run only Experiment 1 with batch size 128
    python kamp_hw4.py --experiments 1 --batch_size 128

    # Run Experiment 2 with 5 epochs
    python kamp_hw4.py --experiments 2 --epochs 5

    # Run Experiment 3 with specific ideas
    python kamp_hw4.py --experiments 3 --ideas latent sigmoid lr_decay

Available ideas for Experiment 3:
    - latent: Change latent space dimensionality from 16 to 2
    - sigmoid: Add a sigmoid at the decoder output (otherwise the output is linear)
    - lr_decay: Progressively decrease the learning rate
    - depth: Model size: shallow (3 encoder layers) and "deep" (decoder twice as wide)
    - eval_loss: Add and log evaluation loss during training
    - all: Run all ideas (default)
        """
    )
    
    parser.add_argument(
        "--experiments", "-e",
        nargs="+",
        type=int,
        choices=[1, 2, 3],
        required=True,
        help="Experiments to run (1, 2, and/or 3)"
    )
    
    parser.add_argument(
        "--batch_size", "-b",
        type=int,
        default=None,
        help="Batch size for training (default: 64, 128, and 256 for Experiment 1; 64 for the others)"
    )
    
    parser.add_argument(
        "--epochs", "-n",
        type=int,
        default=None,
        help="Number of training epochs"
    )
    
    parser.add_argument(
        "--learning_rate", "-lr",
        type=float,
        default=None,
        help="Learning rate for optimizer"
    )
    
    parser.add_argument(
        "--load_checkpoint", "-c",
        type=str,
        default=None,
        help="Path to checkpoint to load (for Experiment 2)"
    )
    
    parser.add_argument(
        "--ideas", "-i",
        nargs="+",
        type=str,
        choices=["latent", "sigmoid", "lr_decay", "depth", "eval_loss", "all"],
        default=None,
        help="Ideas to run for Experiment 3"
    )
    
    args = parser.parse_args()
    
    timestamp = get_timestamp()
    
    print_header("AUTOENCODER EXPERIMENTS - CS6078 HW4")
    print(f"Timestamp: {timestamp}")
    print(f"Experiments to run: {args.experiments}")
    print(f"Working directory: {REPO_ROOT}")
    
    results = {}
    
    for exp_num in sorted(args.experiments):
        if exp_num == 1:
            results[1] = run_experiment_1(args)
        elif exp_num == 2:
            results[2] = run_experiment_2(args)
        elif exp_num == 3:
            results[3] = run_experiment_3(args)
    
    # Summary
    print_header("EXECUTION SUMMARY")
    for exp_num, return_code in results.items():
        status = "✓ SUCCESS" if return_code == 0 else f"✗ FAILED (code: {return_code})"
        print(f"  Experiment {exp_num}: {status}")
    
    all_success = all(code == 0 for code in results.values())
    if all_success:
        print("\n  All experiments completed successfully!")
    else:
        print("\n  Some experiments failed. Please check the logs above.")
    
    return 0 if all_success else 1

if __name__ == "__main__":
    sys.exit(main())
