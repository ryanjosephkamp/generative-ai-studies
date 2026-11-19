#!/usr/bin/env python3
"""
kamp_hw4_1.py - Experiment 1: Batch Size Variations
CS6078 Generative AI - Homework 4
University of Cincinnati

This script investigates the effect of different batch sizes on AutoEncoder training.
By default it trains with batch sizes 64, 128, and 256 for one epoch each and records,
for each, the test reconstruction error, the training loss, the training time, and the
number of parameter updates (fewer for larger batches).

Usage:
    python kamp_hw4_1.py
    python kamp_hw4_1.py --batch_size 128
    python kamp_hw4_1.py --batch_size 64 128 256 --compare

Author: Ryan Kamp
Date: January 23, 2026
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_dataset
from torchvision import transforms

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

# Add background_scripts to path for GA4E import
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'background_scripts'))

# Import the AutoEncoder from GA4E
from GA4E import AutoEncoder


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_timestamp() -> str:
    """Get current timestamp for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(directory: str) -> None:
    """Ensure a directory exists."""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"  [INFO] Created directory: {directory}")


def print_header(text: str) -> None:
    """Print a formatted header."""
    width = 80
    print("\n" + "=" * width)
    print(f" {text} ".center(width))
    print("=" * width)


def print_section(text: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'─' * 60}")
    print(f"  {text}")
    print(f"{'─' * 60}")


def print_progress(current: int, total: int, loss: float, elapsed: float, 
                   prefix: str = "Training") -> None:
    """Print a progress bar with current status."""
    bar_length = 40
    progress = current / total
    filled = int(bar_length * progress)
    bar = "█" * filled + "░" * (bar_length - filled)
    eta = (elapsed / max(current, 1)) * (total - current)
    print(f"\r  {prefix}: [{bar}] {current}/{total} | "
          f"Loss: {loss:.6f} | Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s", 
          end="", flush=True)


# ============================================================================
# DATA LOADING
# ============================================================================

def load_mnist_data() -> Tuple:
    """Load and preprocess MNIST dataset."""
    print_section("Loading MNIST Dataset")
    print("  [INFO] Downloading/loading MNIST dataset...")
    
    start_time = time.time()
    mnist = load_dataset("mnist")
    load_time = time.time() - start_time
    print(f"  [INFO] Dataset loaded in {load_time:.2f}s")
    
    def mnist_to_tensor(samples):
        t = transforms.ToTensor()
        samples["image"] = [t(image) for image in samples["image"]]
        return samples
    
    mnist = mnist.with_transform(mnist_to_tensor)
    mnist["train"] = mnist["train"].shuffle()
    
    print(f"  [INFO] Training samples: {len(mnist['train'])}")
    print(f"  [INFO] Test samples: {len(mnist['test'])}")
    
    return mnist


def create_dataloaders(mnist, batch_size: int) -> Tuple[DataLoader, DataLoader]:
    """Create training and evaluation dataloaders."""
    train_dataloader = DataLoader(mnist["train"]["image"], batch_size=batch_size)
    eval_dataloader = DataLoader(mnist["test"]["image"], batch_size=16)
    
    num_batches = len(train_dataloader)
    print(f"  [INFO] Batch size: {batch_size}")
    print(f"  [INFO] Number of training batches: {num_batches}")
    print(f"  [INFO] Updates per epoch: {num_batches}")
    
    return train_dataloader, eval_dataloader


# ============================================================================
# TRAINING AND EVALUATION
# ============================================================================

def train_epoch(model: nn.Module, dataloader: DataLoader, optimizer: torch.optim.Optimizer,
                device: torch.device, log_interval: int = 50) -> Tuple[List[float], float]:
    """Train for one epoch and return losses."""
    model.train()
    losses = []
    total_batches = len(dataloader)
    
    start_time = time.time()
    
    for batch_idx, batch in enumerate(dataloader):
        batch = batch.to(device)
        
        # Forward pass
        preds = model(batch)
        loss = torch.nn.functional.mse_loss(preds, batch)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        losses.append(loss.item())
        
        # Progress update
        if (batch_idx + 1) % log_interval == 0 or batch_idx == total_batches - 1:
            elapsed = time.time() - start_time
            avg_loss = np.mean(losses[-log_interval:])
            print_progress(batch_idx + 1, total_batches, avg_loss, elapsed)
    
    epoch_time = time.time() - start_time
    print()  # New line after progress bar
    
    return losses, epoch_time


def evaluate_model(model: nn.Module, dataloader: DataLoader, 
                   device: torch.device) -> Tuple[float, torch.Tensor, torch.Tensor]:
    """Evaluate model and return average loss and sample predictions."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.inference_mode():
        for batch in dataloader:
            batch = batch.to(device)
            preds = model(batch)
            loss = torch.nn.functional.mse_loss(preds, batch)
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    
    # Get sample predictions for visualization
    with torch.inference_mode():
        sample_batch = next(iter(dataloader)).to(device)
        sample_preds = model(sample_batch)
    
    return avg_loss, sample_batch.cpu(), sample_preds.cpu()


# ============================================================================
# VISUALIZATION AND SAVING
# ============================================================================

def save_reconstruction_plot(original: torch.Tensor, reconstructed: torch.Tensor,
                              save_path: str, title: str = "Reconstruction Results") -> None:
    """Save a plot comparing original and reconstructed images."""
    n_samples = min(8, original.shape[0])
    
    fig, axes = plt.subplots(2, n_samples, figsize=(n_samples * 1.5, 3))
    fig.suptitle(title, fontsize=12, fontweight='bold')
    
    for i in range(n_samples):
        # Original images (top row)
        axes[0, i].imshow(original[i].squeeze(), cmap='gray_r')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Original', fontsize=10)
        
        # Reconstructed images (bottom row)
        axes[1, i].imshow(reconstructed[i].squeeze(), cmap='gray_r')
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Reconstructed', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [INFO] Saved reconstruction plot: {save_path}")


def save_loss_plot(losses: List[float], save_path: str, 
                   batch_size: int, title: str = "Training Loss") -> None:
    """Save a plot of training loss over batches."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(losses, 'b-', alpha=0.3, label='Batch Loss')
    
    # Moving average
    window = min(50, len(losses) // 10)
    if window > 1:
        moving_avg = np.convolve(losses, np.ones(window)/window, mode='valid')
        ax.plot(range(window-1, len(losses)), moving_avg, 'r-', 
                linewidth=2, label=f'Moving Avg (window={window})')
    
    ax.set_xlabel('Batch', fontsize=12)
    ax.set_ylabel('MSE Loss', fontsize=12)
    ax.set_title(f'{title} (Batch Size: {batch_size})', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [INFO] Saved loss plot: {save_path}")


def save_comparison_plot(results: List[Dict], save_path: str) -> None:
    """Save a comparison plot for different batch sizes."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Batch Size Comparison', fontsize=14, fontweight='bold')
    
    batch_sizes = [r['batch_size'] for r in results]
    final_losses = [r['final_loss'] for r in results]
    eval_losses = [r['eval_loss'] for r in results]
    train_times = [r['train_time'] for r in results]
    num_updates = [r['num_updates'] for r in results]
    
    # Final training loss
    axes[0, 0].bar(range(len(batch_sizes)), final_losses, color='steelblue')
    axes[0, 0].set_xticks(range(len(batch_sizes)))
    axes[0, 0].set_xticklabels(batch_sizes)
    axes[0, 0].set_xlabel('Batch Size')
    axes[0, 0].set_ylabel('Training Loss, Last Batch')
    axes[0, 0].set_title('Last-Batch Training Loss by Batch Size')
    
    # Evaluation loss
    axes[0, 1].bar(range(len(batch_sizes)), eval_losses, color='coral')
    axes[0, 1].set_xticks(range(len(batch_sizes)))
    axes[0, 1].set_xticklabels(batch_sizes)
    axes[0, 1].set_xlabel('Batch Size')
    axes[0, 1].set_ylabel('Evaluation Loss')
    axes[0, 1].set_title('Evaluation Loss by Batch Size')
    
    # Training time
    axes[1, 0].bar(range(len(batch_sizes)), train_times, color='seagreen')
    axes[1, 0].set_xticks(range(len(batch_sizes)))
    axes[1, 0].set_xticklabels(batch_sizes)
    axes[1, 0].set_xlabel('Batch Size')
    axes[1, 0].set_ylabel('Training Time (seconds)')
    axes[1, 0].set_title('Training Time by Batch Size')
    
    # Number of updates
    axes[1, 1].bar(range(len(batch_sizes)), num_updates, color='mediumpurple')
    axes[1, 1].set_xticks(range(len(batch_sizes)))
    axes[1, 1].set_xticklabels(batch_sizes)
    axes[1, 1].set_xlabel('Batch Size')
    axes[1, 1].set_ylabel('Number of Updates')
    axes[1, 1].set_title('Parameter Updates by Batch Size')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [INFO] Saved comparison plot: {save_path}")


def save_results_csv(results: List[Dict], save_path: str) -> None:
    """Save results to CSV file."""
    fieldnames = ['timestamp', 'batch_size', 'epochs', 'learning_rate', 
                  'num_updates', 'final_loss', 'avg_loss', 'min_loss', 
                  'eval_loss', 'train_time']
    
    with open(save_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"  [INFO] Saved results to CSV: {save_path}")


def save_training_log_csv(losses: List[float], batch_size: int, save_path: str) -> None:
    """Save detailed training log to CSV."""
    with open(save_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['batch_index', 'batch_size', 'loss'])
        for idx, loss in enumerate(losses):
            writer.writerow([idx, batch_size, loss])
    
    print(f"  [INFO] Saved training log to CSV: {save_path}")


# ============================================================================
# MAIN EXPERIMENT
# ============================================================================

def run_single_experiment(batch_size: int, epochs: int, learning_rate: float,
                          mnist, device: torch.device, output_dir: str,
                          timestamp: str) -> Dict:
    """Run a single experiment with specified batch size."""
    print_section(f"Running Experiment: Batch Size = {batch_size}")
    
    # Create dataloaders
    train_dataloader, eval_dataloader = create_dataloaders(mnist, batch_size)
    
    # Initialize model
    print(f"  [INFO] Initializing AutoEncoder model...")
    model = AutoEncoder(1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, eps=1e-5)
    
    # Training
    all_losses = []
    total_train_time = 0.0
    
    for epoch in range(epochs):
        print(f"\n  [EPOCH {epoch + 1}/{epochs}]")
        losses, epoch_time = train_epoch(model, train_dataloader, optimizer, device)
        all_losses.extend(losses)
        total_train_time += epoch_time
        
        avg_epoch_loss = np.mean(losses)
        print(f"  [INFO] Epoch {epoch + 1} completed in {epoch_time:.2f}s | "
              f"Avg Loss: {avg_epoch_loss:.6f}")
    
    # Evaluation
    print(f"\n  [INFO] Evaluating model...")
    eval_loss, sample_original, sample_reconstructed = evaluate_model(
        model, eval_dataloader, device
    )
    print(f"  [INFO] Evaluation Loss: {eval_loss:.6f}")
    
    # Save results
    exp_dir = os.path.join(output_dir, f"batch_{batch_size}")
    ensure_dir(exp_dir)
    
    # Save model
    model_path = os.path.join(exp_dir, f"model_bs{batch_size}_{timestamp}.pt")
    torch.save(model.state_dict(), model_path)
    print(f"  [INFO] Saved model: {model_path}")
    
    # Save plots
    recon_path = os.path.join(exp_dir, f"reconstruction_bs{batch_size}_{timestamp}.png")
    save_reconstruction_plot(sample_original, sample_reconstructed, recon_path,
                              f"Reconstruction (Batch Size: {batch_size})")
    
    loss_path = os.path.join(exp_dir, f"loss_bs{batch_size}_{timestamp}.png")
    save_loss_plot(all_losses, loss_path, batch_size)
    
    # Save training log
    log_path = os.path.join(exp_dir, f"training_log_bs{batch_size}_{timestamp}.csv")
    save_training_log_csv(all_losses, batch_size, log_path)
    
    # Compile results
    result = {
        'timestamp': timestamp,
        'batch_size': batch_size,
        'epochs': epochs,
        'learning_rate': learning_rate,
        'num_updates': len(all_losses),
        'final_loss': all_losses[-1] if all_losses else 0,
        'avg_loss': np.mean(all_losses) if all_losses else 0,
        'min_loss': np.min(all_losses) if all_losses else 0,
        'eval_loss': eval_loss,
        'train_time': total_train_time
    }
    
    print_section(f"Experiment Summary (Batch Size: {batch_size})")
    print(f"  Total Updates: {result['num_updates']}")
    print(f"  Final Loss: {result['final_loss']:.6f}")
    print(f"  Average Loss: {result['avg_loss']:.6f}")
    print(f"  Minimum Loss: {result['min_loss']:.6f}")
    print(f"  Evaluation Loss: {result['eval_loss']:.6f}")
    print(f"  Training Time: {result['train_time']:.2f}s")
    
    return result


def main():
    """Main entry point for Experiment 1."""
    parser = argparse.ArgumentParser(
        description="Experiment 1: Batch Size Variations for AutoEncoder Training",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--batch_size", "-b",
        nargs="+",
        type=int,
        default=[64, 128, 256],
        help="Batch size(s) to test (default: 64 128 256)"
    )
    
    parser.add_argument(
        "--epochs", "-n",
        type=int,
        default=1,
        help="Number of training epochs (default: 1)"
    )
    
    parser.add_argument(
        "--learning_rate", "-lr",
        type=float,
        default=1e-4,
        help="Learning rate (default: 1e-4)"
    )
    
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Generate comparison plots for multiple batch sizes"
    )
    
    parser.add_argument(
        "--output_dir", "-o",
        type=str,
        default=None,
        help="Output directory (default: results/exp1_<timestamp>)"
    )
    
    args = parser.parse_args()
    
    # Setup
    timestamp = get_timestamp()
    output_dir = args.output_dir or os.path.join("results", f"exp1_{timestamp}")
    ensure_dir(output_dir)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print_header("EXPERIMENT 1: BATCH SIZE VARIATIONS")
    print(f"  Timestamp: {timestamp}")
    print(f"  Device: {device}")
    print(f"  Output Directory: {output_dir}")
    print(f"  Batch Sizes: {args.batch_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning Rate: {args.learning_rate}")
    
    # Load data once
    mnist = load_mnist_data()
    
    # Run experiments for each batch size
    results = []
    for batch_size in args.batch_size:
        result = run_single_experiment(
            batch_size=batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            mnist=mnist,
            device=device,
            output_dir=output_dir,
            timestamp=timestamp
        )
        results.append(result)
    
    # Save overall results
    results_csv_path = os.path.join(output_dir, f"experiment1_results_{timestamp}.csv")
    save_results_csv(results, results_csv_path)
    
    # Generate comparison plot if multiple batch sizes
    if len(results) > 1:
        comparison_path = os.path.join(output_dir, f"batch_size_comparison_{timestamp}.png")
        save_comparison_plot(results, comparison_path)
    
    # Final summary
    print_header("EXPERIMENT 1 COMPLETE")
    print("\n  Results Summary:")
    print("  " + "-" * 76)
    print(f"  {'Batch Size':>10} | {'Updates':>8} | {'Train Time':>12} | "
          f"{'Final Loss':>12} | {'Eval Loss':>12}")
    print("  " + "-" * 76)
    for r in results:
        print(f"  {r['batch_size']:>10} | {r['num_updates']:>8} | "
              f"{r['train_time']:>10.2f}s | {r['final_loss']:>12.6f} | "
              f"{r['eval_loss']:>12.6f}")
    print("  " + "-" * 76)
    
    print(f"\n  All results saved to: {output_dir}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
