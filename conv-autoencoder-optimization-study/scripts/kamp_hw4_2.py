#!/usr/bin/env python3
"""
kamp_hw4_2.py - Experiment 2: Multiple Epochs Training with Checkpointing
CS6078 Generative AI - Homework 4
University of Cincinnati

This script investigates the effect of training for multiple epochs with the
ability to save and load checkpoints for continued training (fine-tuning).

Key features:
    - Train for multiple epochs with detailed progress tracking
    - Save checkpoints after each epoch
    - Load pre-trained models for continued training
    - Track training and evaluation loss across epochs
    - Support for different training data shuffles (simulating fine-tuning)

Usage:
    python kamp_hw4_2.py
    python kamp_hw4_2.py --epochs 5
    python kamp_hw4_2.py --load_checkpoint path/to/model.pt --epochs 3
    python kamp_hw4_2.py --fine_tune --load_checkpoint path/to/model.pt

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


def print_epoch_summary(epoch: int, total_epochs: int, train_loss: float,
                        eval_loss: float, epoch_time: float, 
                        total_time: float) -> None:
    """Print a detailed epoch summary."""
    print(f"\n  ┌{'─' * 56}┐")
    print(f"  │ {'EPOCH SUMMARY':^54} │")
    print(f"  ├{'─' * 56}┤")
    print(f"  │ Epoch: {epoch}/{total_epochs}".ljust(57) + "│")
    print(f"  │ Training Loss: {train_loss:.6f}".ljust(57) + "│")
    print(f"  │ Evaluation Loss: {eval_loss:.6f}".ljust(57) + "│")
    print(f"  │ Epoch Time: {epoch_time:.2f}s".ljust(57) + "│")
    print(f"  │ Total Time: {total_time:.2f}s".ljust(57) + "│")
    print(f"  └{'─' * 56}┘")


# ============================================================================
# DATA LOADING
# ============================================================================

def load_mnist_data(shuffle_seed: Optional[int] = None) -> Tuple:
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
    
    # Shuffle with optional seed for reproducibility or different shuffles
    if shuffle_seed is not None:
        mnist["train"] = mnist["train"].shuffle(seed=shuffle_seed)
        print(f"  [INFO] Training data shuffled with seed: {shuffle_seed}")
    else:
        mnist["train"] = mnist["train"].shuffle()
        print(f"  [INFO] Training data shuffled randomly")
    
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
    
    return train_dataloader, eval_dataloader


# ============================================================================
# TRAINING AND EVALUATION
# ============================================================================

def train_epoch(model: nn.Module, dataloader: DataLoader, 
                optimizer: torch.optim.Optimizer, device: torch.device,
                log_interval: int = 50) -> Tuple[List[float], float]:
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
# CHECKPOINTING
# ============================================================================

def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer,
                    epoch: int, train_losses: List[float], eval_losses: List[float],
                    save_path: str, metadata: Dict = None) -> None:
    """Save a training checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'eval_losses': eval_losses,
        'metadata': metadata or {}
    }
    torch.save(checkpoint, save_path)
    print(f"  [INFO] Checkpoint saved: {save_path}")


def load_checkpoint(model: nn.Module, optimizer: Optional[torch.optim.Optimizer],
                    load_path: str, device: torch.device) -> Dict:
    """Load a training checkpoint."""
    print(f"  [INFO] Loading checkpoint: {load_path}")
    
    checkpoint = torch.load(load_path, map_location=device, weights_only=False)
    
    # Handle both full checkpoints and simple state dicts
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        info = {
            'epoch': checkpoint.get('epoch', 0),
            'train_losses': checkpoint.get('train_losses', []),
            'eval_losses': checkpoint.get('eval_losses', []),
            'metadata': checkpoint.get('metadata', {})
        }
    else:
        # Bare state dict, as saved by torch.save(model.state_dict())
        model.load_state_dict(checkpoint)
        info = {
            'epoch': 0,
            'train_losses': [],
            'eval_losses': [],
            'metadata': {'source': 'simple_state_dict'}
        }
    
    print(f"  [INFO] Checkpoint loaded successfully")
    if info['epoch'] > 0:
        print(f"  [INFO] Resuming from epoch: {info['epoch']}")
    
    return info


# ============================================================================
# VISUALIZATION AND SAVING
# ============================================================================

def save_reconstruction_plot(original: torch.Tensor, reconstructed: torch.Tensor,
                              save_path: str, title: str = "Reconstruction Results",
                              epoch: int = None) -> None:
    """Save a plot comparing original and reconstructed images."""
    n_samples = min(8, original.shape[0])
    
    fig, axes = plt.subplots(2, n_samples, figsize=(n_samples * 1.5, 3))
    
    epoch_str = f" (Epoch {epoch})" if epoch else ""
    fig.suptitle(f"{title}{epoch_str}", fontsize=12, fontweight='bold')
    
    for i in range(n_samples):
        axes[0, i].imshow(original[i].squeeze(), cmap='gray_r')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Original', fontsize=10)
        
        axes[1, i].imshow(reconstructed[i].squeeze(), cmap='gray_r')
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Reconstructed', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [INFO] Saved reconstruction plot: {save_path}")


def save_epoch_loss_plot(train_losses: List[List[float]], eval_losses: List[float],
                          save_path: str, start_epoch: int = 1) -> None:
    """Save a plot of training and evaluation loss across epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Training Progress Across Epochs', fontsize=14, fontweight='bold')
    
    # Left plot: Loss per batch (all epochs concatenated)
    all_losses = []
    epoch_boundaries = [0]
    for epoch_losses in train_losses:
        all_losses.extend(epoch_losses)
        epoch_boundaries.append(len(all_losses))
    
    axes[0].plot(all_losses, 'b-', alpha=0.3, label='Batch Loss')
    
    # Moving average
    window = min(100, len(all_losses) // 10)
    if window > 1:
        moving_avg = np.convolve(all_losses, np.ones(window)/window, mode='valid')
        axes[0].plot(range(window-1, len(all_losses)), moving_avg, 'r-',
                     linewidth=2, label=f'Moving Avg')
    
    # Mark epoch boundaries
    for i, boundary in enumerate(epoch_boundaries[1:-1], start=start_epoch):
        axes[0].axvline(x=boundary, color='gray', linestyle='--', alpha=0.5)
        axes[0].text(boundary, axes[0].get_ylim()[1], f'E{i}', 
                     fontsize=8, ha='center', va='bottom')
    
    axes[0].set_xlabel('Batch', fontsize=12)
    axes[0].set_ylabel('MSE Loss', fontsize=12)
    axes[0].set_title('Training Loss per Batch', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Right plot: Average loss per epoch
    epochs = list(range(start_epoch, start_epoch + len(train_losses)))
    avg_train_losses = [np.mean(epoch_losses) for epoch_losses in train_losses]
    
    axes[1].plot(epochs, avg_train_losses, 'b-o', label='Training Loss (mean over the epoch)', linewidth=2)
    if eval_losses:
        axes[1].plot(epochs, eval_losses, 'r-s', label='Evaluation Loss', linewidth=2)
    
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('MSE Loss', fontsize=12)
    axes[1].set_title('Loss per Epoch', fontsize=12)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(epochs)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [INFO] Saved epoch loss plot: {save_path}")


def save_results_csv(epoch_data: List[Dict], save_path: str) -> None:
    """Save per-epoch results to CSV file."""
    if not epoch_data:
        return
    
    fieldnames = list(epoch_data[0].keys())
    
    with open(save_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(epoch_data)
    
    print(f"  [INFO] Saved epoch results to CSV: {save_path}")


def save_training_log_csv(all_losses: List[List[float]], save_path: str,
                           start_epoch: int = 1) -> None:
    """Save detailed training log to CSV."""
    with open(save_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'batch_index', 'global_batch_index', 'loss'])
        
        global_idx = 0
        for epoch_idx, epoch_losses in enumerate(all_losses, start=start_epoch):
            for batch_idx, loss in enumerate(epoch_losses):
                writer.writerow([epoch_idx, batch_idx, global_idx, loss])
                global_idx += 1
    
    print(f"  [INFO] Saved training log to CSV: {save_path}")


# ============================================================================
# MAIN EXPERIMENT
# ============================================================================

def run_experiment(args: argparse.Namespace) -> int:
    """Run the multiple epochs experiment."""
    timestamp = get_timestamp()
    output_dir = args.output_dir or os.path.join("results", f"exp2_{timestamp}")
    ensure_dir(output_dir)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print_header("EXPERIMENT 2: MULTIPLE EPOCHS TRAINING")
    print(f"  Timestamp: {timestamp}")
    print(f"  Device: {device}")
    print(f"  Output Directory: {output_dir}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Learning Rate: {args.learning_rate}")
    print(f"  Fine-tuning Mode: {args.fine_tune}")
    if args.load_checkpoint:
        print(f"  Load Checkpoint: {args.load_checkpoint}")
    
    # Determine shuffle seed for fine-tuning
    shuffle_seed = None
    if args.fine_tune:
        shuffle_seed = int(time.time()) % 10000  # Different shuffle for fine-tuning
        print(f"  [INFO] Fine-tuning with new data shuffle (seed: {shuffle_seed})")
    
    # Load data
    mnist = load_mnist_data(shuffle_seed)
    train_dataloader, eval_dataloader = create_dataloaders(mnist, args.batch_size)
    
    # Initialize model
    print_section("Initializing Model")
    model = AutoEncoder(1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, eps=1e-5)
    
    # Load checkpoint if specified
    start_epoch = 1
    prev_train_losses = []
    prev_eval_losses = []
    
    if args.load_checkpoint:
        if os.path.exists(args.load_checkpoint):
            info = load_checkpoint(model, optimizer if not args.fine_tune else None,
                                   args.load_checkpoint, device)
            if not args.fine_tune:
                start_epoch = info['epoch'] + 1
                prev_train_losses = info['train_losses']
                prev_eval_losses = info['eval_losses']
        else:
            print(f"  [WARNING] Checkpoint not found: {args.load_checkpoint}")
            print(f"  [INFO] Training from scratch...")
    
    # Training loop
    all_train_losses = prev_train_losses.copy()
    all_eval_losses = prev_eval_losses.copy()
    epoch_data = []
    total_time = 0.0
    
    end_epoch = start_epoch + args.epochs
    
    print_section("Starting Training")
    print(f"  [INFO] Training from epoch {start_epoch} to {end_epoch - 1}")
    
    for epoch in range(start_epoch, end_epoch):
        print(f"\n  [EPOCH {epoch}/{end_epoch - 1}]")
        
        # Reshuffle training data each epoch
        if epoch > start_epoch:
            mnist["train"] = mnist["train"].shuffle()
            train_dataloader = DataLoader(mnist["train"]["image"], 
                                          batch_size=args.batch_size)
        
        # Train
        epoch_losses, epoch_time = train_epoch(model, train_dataloader, 
                                               optimizer, device)
        total_time += epoch_time
        
        # Evaluate
        print(f"  [INFO] Evaluating model...")
        eval_loss, sample_original, sample_reconstructed = evaluate_model(
            model, eval_dataloader, device
        )
        
        # Store results
        all_train_losses.append(epoch_losses)
        all_eval_losses.append(eval_loss)
        
        avg_train_loss = np.mean(epoch_losses)
        
        epoch_result = {
            'timestamp': timestamp,
            'epoch': epoch,
            'batch_size': args.batch_size,
            'learning_rate': args.learning_rate,
            'num_batches': len(epoch_losses),
            'avg_train_loss': avg_train_loss,
            'min_train_loss': np.min(epoch_losses),
            'max_train_loss': np.max(epoch_losses),
            'eval_loss': eval_loss,
            'epoch_time': epoch_time,
            'total_time': total_time,
            'fine_tuning': args.fine_tune
        }
        epoch_data.append(epoch_result)
        
        # Print summary
        print_epoch_summary(epoch, end_epoch - 1, avg_train_loss, 
                           eval_loss, epoch_time, total_time)
        
        # Save checkpoint
        checkpoint_dir = os.path.join(output_dir, "checkpoints")
        ensure_dir(checkpoint_dir)
        
        checkpoint_path = os.path.join(checkpoint_dir, 
                                        f"checkpoint_epoch{epoch}_{timestamp}.pt")
        save_checkpoint(model, optimizer, epoch, all_train_losses, all_eval_losses,
                        checkpoint_path, metadata={
                            'batch_size': args.batch_size,
                            'learning_rate': args.learning_rate,
                            'fine_tuning': args.fine_tune
                        })
        
        # Save reconstruction plot for this epoch
        recon_path = os.path.join(output_dir, 
                                   f"reconstruction_epoch{epoch}_{timestamp}.png")
        save_reconstruction_plot(sample_original, sample_reconstructed, recon_path,
                                  "Reconstruction Results", epoch)
    
    # Save final model
    final_model_path = os.path.join(output_dir, f"final_model_{timestamp}.pt")
    torch.save(model.state_dict(), final_model_path)
    print(f"\n  [INFO] Saved final model: {final_model_path}")
    
    # Save plots and logs
    print_section("Saving Results")
    
    # Epoch loss plot
    loss_plot_path = os.path.join(output_dir, f"epoch_losses_{timestamp}.png")
    save_epoch_loss_plot(all_train_losses, all_eval_losses, loss_plot_path, 
                         start_epoch=1)
    
    # Epoch results CSV
    results_csv_path = os.path.join(output_dir, f"epoch_results_{timestamp}.csv")
    save_results_csv(epoch_data, results_csv_path)
    
    # Detailed training log
    log_csv_path = os.path.join(output_dir, f"training_log_{timestamp}.csv")
    save_training_log_csv(all_train_losses, log_csv_path, start_epoch=1)
    
    # Final summary
    print_header("EXPERIMENT 2 COMPLETE")
    print("\n  Training Summary:")
    print("  " + "-" * 70)
    print(f"  {'Epoch':>6} | {'Train Loss':>12} | {'Eval Loss':>12} | "
          f"{'Time':>10} | {'Total':>10}")
    print("  " + "-" * 70)
    for data in epoch_data:
        print(f"  {data['epoch']:>6} | {data['avg_train_loss']:>12.6f} | "
              f"{data['eval_loss']:>12.6f} | {data['epoch_time']:>8.2f}s | "
              f"{data['total_time']:>8.2f}s")
    print("  " + "-" * 70)
    
    print(f"\n  Total Training Time: {total_time:.2f}s")
    print(f"  Final Training Loss: {np.mean(all_train_losses[-1]):.6f}")
    print(f"  Final Evaluation Loss: {all_eval_losses[-1]:.6f}")
    print(f"\n  All results saved to: {output_dir}")
    
    return 0


def main():
    """Main entry point for Experiment 2."""
    parser = argparse.ArgumentParser(
        description="Experiment 2: Multiple Epochs Training with Checkpointing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Train for 5 epochs from scratch
    python kamp_hw4_2.py --epochs 5

    # Continue training from a checkpoint
    python kamp_hw4_2.py --load_checkpoint results/exp2_xxx/checkpoints/ckpt.pt --epochs 3

    # Fine-tune with different data shuffle
    python kamp_hw4_2.py --fine_tune --load_checkpoint model.pt --epochs 2
        """
    )
    
    parser.add_argument(
        "--epochs", "-n",
        type=int,
        default=3,
        help="Number of training epochs (default: 3)"
    )
    
    parser.add_argument(
        "--batch_size", "-b",
        type=int,
        default=64,
        help="Batch size for training (default: 64)"
    )
    
    parser.add_argument(
        "--learning_rate", "-lr",
        type=float,
        default=1e-4,
        help="Learning rate (default: 1e-4)"
    )
    
    parser.add_argument(
        "--load_checkpoint", "-c",
        type=str,
        default=None,
        help="Path to checkpoint to load"
    )
    
    parser.add_argument(
        "--fine_tune",
        action="store_true",
        help="Fine-tune mode: load weights but reset optimizer and use different data shuffle"
    )
    
    parser.add_argument(
        "--output_dir", "-o",
        type=str,
        default=None,
        help="Output directory (default: results/exp2_<timestamp>)"
    )
    
    args = parser.parse_args()
    return run_experiment(args)


if __name__ == "__main__":
    sys.exit(main())
