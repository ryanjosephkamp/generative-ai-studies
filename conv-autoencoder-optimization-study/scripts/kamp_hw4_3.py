#!/usr/bin/env python3
"""
kamp_hw4_3.py - Experiment 3: Advanced AutoEncoder Experiments
CS6078 Generative AI - Homework 4
University of Cincinnati

This script implements all suggested experimental ideas:
    1. Latent Space Dimensionality: Change from 16 to 2 (or other values)
    2. Sigmoid Activation: Add a sigmoid at the decoder output (without it,
       the decoder's last layer is a plain convolution, a linear output)
    3. Learning Rate Decay: Decay the learning rate after every batch
    4. Model Size: a shallow model (3 encoder layers) and a "deep" model that
       keeps the standard layer count but doubles the decoder's widths
    5. Evaluation Loss: Log evaluation loss during training

Ideas 1 to 4 evaluate on the test set every 100 batches; idea 5 varies the
interval. The summary CSV is experiment3_results_<timestamp>.csv.

Usage:
    python kamp_hw4_3.py
    python kamp_hw4_3.py --ideas latent sigmoid
    python kamp_hw4_3.py --ideas all --epochs 3
    python kamp_hw4_3.py --ideas latent --latent_dims 2 4 8 16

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
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_dataset
from torchvision import transforms

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np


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


def print_subsection(text: str) -> None:
    """Print a formatted subsection header."""
    print(f"\n  ▸ {text}")


def print_progress(current: int, total: int, loss: float, elapsed: float,
                   prefix: str = "Training", extra: str = "") -> None:
    """Print a progress bar with current status."""
    bar_length = 30
    progress = current / total
    filled = int(bar_length * progress)
    bar = "█" * filled + "░" * (bar_length - filled)
    eta = (elapsed / max(current, 1)) * (total - current)
    extra_str = f" | {extra}" if extra else ""
    print(f"\r  {prefix}: [{bar}] {current}/{total} | "
          f"Loss: {loss:.6f} | ETA: {eta:.1f}s{extra_str}",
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
    return train_dataloader, eval_dataloader


# ============================================================================
# FLEXIBLE AUTOENCODER ARCHITECTURES
# ============================================================================

def conv_block(in_channels: int, out_channels: int, kernel_size: int = 4,
               stride: int = 2, padding: int = 1, 
               activation: str = 'relu') -> nn.Sequential:
    """Create a convolutional block with configurable activation."""
    modules = [
        nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                  stride=stride, padding=padding),
        nn.BatchNorm2d(out_channels),
    ]
    
    if activation == 'relu':
        modules.append(nn.ReLU())
    elif activation == 'leaky_relu':
        modules.append(nn.LeakyReLU(0.2))
    elif activation == 'elu':
        modules.append(nn.ELU())
    elif activation == 'sigmoid':
        modules.append(nn.Sigmoid())
    elif activation == 'tanh':
        modules.append(nn.Tanh())
    
    return nn.Sequential(*modules)


class FlexibleEncoder(nn.Module):
    """Flexible encoder with configurable latent dimension and depth."""
    
    def __init__(self, in_channels: int, latent_dim: int = 16,
                 base_channels: int = 128, depth: str = 'standard',
                 activation: str = 'relu'):
        super().__init__()
        self.latent_dim = latent_dim
        
        if depth == 'shallow':
            # 3 conv layers: 28->14->7->3, then pool to 1x1
            self.convs = nn.Sequential(
                conv_block(in_channels, base_channels, activation=activation),
                conv_block(base_channels, base_channels * 2, activation=activation),
                conv_block(base_channels * 2, base_channels * 4, activation=activation),
            )
            final_channels = base_channels * 4
        elif depth == 'deep':
            # Same 4 conv layers as standard; only the decoder is wider in 'deep'
            self.convs = nn.Sequential(
                conv_block(in_channels, base_channels, activation=activation),
                conv_block(base_channels, base_channels * 2, activation=activation),
                conv_block(base_channels * 2, base_channels * 4, activation=activation),
                conv_block(base_channels * 4, base_channels * 8, activation=activation),
            )
            final_channels = base_channels * 8
        else:  # standard
            self.convs = nn.Sequential(
                conv_block(in_channels, base_channels, activation=activation),
                conv_block(base_channels, base_channels * 2, activation=activation),
                conv_block(base_channels * 2, base_channels * 4, activation=activation),
                conv_block(base_channels * 4, base_channels * 8, activation=activation),
            )
            final_channels = base_channels * 8
        
        # Adaptive pooling to ensure 1x1 spatial output regardless of depth
        self.adaptive_pool = nn.AdaptiveAvgPool2d(1)
        self.linear = nn.Linear(final_channels, latent_dim)
    
    def forward(self, x):
        x = self.convs(x)
        x = self.adaptive_pool(x)
        x = self.linear(x.flatten(start_dim=1))
        return x


class FlexibleDecoder(nn.Module):
    """Flexible decoder with configurable latent dimension and activation."""
    
    def __init__(self, out_channels: int, latent_dim: int = 16,
                 base_channels: int = 128, depth: str = 'standard',
                 activation: str = 'relu', final_activation: str = None):
        super().__init__()
        self.latent_dim = latent_dim
        self.base_channels = base_channels
        self.depth = depth
        self.final_activation = final_activation
        
        if depth == 'shallow':
            # Mirror shallow encoder: 3 upsampling layers
            # Start from 4x4 to make math easier
            self.linear = nn.Linear(latent_dim, base_channels * 4 * 4 * 4)
            self.reshape_channels = base_channels * 4
            self.reshape_size = 4
            self.t_convs = nn.Sequential(
                # 4x4 -> 8x8
                nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 
                                   kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(base_channels * 2),
                nn.ReLU(),
                # 8x8 -> 16x16
                nn.ConvTranspose2d(base_channels * 2, base_channels, 
                                   kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(base_channels),
                nn.ReLU(),
                # 16x16 -> 32x32
                nn.ConvTranspose2d(base_channels, base_channels // 2, 
                                   kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(base_channels // 2),
                nn.ReLU(),
                # 32x32 -> 28x28 (crop via conv)
                nn.Conv2d(base_channels // 2, out_channels, kernel_size=5, stride=1, padding=0),
            )
        elif depth == 'deep':
            # Same 4 upsampling layers as standard, each with twice the output channels
            self.linear = nn.Linear(latent_dim, base_channels * 8 * 2 * 2)
            self.reshape_channels = base_channels * 8
            self.reshape_size = 2
            self.t_convs = nn.Sequential(
                # 2x2 -> 4x4
                nn.ConvTranspose2d(base_channels * 8, base_channels * 8, 
                                   kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(base_channels * 8),
                nn.ReLU(),
                # 4x4 -> 8x8
                nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 
                                   kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(base_channels * 4),
                nn.ReLU(),
                # 8x8 -> 16x16
                nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 
                                   kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(base_channels * 2),
                nn.ReLU(),
                # 16x16 -> 32x32
                nn.ConvTranspose2d(base_channels * 2, base_channels, 
                                   kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(base_channels),
                nn.ReLU(),
                # 32x32 -> 28x28
                nn.Conv2d(base_channels, out_channels, kernel_size=5, stride=1, padding=0),
            )
        else:  # standard
            self.linear = nn.Linear(latent_dim, base_channels * 8 * 2 * 2)
            self.reshape_channels = base_channels * 8
            self.reshape_size = 2
            self.t_convs = nn.Sequential(
                # 2x2 -> 4x4
                nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 
                                   kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(base_channels * 4),
                nn.ReLU(),
                # 4x4 -> 8x8
                nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 
                                   kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(base_channels * 2),
                nn.ReLU(),
                # 8x8 -> 16x16
                nn.ConvTranspose2d(base_channels * 2, base_channels, 
                                   kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(base_channels),
                nn.ReLU(),
                # 16x16 -> 32x32
                nn.ConvTranspose2d(base_channels, base_channels // 2, 
                                   kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(base_channels // 2),
                nn.ReLU(),
                # 32x32 -> 28x28
                nn.Conv2d(base_channels // 2, out_channels, kernel_size=5, stride=1, padding=0),
            )
        
        # Final activation layer (applied after t_convs)
        if final_activation == 'sigmoid':
            self.final_act = nn.Sigmoid()
        elif final_activation == 'tanh':
            self.final_act = nn.Tanh()
        else:
            self.final_act = None
    
    def forward(self, x):
        bs = x.shape[0]
        x = self.linear(x)
        x = x.reshape((bs, self.reshape_channels, self.reshape_size, self.reshape_size))
        x = self.t_convs(x)
        if self.final_act is not None:
            x = self.final_act(x)
        return x


class FlexibleAutoEncoder(nn.Module):
    """Flexible AutoEncoder with configurable architecture."""
    
    def __init__(self, in_channels: int, latent_dim: int = 16,
                 base_channels: int = 128, depth: str = 'standard',
                 activation: str = 'relu', final_activation: str = None):
        super().__init__()
        self.encoder = FlexibleEncoder(in_channels, latent_dim, base_channels,
                                        depth, activation)
        self.decoder = FlexibleDecoder(in_channels, latent_dim, base_channels,
                                        depth, activation, final_activation)
    
    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, x):
        return self.decoder(x)
    
    def forward(self, x):
        return self.decode(self.encode(x))


# ============================================================================
# LEARNING RATE SCHEDULERS
# ============================================================================

def get_scheduler(optimizer: torch.optim.Optimizer, scheduler_type: str,
                  total_steps: int, **kwargs) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """Create a learning rate scheduler."""
    if scheduler_type == 'none':
        return None
    elif scheduler_type == 'step':
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=kwargs.get('step_size', total_steps // 4),
            gamma=kwargs.get('gamma', 0.5)
        )
    elif scheduler_type == 'exponential':
        return torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=kwargs.get('gamma', 0.99)
        )
    elif scheduler_type == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps
        )
    elif scheduler_type == 'cosine_warm':
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=kwargs.get('T_0', total_steps // 2)
        )
    elif scheduler_type == 'linear':
        return torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=0.1, total_iters=total_steps
        )
    else:
        return None


# ============================================================================
# TRAINING AND EVALUATION
# ============================================================================

def train_epoch_with_eval(model: nn.Module, train_dataloader: DataLoader,
                           eval_dataloader: DataLoader, optimizer: torch.optim.Optimizer,
                           scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
                           device: torch.device, eval_interval: int = 100,
                           log_interval: int = 50) -> Dict:
    """Train for one epoch with periodic evaluation."""
    model.train()
    
    train_losses = []
    eval_losses = []
    eval_points = []
    lr_values = []
    
    total_batches = len(train_dataloader)
    start_time = time.time()
    
    for batch_idx, batch in enumerate(train_dataloader):
        batch = batch.to(device)
        
        # Forward pass
        preds = model(batch)
        loss = torch.nn.functional.mse_loss(preds, batch)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        if scheduler:
            scheduler.step()
        
        train_losses.append(loss.item())
        lr_values.append(optimizer.param_groups[0]['lr'])
        
        # Periodic evaluation
        if (batch_idx + 1) % eval_interval == 0:
            model.eval()
            eval_loss = 0.0
            n_eval = 0
            with torch.inference_mode():
                for eval_batch in eval_dataloader:
                    eval_batch = eval_batch.to(device)
                    eval_preds = model(eval_batch)
                    eval_loss += torch.nn.functional.mse_loss(eval_preds, eval_batch).item()
                    n_eval += 1
            eval_losses.append(eval_loss / n_eval)
            eval_points.append(batch_idx + 1)
            model.train()
        
        # Progress update
        if (batch_idx + 1) % log_interval == 0 or batch_idx == total_batches - 1:
            elapsed = time.time() - start_time
            current_lr = optimizer.param_groups[0]['lr']
            print_progress(batch_idx + 1, total_batches, loss.item(), elapsed,
                          extra=f"LR: {current_lr:.2e}")
    
    epoch_time = time.time() - start_time
    print()
    
    return {
        'train_losses': train_losses,
        'eval_losses': eval_losses,
        'eval_points': eval_points,
        'lr_values': lr_values,
        'epoch_time': epoch_time
    }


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
    
    with torch.inference_mode():
        sample_batch = next(iter(dataloader)).to(device)
        sample_preds = model(sample_batch)
    
    return avg_loss, sample_batch.cpu(), sample_preds.cpu()


# ============================================================================
# VISUALIZATION
# ============================================================================

def save_reconstruction_plot(original: torch.Tensor, reconstructed: torch.Tensor,
                              save_path: str, title: str = "Reconstruction") -> None:
    """Save a reconstruction comparison plot."""
    n_samples = min(8, original.shape[0])
    
    fig, axes = plt.subplots(2, n_samples, figsize=(n_samples * 1.5, 3))
    fig.suptitle(title, fontsize=12, fontweight='bold')
    
    for i in range(n_samples):
        axes[0, i].imshow(original[i].squeeze(), cmap='gray_r')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Original', fontsize=9)
        
        axes[1, i].imshow(reconstructed[i].squeeze(), cmap='gray_r')
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Reconstructed', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [INFO] Saved: {save_path}")


def save_latent_space_plot(model: nn.Module, dataloader: DataLoader,
                            device: torch.device, save_path: str,
                            latent_dim: int) -> None:
    """Visualize the latent space (works best for 2D latent space)."""
    if latent_dim > 2:
        print(f"  [INFO] Skipping latent space plot for {latent_dim}D (requires 2D)")
        return
    
    model.eval()
    latent_vectors = []
    labels = []
    
    # We need labels for coloring - get them from original dataset
    mnist = load_dataset("mnist")
    label_map = {i: mnist["test"]["label"][i] for i in range(len(mnist["test"]["label"]))}
    
    with torch.inference_mode():
        for i, batch in enumerate(dataloader):
            batch = batch.to(device)
            latent = model.encode(batch)
            latent_vectors.append(latent.cpu().numpy())
            # Get labels for this batch
            start_idx = i * dataloader.batch_size
            end_idx = min(start_idx + batch.shape[0], len(label_map))
            batch_labels = [label_map.get(j, 0) for j in range(start_idx, end_idx)]
            labels.extend(batch_labels)
    
    latent_vectors = np.concatenate(latent_vectors, axis=0)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(latent_vectors[:, 0], latent_vectors[:, 1],
                         c=labels[:len(latent_vectors)], cmap='tab10', alpha=0.6, s=10)
    plt.colorbar(scatter, ax=ax, label='Digit')
    ax.set_xlabel('Latent Dimension 1', fontsize=12)
    ax.set_ylabel('Latent Dimension 2', fontsize=12)
    ax.set_title('Latent Space Visualization', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [INFO] Saved latent space plot: {save_path}")


def save_training_curves(results: Dict, save_path: str, title: str = "") -> None:
    """Save training and evaluation loss curves with LR."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f'Training Curves{": " + title if title else ""}',
                 fontsize=14, fontweight='bold')
    
    # Training loss
    axes[0].plot(results['train_losses'], 'b-', alpha=0.3, label='Loss')
    window = min(50, len(results['train_losses']) // 10)
    if window > 1:
        ma = np.convolve(results['train_losses'], np.ones(window)/window, mode='valid')
        axes[0].plot(range(window-1, len(results['train_losses'])), ma, 'r-', linewidth=2)
    axes[0].set_xlabel('Batch')
    axes[0].set_ylabel('Training Loss')
    axes[0].set_title('Training Loss')
    axes[0].grid(True, alpha=0.3)
    
    # Evaluation loss
    if results['eval_losses']:
        axes[1].plot(results['eval_points'], results['eval_losses'], 'g-o', linewidth=2)
        axes[1].set_xlabel('Batch')
        axes[1].set_ylabel('Evaluation Loss')
        axes[1].set_title('Evaluation Loss')
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, 'No eval data', ha='center', va='center')
    
    # Learning rate
    axes[2].plot(results['lr_values'], 'm-', linewidth=2)
    axes[2].set_xlabel('Batch')
    axes[2].set_ylabel('Learning Rate')
    axes[2].set_title('Learning Rate Schedule')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [INFO] Saved: {save_path}")


def save_comparison_summary(all_results: Dict, save_path: str) -> None:
    """Save a summary comparison of all experiments."""
    n_experiments = len(all_results)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Experiment 3: All Ideas Comparison', fontsize=14, fontweight='bold')
    
    names = list(all_results.keys())
    final_train = [np.mean(r['train_losses'][-100:]) for r in all_results.values()]
    final_eval = [r['final_eval_loss'] for r in all_results.values()]
    times = [r['epoch_time'] for r in all_results.values()]
    
    colors = plt.cm.Set2(np.linspace(0, 1, n_experiments))
    
    # Final training loss comparison
    bars1 = axes[0, 0].bar(range(n_experiments), final_train, color=colors)
    axes[0, 0].set_xticks(range(n_experiments))
    axes[0, 0].set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Final Training Loss (avg last 100 batches)')
    
    # Final evaluation loss comparison
    axes[0, 1].bar(range(n_experiments), final_eval, color=colors)
    axes[0, 1].set_xticks(range(n_experiments))
    axes[0, 1].set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Final Evaluation Loss')
    
    # Run time comparison (the timed loop includes the periodic test passes)
    axes[1, 0].bar(range(n_experiments), times, color=colors)
    axes[1, 0].set_xticks(range(n_experiments))
    axes[1, 0].set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    axes[1, 0].set_ylabel('Time (s)')
    axes[1, 0].set_title('Run time, including periodic evaluation')
    
    # Loss curves overlay
    for name, result in all_results.items():
        window = 50
        if len(result['train_losses']) > window:
            ma = np.convolve(result['train_losses'], np.ones(window)/window, mode='valid')
            axes[1, 1].plot(range(window-1, len(result['train_losses'])), ma,
                           label=name, alpha=0.8)
    axes[1, 1].set_xlabel('Batch')
    axes[1, 1].set_ylabel('Training Loss')
    axes[1, 1].set_title('Training Loss Comparison')
    axes[1, 1].legend(loc='upper right', fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [INFO] Saved comparison summary: {save_path}")


def save_results_csv(all_results: Dict, save_path: str) -> None:
    """Save one row per run: mean of the last 100 training-batch losses, test MSE
    after the last batch, wall time of the training loop (including the periodic
    test passes), and the run's settings."""
    rows = []
    for name, result in all_results.items():
        train = np.mean(result['train_losses'][-100:]) if result['train_losses'] else 0
        rows.append({
            'experiment': name,
            'final_train_loss': f"{train:.6f}",
            'final_eval_loss': f"{result['final_eval_loss']:.6f}",
            'time_seconds': f"{result['epoch_time']:.2f}",
            'config': str(result.get('config', {})),
        })
    
    with open(save_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    
    print(f"  [INFO] Saved results CSV: {save_path}")


def save_detailed_log_csv(results: Dict, name: str, save_path: str) -> None:
    """Save detailed training log to CSV."""
    with open(save_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['experiment', 'batch', 'train_loss', 'learning_rate'])
        for i, (loss, lr) in enumerate(zip(results['train_losses'], results['lr_values'])):
            writer.writerow([name, i, loss, lr])
    
    print(f"  [INFO] Saved detailed log: {save_path}")


# ============================================================================
# EXPERIMENT IMPLEMENTATIONS
# ============================================================================

def run_latent_experiment(mnist, device: torch.device, output_dir: str,
                           timestamp: str, args: argparse.Namespace) -> Dict:
    """Experiment: Different latent space dimensions."""
    print_header("IDEA 1: LATENT SPACE DIMENSIONALITY")
    
    latent_dims = args.latent_dims if hasattr(args, 'latent_dims') and args.latent_dims else [2, 8, 16]
    results = {}
    
    for latent_dim in latent_dims:
        print_subsection(f"Training with latent_dim = {latent_dim}")
        
        train_dl, eval_dl = create_dataloaders(mnist, args.batch_size)
        
        model = FlexibleAutoEncoder(1, latent_dim=latent_dim).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, eps=1e-5)
        
        total_steps = len(train_dl) * args.epochs
        scheduler = get_scheduler(optimizer, 'none', total_steps)
        
        all_train_losses = []
        all_eval_losses = []
        all_eval_points = []
        all_lr_values = []
        total_time = 0
        
        for epoch in range(args.epochs):
            print(f"\n  Epoch {epoch + 1}/{args.epochs}")
            epoch_results = train_epoch_with_eval(model, train_dl, eval_dl, optimizer,
                                                   scheduler, device, eval_interval=100)
            all_train_losses.extend(epoch_results['train_losses'])
            offset = len(all_train_losses) - len(epoch_results['train_losses'])
            all_eval_points.extend([p + offset for p in epoch_results['eval_points']])
            all_eval_losses.extend(epoch_results['eval_losses'])
            all_lr_values.extend(epoch_results['lr_values'])
            total_time += epoch_results['epoch_time']
        
        final_eval, orig, recon = evaluate_model(model, eval_dl, device)
        
        exp_name = f"latent_{latent_dim}"
        results[exp_name] = {
            'train_losses': all_train_losses,
            'eval_losses': all_eval_losses,
            'eval_points': all_eval_points,
            'lr_values': all_lr_values,
            'final_eval_loss': final_eval,
            'epoch_time': total_time,
            'config': {'latent_dim': latent_dim, 'n_params': n_params}
        }
        
        # Save outputs
        exp_dir = os.path.join(output_dir, "latent", exp_name)
        ensure_dir(exp_dir)
        
        save_reconstruction_plot(orig, recon,
                                  os.path.join(exp_dir, f"reconstruction_{timestamp}.png"),
                                  f"Latent Dim = {latent_dim}")
        save_training_curves(results[exp_name],
                             os.path.join(exp_dir, f"curves_{timestamp}.png"),
                             f"Latent Dim = {latent_dim}")
        save_detailed_log_csv(results[exp_name], exp_name,
                               os.path.join(exp_dir, f"log_{timestamp}.csv"))
        
        # Latent space visualization for 2D
        if latent_dim == 2:
            save_latent_space_plot(model, eval_dl, device,
                                    os.path.join(exp_dir, f"latent_space_{timestamp}.png"),
                                    latent_dim)
        
        torch.save(model.state_dict(),
                   os.path.join(exp_dir, f"model_{timestamp}.pt"))
        
        print(f"  Final eval loss: {final_eval:.6f} | Time: {total_time:.2f}s")
    
    return results


def run_sigmoid_experiment(mnist, device: torch.device, output_dir: str,
                            timestamp: str, args: argparse.Namespace) -> Dict:
    """Experiment: Sigmoid activation at decoder output."""
    print_header("IDEA 2: SIGMOID FINAL ACTIVATION")
    
    results = {}
    
    for use_sigmoid in [False, True]:
        activation_name = "sigmoid" if use_sigmoid else "none"
        final_act = "sigmoid" if use_sigmoid else None
        
        print_subsection(f"Training with final_activation = {final_act}")
        
        train_dl, eval_dl = create_dataloaders(mnist, args.batch_size)
        
        model = FlexibleAutoEncoder(1, latent_dim=16, final_activation=final_act).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, eps=1e-5)
        
        all_train_losses = []
        all_eval_losses = []
        all_eval_points = []
        all_lr_values = []
        total_time = 0
        
        for epoch in range(args.epochs):
            print(f"\n  Epoch {epoch + 1}/{args.epochs}")
            epoch_results = train_epoch_with_eval(model, train_dl, eval_dl, optimizer,
                                                   None, device, eval_interval=100)
            all_train_losses.extend(epoch_results['train_losses'])
            offset = len(all_train_losses) - len(epoch_results['train_losses'])
            all_eval_points.extend([p + offset for p in epoch_results['eval_points']])
            all_eval_losses.extend(epoch_results['eval_losses'])
            all_lr_values.extend(epoch_results['lr_values'])
            total_time += epoch_results['epoch_time']
        
        final_eval, orig, recon = evaluate_model(model, eval_dl, device)
        
        exp_name = f"activation_{activation_name}"
        results[exp_name] = {
            'train_losses': all_train_losses,
            'eval_losses': all_eval_losses,
            'eval_points': all_eval_points,
            'lr_values': all_lr_values,
            'final_eval_loss': final_eval,
            'epoch_time': total_time,
            'config': {'final_activation': final_act or 'none'}
        }
        
        exp_dir = os.path.join(output_dir, "sigmoid", exp_name)
        ensure_dir(exp_dir)
        
        save_reconstruction_plot(orig, recon,
                                  os.path.join(exp_dir, f"reconstruction_{timestamp}.png"),
                                  f"Final Activation: {activation_name}")
        save_training_curves(results[exp_name],
                             os.path.join(exp_dir, f"curves_{timestamp}.png"),
                             f"Final Activation: {activation_name}")
        save_detailed_log_csv(results[exp_name], exp_name,
                               os.path.join(exp_dir, f"log_{timestamp}.csv"))
        
        torch.save(model.state_dict(),
                   os.path.join(exp_dir, f"model_{timestamp}.pt"))
        
        print(f"  Final eval loss: {final_eval:.6f} | Time: {total_time:.2f}s")
    
    return results


def run_lr_decay_experiment(mnist, device: torch.device, output_dir: str,
                             timestamp: str, args: argparse.Namespace) -> Dict:
    """Experiment: Different learning rate schedules."""
    print_header("IDEA 3: LEARNING RATE DECAY")
    
    schedulers = ['none', 'step', 'exponential', 'cosine', 'linear']
    results = {}
    
    for sched_type in schedulers:
        print_subsection(f"Training with scheduler = {sched_type}")
        
        train_dl, eval_dl = create_dataloaders(mnist, args.batch_size)
        
        model = FlexibleAutoEncoder(1, latent_dim=16).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, eps=1e-5)
        
        total_steps = len(train_dl) * args.epochs
        scheduler = get_scheduler(optimizer, sched_type, total_steps)
        
        all_train_losses = []
        all_eval_losses = []
        all_eval_points = []
        all_lr_values = []
        total_time = 0
        
        for epoch in range(args.epochs):
            print(f"\n  Epoch {epoch + 1}/{args.epochs}")
            epoch_results = train_epoch_with_eval(model, train_dl, eval_dl, optimizer,
                                                   scheduler, device, eval_interval=100)
            all_train_losses.extend(epoch_results['train_losses'])
            offset = len(all_train_losses) - len(epoch_results['train_losses'])
            all_eval_points.extend([p + offset for p in epoch_results['eval_points']])
            all_eval_losses.extend(epoch_results['eval_losses'])
            all_lr_values.extend(epoch_results['lr_values'])
            total_time += epoch_results['epoch_time']
        
        final_eval, orig, recon = evaluate_model(model, eval_dl, device)
        
        exp_name = f"lr_{sched_type}"
        results[exp_name] = {
            'train_losses': all_train_losses,
            'eval_losses': all_eval_losses,
            'eval_points': all_eval_points,
            'lr_values': all_lr_values,
            'final_eval_loss': final_eval,
            'epoch_time': total_time,
            'config': {'scheduler': sched_type}
        }
        
        exp_dir = os.path.join(output_dir, "lr_decay", exp_name)
        ensure_dir(exp_dir)
        
        save_reconstruction_plot(orig, recon,
                                  os.path.join(exp_dir, f"reconstruction_{timestamp}.png"),
                                  f"LR Schedule: {sched_type}")
        save_training_curves(results[exp_name],
                             os.path.join(exp_dir, f"curves_{timestamp}.png"),
                             f"LR Schedule: {sched_type}")
        save_detailed_log_csv(results[exp_name], exp_name,
                               os.path.join(exp_dir, f"log_{timestamp}.csv"))
        
        torch.save(model.state_dict(),
                   os.path.join(exp_dir, f"model_{timestamp}.pt"))
        
        print(f"  Final eval loss: {final_eval:.6f} | Time: {total_time:.2f}s")
    
    return results


def run_depth_experiment(mnist, device: torch.device, output_dir: str,
                          timestamp: str, args: argparse.Namespace) -> Dict:
    """Experiment: Different network depths."""
    print_header("IDEA 4: NETWORK DEPTH/TOPOLOGY")
    
    depths = ['shallow', 'standard', 'deep']
    results = {}
    
    for depth in depths:
        print_subsection(f"Training with depth = {depth}")
        
        train_dl, eval_dl = create_dataloaders(mnist, args.batch_size)
        
        try:
            model = FlexibleAutoEncoder(1, latent_dim=16, depth=depth).to(device)
        except Exception as e:
            print(f"  [WARNING] Could not create {depth} model: {e}")
            continue
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, eps=1e-5)
        
        # Count parameters
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Model parameters: {n_params:,}")
        
        all_train_losses = []
        all_eval_losses = []
        all_eval_points = []
        all_lr_values = []
        total_time = 0
        
        for epoch in range(args.epochs):
            print(f"\n  Epoch {epoch + 1}/{args.epochs}")
            epoch_results = train_epoch_with_eval(model, train_dl, eval_dl, optimizer,
                                                   None, device, eval_interval=100)
            all_train_losses.extend(epoch_results['train_losses'])
            offset = len(all_train_losses) - len(epoch_results['train_losses'])
            all_eval_points.extend([p + offset for p in epoch_results['eval_points']])
            all_eval_losses.extend(epoch_results['eval_losses'])
            all_lr_values.extend(epoch_results['lr_values'])
            total_time += epoch_results['epoch_time']
        
        final_eval, orig, recon = evaluate_model(model, eval_dl, device)
        
        exp_name = f"depth_{depth}"
        results[exp_name] = {
            'train_losses': all_train_losses,
            'eval_losses': all_eval_losses,
            'eval_points': all_eval_points,
            'lr_values': all_lr_values,
            'final_eval_loss': final_eval,
            'epoch_time': total_time,
            'config': {'depth': depth, 'n_params': n_params}
        }
        
        exp_dir = os.path.join(output_dir, "depth", exp_name)
        ensure_dir(exp_dir)
        
        save_reconstruction_plot(orig, recon,
                                  os.path.join(exp_dir, f"reconstruction_{timestamp}.png"),
                                  f"Depth: {depth} ({n_params:,} params)")
        save_training_curves(results[exp_name],
                             os.path.join(exp_dir, f"curves_{timestamp}.png"),
                             f"Depth: {depth}")
        save_detailed_log_csv(results[exp_name], exp_name,
                               os.path.join(exp_dir, f"log_{timestamp}.csv"))
        
        torch.save(model.state_dict(),
                   os.path.join(exp_dir, f"model_{timestamp}.pt"))
        
        print(f"  Final eval loss: {final_eval:.6f} | Time: {total_time:.2f}s")
    
    return results


def run_eval_loss_experiment(mnist, device: torch.device, output_dir: str,
                              timestamp: str, args: argparse.Namespace) -> Dict:
    """Experiment: Frequent evaluation loss logging."""
    print_header("IDEA 5: EVALUATION LOSS DURING TRAINING")
    
    eval_intervals = [50, 100, 200]
    results = {}
    
    for interval in eval_intervals:
        print_subsection(f"Training with eval_interval = {interval}")
        
        train_dl, eval_dl = create_dataloaders(mnist, args.batch_size)
        
        model = FlexibleAutoEncoder(1, latent_dim=16).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, eps=1e-5)
        
        all_train_losses = []
        all_eval_losses = []
        all_eval_points = []
        all_lr_values = []
        total_time = 0
        
        for epoch in range(args.epochs):
            print(f"\n  Epoch {epoch + 1}/{args.epochs}")
            epoch_results = train_epoch_with_eval(model, train_dl, eval_dl, optimizer,
                                                   None, device, eval_interval=interval)
            all_train_losses.extend(epoch_results['train_losses'])
            offset = len(all_train_losses) - len(epoch_results['train_losses'])
            all_eval_points.extend([p + offset for p in epoch_results['eval_points']])
            all_eval_losses.extend(epoch_results['eval_losses'])
            all_lr_values.extend(epoch_results['lr_values'])
            total_time += epoch_results['epoch_time']
        
        final_eval, orig, recon = evaluate_model(model, eval_dl, device)
        
        exp_name = f"eval_interval_{interval}"
        results[exp_name] = {
            'train_losses': all_train_losses,
            'eval_losses': all_eval_losses,
            'eval_points': all_eval_points,
            'lr_values': all_lr_values,
            'final_eval_loss': final_eval,
            'epoch_time': total_time,
            'config': {'eval_interval': interval, 'n_eval_points': len(all_eval_losses)}
        }
        
        exp_dir = os.path.join(output_dir, "eval_loss", exp_name)
        ensure_dir(exp_dir)
        
        save_reconstruction_plot(orig, recon,
                                  os.path.join(exp_dir, f"reconstruction_{timestamp}.png"),
                                  f"Eval Interval: {interval}")
        save_training_curves(results[exp_name],
                             os.path.join(exp_dir, f"curves_{timestamp}.png"),
                             f"Eval Interval: {interval}")
        save_detailed_log_csv(results[exp_name], exp_name,
                               os.path.join(exp_dir, f"log_{timestamp}.csv"))
        
        torch.save(model.state_dict(),
                   os.path.join(exp_dir, f"model_{timestamp}.pt"))
        
        print(f"  Final eval loss: {final_eval:.6f} | Time: {total_time:.2f}s | "
              f"Eval points: {len(all_eval_losses)}")
    
    return results


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main entry point for Experiment 3."""
    parser = argparse.ArgumentParser(
        description="Experiment 3: Advanced AutoEncoder Experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available ideas:
    latent    - Latent space dimensionality (16 → 2, etc.)
    sigmoid   - Sigmoid activation at decoder output
    lr_decay  - Progressive learning rate decay schedules
    depth     - Network depth variations
    eval_loss - Evaluation loss logging during training
    all       - Run all experiments

Examples:
    python kamp_hw4_3.py --ideas all
    python kamp_hw4_3.py --ideas latent sigmoid --epochs 2
    python kamp_hw4_3.py --ideas latent --latent_dims 2 4 8 16
        """
    )
    
    parser.add_argument(
        "--ideas", "-i",
        nargs="+",
        type=str,
        choices=["latent", "sigmoid", "lr_decay", "depth", "eval_loss", "all"],
        default=["all"],
        help="Ideas to run"
    )
    
    parser.add_argument(
        "--epochs", "-n",
        type=int,
        default=1,
        help="Number of training epochs per experiment"
    )
    
    parser.add_argument(
        "--batch_size", "-b",
        type=int,
        default=64,
        help="Batch size"
    )
    
    parser.add_argument(
        "--learning_rate", "-lr",
        type=float,
        default=1e-4,
        help="Learning rate"
    )
    
    parser.add_argument(
        "--latent_dims",
        nargs="+",
        type=int,
        default=None,
        help="Latent dimensions to test (for latent experiment)"
    )
    
    parser.add_argument(
        "--output_dir", "-o",
        type=str,
        default=None,
        help="Output directory"
    )
    
    args = parser.parse_args()
    
    # Setup
    timestamp = get_timestamp()
    output_dir = args.output_dir or os.path.join("results", f"exp3_{timestamp}")
    ensure_dir(output_dir)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print_header("EXPERIMENT 3: ADVANCED EXPERIMENTS")
    print(f"  Timestamp: {timestamp}")
    print(f"  Device: {device}")
    print(f"  Output Directory: {output_dir}")
    print(f"  Ideas: {args.ideas}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Learning Rate: {args.learning_rate}")
    
    # Load data once
    mnist = load_mnist_data()
    
    # Run selected experiments
    all_results = {}
    ideas_to_run = args.ideas if "all" not in args.ideas else ["latent", "sigmoid", "lr_decay", "depth", "eval_loss"]
    
    for idea in ideas_to_run:
        if idea == "latent":
            results = run_latent_experiment(mnist, device, output_dir, timestamp, args)
            all_results.update(results)
        elif idea == "sigmoid":
            results = run_sigmoid_experiment(mnist, device, output_dir, timestamp, args)
            all_results.update(results)
        elif idea == "lr_decay":
            results = run_lr_decay_experiment(mnist, device, output_dir, timestamp, args)
            all_results.update(results)
        elif idea == "depth":
            results = run_depth_experiment(mnist, device, output_dir, timestamp, args)
            all_results.update(results)
        elif idea == "eval_loss":
            results = run_eval_loss_experiment(mnist, device, output_dir, timestamp, args)
            all_results.update(results)
    
    # Save overall comparison
    print_header("SAVING SUMMARY")
    
    save_comparison_summary(all_results, 
                            os.path.join(output_dir, f"comparison_summary_{timestamp}.png"))
    save_results_csv(all_results,
                     os.path.join(output_dir, f"experiment3_results_{timestamp}.csv"))
    
    # Print final summary
    print_header("EXPERIMENT 3 COMPLETE")
    print("\n  Results Summary:")
    print("  " + "-" * 75)
    print(f"  {'Experiment':<25} | {'Final Train':<12} | {'Final Eval':<12} | {'Time':<10}")
    print("  " + "-" * 75)
    for name, result in all_results.items():
        train = np.mean(result['train_losses'][-100:]) if result['train_losses'] else 0
        print(f"  {name:<25} | {train:<12.6f} | {result['final_eval_loss']:<12.6f} | "
              f"{result['epoch_time']:<8.2f}s")
    print("  " + "-" * 75)
    
    print(f"\n  All results saved to: {output_dir}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
