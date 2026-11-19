#!/usr/bin/env python3
"""
kamp_hw5.py - Image-to-Image Translation with AutoEncoders
CS6078 Generative AI - Homework 5
University of Cincinnati

This script trains an AutoEncoder for image-to-image translation on MNIST,
specifically learning to transform original digit images into edge-detected
versions using PIL's ImageFilter.FIND_EDGES (or other filters).

The script provides:
    - Detailed training progress with real-time status updates
    - CSV logging of all training metrics
    - Timestamp-based file naming for reproducibility
    - Visualization of training loss curves
    - Test mode to evaluate pretrained models
    - Comparison visualizations (input → target → predicted)

Usage:
    python kamp_hw5.py                          # Train with default settings
    python kamp_hw5.py --mode train             # Training mode
    python kamp_hw5.py --mode test              # Test pretrained model
    python kamp_hw5.py --epochs 3               # Train for 3 epochs
    python kamp_hw5.py --filter FIND_EDGES      # Use edge detection filter
    python kamp_hw5.py --filter CONTOUR         # Use contour filter

Author: Ryan Kamp
Date: January 29, 2026
"""

import torch
import torchvision
from PIL import Image, ImageFilter
from torchvision import transforms
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import argparse
import os
import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Tuple, List, Optional, Dict, Any
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from collections import Counter

# Import AutoEncoder from GA5A
from GA5A import AutoEncoder

# =============================================================================
# CONFIGURATION
# =============================================================================

# Available image filters for translation
AVAILABLE_FILTERS = {
    'FIND_EDGES': ImageFilter.FIND_EDGES,
    'CONTOUR': ImageFilter.CONTOUR,
    'EMBOSS': ImageFilter.EMBOSS,
    'BLUR': ImageFilter.BLUR,
    'SHARPEN': ImageFilter.SHARPEN,
    'EDGE_ENHANCE': ImageFilter.EDGE_ENHANCE,
    'SMOOTH': ImageFilter.SMOOTH,
}

# Default training configuration
DEFAULT_CONFIG = {
    'batch_size': 64,
    'latent_dims': 16,
    'learning_rate': 1e-4,
    'epochs': 1,
    'filter': 'FIND_EDGES',
    'log_interval': 10,
    'eval_interval': 100,
    'save_dir': 'hw5_results',
}

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_timestamp() -> str:
    """Generate a timestamp string for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def print_assignment_header(script_name: str = None) -> None:
    """
    Print the standardized assignment header.
    
    Args:
        script_name: Name of the script being run. If None, auto-detects from sys.argv.
    """
    if script_name is None:
        script_name = os.path.basename(sys.argv[0])
    
    current_date = datetime.now().strftime("%m/%d/%Y")
    
    print()
    print("====================================================")
    print(f"{script_name} CS6078 cheng 2026")
    print("Chapter 3 of Hands-on GenAI")
    print("Assignment 5 Printout – Due 2/5/2026")
    print(f"Date: {current_date}")
    print("Ryan Kamp")
    print("====================================================")
    print()

def print_header(text: str, width: int = 80) -> None:
    """Print a formatted header."""
    print("\n" + "=" * width)
    print(f" {text} ".center(width))
    print("=" * width + "\n")

def print_section(text: str, width: int = 60) -> None:
    """Print a formatted section header."""
    print(f"\n{'─' * width}")
    print(f"  {text}")
    print(f"{'─' * width}\n")

def print_progress(current: int, total: int, prefix: str = '', suffix: str = '', 
                   bar_length: int = 40) -> None:
    """Print a progress bar."""
    percent = current / total
    filled_length = int(bar_length * percent)
    bar = '█' * filled_length + '░' * (bar_length - filled_length)
    print(f'\r{prefix} |{bar}| {percent*100:.1f}% {suffix}', end='', flush=True)

def create_directories(base_dir: str, timestamp: str) -> Dict[str, Path]:
    """Create and return directory structure for results."""
    base_path = Path(base_dir) / f"exp_{timestamp}"
    dirs = {
        'base': base_path,
        'models': base_path / 'models',
        'logs': base_path / 'logs',
        'figures': base_path / 'figures',
    }
    for dir_path in dirs.values():
        dir_path.mkdir(parents=True, exist_ok=True)
    return dirs

# =============================================================================
# DATA LOADING
# =============================================================================

def create_translation_dataset(filter_name: str = 'FIND_EDGES', 
                                train: bool = True) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Create a dataset for image-to-image translation.
    
    Args:
        filter_name: Name of the PIL ImageFilter to apply
        train: Whether to load training or test data
        
    Returns:
        List of (input_tensor, target_tensor) tuples
    """
    print_section(f"Loading MNIST Dataset ({'Training' if train else 'Test'})")
    
    # Load MNIST
    dataset = torchvision.datasets.MNIST('./data/', download=True, train=train)
    data_size = len(dataset)
    
    # Get the filter
    if filter_name not in AVAILABLE_FILTERS:
        raise ValueError(f"Filter '{filter_name}' not available. Choose from: {list(AVAILABLE_FILTERS.keys())}")
    image_filter = AVAILABLE_FILTERS[filter_name]
    
    print(f"  • Dataset size: {data_size:,} images")
    print(f"  • Image filter: {filter_name}")
    print(f"  • Processing images...")
    
    totensor = transforms.ToTensor()
    translated_data = []
    
    for i in range(data_size):
        if i % 10000 == 0:
            print_progress(i, data_size, prefix='  Progress:', 
                          suffix=f'({i:,}/{data_size:,})')
        
        original_image, _ = dataset[i]
        filtered_image = original_image.filter(image_filter)
        translated_data.append((totensor(original_image), totensor(filtered_image)))
    
    print_progress(data_size, data_size, prefix='  Progress:', 
                  suffix=f'({data_size:,}/{data_size:,})')
    print("\n  ✓ Dataset prepared successfully\n")
    
    return translated_data

# =============================================================================
# TRAINING
# =============================================================================

class TrainingLogger:
    """Logger for tracking and saving training metrics."""
    
    def __init__(self, log_path: Path, fieldnames: List[str]):
        self.log_path = log_path
        self.fieldnames = fieldnames
        self.history = {name: [] for name in fieldnames}
        
        # Initialize CSV file
        with open(log_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
    
    def log(self, **kwargs) -> None:
        """Log a row of metrics."""
        for key, value in kwargs.items():
            if key in self.history:
                self.history[key].append(value)
        
        # Append to CSV
        with open(self.log_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(kwargs)
    
    def get_history(self) -> Dict[str, List]:
        """Return the full history of logged metrics."""
        return self.history

def train_epoch(model: nn.Module, 
                train_loader: torch.utils.data.DataLoader,
                optimizer: optim.Optimizer,
                epoch: int,
                logger: TrainingLogger,
                log_interval: int = 10,
                device: str = 'cpu') -> float:
    """
    Train the model for one epoch.
    
    Args:
        model: The AutoEncoder model
        train_loader: DataLoader for training data
        optimizer: The optimizer
        epoch: Current epoch number
        logger: TrainingLogger instance for logging
        log_interval: How often to print progress
        device: Device to use for training
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = len(train_loader)
    
    print_section(f"Training Epoch {epoch}")
    print(f"  • Total batches: {num_batches}")
    print(f"  • Log interval: every {log_interval} batches")
    print()
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        output = model(data)
        loss = torch.nn.functional.mse_loss(output, target)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Track loss
        batch_loss = loss.item()
        total_loss += batch_loss
        
        # Log to CSV
        logger.log(
            epoch=epoch,
            batch=batch_idx,
            batch_loss=batch_loss,
            running_avg_loss=total_loss / (batch_idx + 1),
            timestamp=get_timestamp()
        )
        
        # Print progress
        if batch_idx % log_interval == 0:
            avg_loss = total_loss / (batch_idx + 1)
            progress_pct = (batch_idx + 1) / num_batches * 100
            print(f"  Batch {batch_idx:4d}/{num_batches} ({progress_pct:5.1f}%) | "
                  f"Loss: {batch_loss:.6f} | Avg Loss: {avg_loss:.6f}")
    
    avg_epoch_loss = total_loss / num_batches
    print(f"\n  ✓ Epoch {epoch} Complete | Average Loss: {avg_epoch_loss:.6f}\n")
    
    return avg_epoch_loss

def train_model(config: Dict[str, Any]) -> Tuple[nn.Module, Dict[str, Path], str]:
    """
    Train the image-to-image translation model.
    
    Args:
        config: Training configuration dictionary
        
    Returns:
        Tuple of (trained model, directory paths, timestamp)
    """
    timestamp = get_timestamp()
    
    print_header(f"IMAGE-TO-IMAGE TRANSLATION TRAINING")
    print(f"  Timestamp: {timestamp}")
    print(f"  Filter: {config['filter']}")
    print(f"  Epochs: {config['epochs']}")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Latent dims: {config['latent_dims']}")
    print(f"  Learning rate: {config['learning_rate']}")
    
    # Create directories
    dirs = create_directories(config['save_dir'], timestamp)
    print(f"  Output directory: {dirs['base']}")
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Device: {device}")
    
    # Create dataset and dataloader
    train_data = create_translation_dataset(config['filter'], train=True)
    train_loader = torch.utils.data.DataLoader(
        train_data, 
        batch_size=config['batch_size'], 
        shuffle=True
    )
    
    # Create model
    print_section("Initializing Model")
    model = AutoEncoder(in_channels=1, latent_dims=config['latent_dims'])
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  • Total parameters: {total_params:,}")
    print(f"  • Trainable parameters: {trainable_params:,}")
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    print(f"  • Optimizer: Adam (lr={config['learning_rate']})")
    
    # Initialize logger
    log_path = dirs['logs'] / f"training_log_{timestamp}.csv"
    logger = TrainingLogger(
        log_path,
        fieldnames=['epoch', 'batch', 'batch_loss', 'running_avg_loss', 'timestamp']
    )
    print(f"  • Log file: {log_path}")
    
    # Training loop
    epoch_losses = []
    total_start_time = datetime.now()
    
    for epoch in range(1, config['epochs'] + 1):
        epoch_start_time = datetime.now()
        
        avg_loss = train_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            epoch=epoch,
            logger=logger,
            log_interval=config['log_interval'],
            device=device
        )
        
        epoch_time = (datetime.now() - epoch_start_time).total_seconds()
        epoch_losses.append({
            'epoch': epoch,
            'loss': avg_loss,
            'time': epoch_time
        })
        
        print(f"  Epoch {epoch} time: {epoch_time:.2f}s")
    
    total_time = (datetime.now() - total_start_time).total_seconds()
    
    # Save model
    model_path = dirs['models'] / f"model_{config['filter'].lower()}_{timestamp}.pt"
    torch.save(model.state_dict(), model_path)
    
    print_section("Training Complete")
    print(f"  • Total training time: {total_time:.2f}s")
    print(f"  • Final loss: {epoch_losses[-1]['loss']:.6f}")
    print(f"  • Model saved to: {model_path}")
    
    # Save epoch summary
    summary_path = dirs['logs'] / f"epoch_summary_{timestamp}.csv"
    with open(summary_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'loss', 'time'])
        writer.writeheader()
        writer.writerows(epoch_losses)
    print(f"  • Epoch summary saved to: {summary_path}")
    
    # Generate loss curve
    generate_loss_curve(logger.get_history(), dirs['figures'], timestamp, config['filter'])
    
    return model, dirs, timestamp

# =============================================================================
# TESTING
# =============================================================================

def test_model(model: nn.Module,
               filter_name: str,
               num_samples: int = 16,
               device: str = 'cpu') -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Test the model on sample images.
    
    Args:
        model: Trained AutoEncoder model
        filter_name: Name of the filter used during training
        num_samples: Number of samples to test
        device: Device to use
        
    Returns:
        Tuple of (inputs, targets, predictions) tensors
    """
    print_section("Testing Model")
    
    # Create test dataset
    test_data = create_translation_dataset(filter_name, train=False)
    
    # Get samples
    test_loader = torch.utils.data.DataLoader(
        test_data[:num_samples],
        batch_size=num_samples,
        shuffle=False
    )
    
    model.eval()
    with torch.inference_mode():
        inputs, targets = next(iter(test_loader))
        inputs, targets = inputs.to(device), targets.to(device)
        predictions = model(inputs)
    
    print(f"  • Tested on {num_samples} samples")
    
    # Calculate test loss
    test_loss = torch.nn.functional.mse_loss(predictions, targets).item()
    print(f"  • Test MSE Loss: {test_loss:.6f}")
    
    return inputs.cpu(), targets.cpu(), predictions.cpu()

# =============================================================================
# VISUALIZATION
# =============================================================================

def generate_loss_curve(history: Dict[str, List], 
                        save_dir: Path, 
                        timestamp: str,
                        filter_name: str) -> None:
    """Generate and save the training loss curve."""
    print_section("Generating Loss Curve")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    batches = list(range(len(history['batch_loss'])))
    ax.plot(batches, history['batch_loss'], 'b-', alpha=0.3, label='Batch Loss')
    ax.plot(batches, history['running_avg_loss'], 'r-', linewidth=2, label='Running Average')
    
    ax.set_xlabel('Batch', fontsize=12)
    ax.set_ylabel('MSE Loss', fontsize=12)
    ax.set_title(f'Training Loss Curve - Image Translation ({filter_name})\n{timestamp}', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    save_path = save_dir / f"loss_curve_{timestamp}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Loss curve saved to: {save_path}")

def generate_comparison_figure(inputs: torch.Tensor,
                               targets: torch.Tensor,
                               predictions: torch.Tensor,
                               save_dir: Path,
                               timestamp: str,
                               filter_name: str,
                               num_samples: int = 8) -> None:
    """
    Generate a comparison figure showing input, target, and prediction.
    
    Args:
        inputs: Original input images
        targets: Ground truth filtered images
        predictions: Model predictions
        save_dir: Directory to save the figure
        timestamp: Timestamp for filename
        filter_name: Name of the filter used
        num_samples: Number of samples to display
    """
    print_section("Generating Comparison Figure")
    
    num_samples = min(num_samples, inputs.shape[0])
    
    fig, axes = plt.subplots(3, num_samples, figsize=(2*num_samples, 6))
    
    # Row labels
    row_labels = ['Input', f'Target ({filter_name})', 'Predicted']
    
    for i in range(num_samples):
        # Input
        axes[0, i].imshow(inputs[i].squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_ylabel(row_labels[0], fontsize=12)
        
        # Target
        axes[1, i].imshow(targets[i].squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_ylabel(row_labels[1], fontsize=12)
        
        # Prediction
        axes[2, i].imshow(predictions[i].squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
        axes[2, i].axis('off')
        if i == 0:
            axes[2, i].set_ylabel(row_labels[2], fontsize=12)
    
    # Add row labels on the left
    for ax, label in zip(axes[:, 0], row_labels):
        ax.annotate(label, xy=(-0.1, 0.5), xycoords='axes fraction',
                   fontsize=11, ha='right', va='center', fontweight='bold')
    
    plt.suptitle(f'Image-to-Image Translation Results\n{filter_name} Filter | {timestamp}', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = save_dir / f"comparison_{filter_name.lower()}_{timestamp}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Comparison figure saved to: {save_path}")

def generate_detailed_comparison(inputs: torch.Tensor,
                                  targets: torch.Tensor,
                                  predictions: torch.Tensor,
                                  save_dir: Path,
                                  timestamp: str,
                                  filter_name: str) -> None:
    """
    Generate a detailed comparison figure with error visualization.
    """
    print_section("Generating Detailed Analysis Figure")
    
    num_samples = min(4, inputs.shape[0])
    
    fig, axes = plt.subplots(num_samples, 5, figsize=(15, 3*num_samples))
    
    col_labels = ['Input', f'Target\n({filter_name})', 'Predicted', 'Absolute\nError', 'Error\nHistogram']
    
    for i in range(num_samples):
        input_img = inputs[i].squeeze().numpy()
        target_img = targets[i].squeeze().numpy()
        pred_img = predictions[i].squeeze().numpy()
        error_img = np.abs(target_img - pred_img)
        
        # Input
        axes[i, 0].imshow(input_img, cmap='gray', vmin=0, vmax=1)
        axes[i, 0].axis('off')
        
        # Target
        axes[i, 1].imshow(target_img, cmap='gray', vmin=0, vmax=1)
        axes[i, 1].axis('off')
        
        # Prediction
        axes[i, 2].imshow(pred_img, cmap='gray', vmin=0, vmax=1)
        axes[i, 2].axis('off')
        
        # Absolute Error
        im = axes[i, 3].imshow(error_img, cmap='hot', vmin=0, vmax=0.5)
        axes[i, 3].axis('off')
        plt.colorbar(im, ax=axes[i, 3], fraction=0.046, pad=0.04)
        
        # Error Histogram
        axes[i, 4].hist(error_img.flatten(), bins=50, color='steelblue', alpha=0.7)
        axes[i, 4].set_xlabel('Error')
        axes[i, 4].set_ylabel('Count')
        mse = np.mean(error_img ** 2)
        axes[i, 4].set_title(f'MSE: {mse:.4f}', fontsize=10)
    
    # Column titles
    for j, label in enumerate(col_labels):
        axes[0, j].set_title(label, fontsize=12, fontweight='bold', pad=10)
    
    plt.suptitle(f'Detailed Translation Analysis\n{filter_name} Filter | {timestamp}', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_path = save_dir / f"detailed_analysis_{filter_name.lower()}_{timestamp}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Detailed analysis saved to: {save_path}")

# =============================================================================
# DATASET STATISTICS
# =============================================================================

def compute_dataset_statistics(train: bool = True) -> Dict[str, Any]:
    """
    Compute comprehensive statistics for the MNIST dataset.
    
    Args:
        train: Whether to analyze training or test data
        
    Returns:
        Dictionary containing various statistics
    """
    print_section(f"Computing MNIST Dataset Statistics ({'Training' if train else 'Test'})")
    
    # Load MNIST
    dataset = torchvision.datasets.MNIST('./data/', download=True, train=train)
    data_size = len(dataset)
    
    totensor = transforms.ToTensor()
    
    # Initialize accumulators
    all_pixels = []
    labels = []
    pixel_means = []
    pixel_stds = []
    non_zero_counts = []
    
    print(f"  • Analyzing {data_size:,} images...")
    
    for i in range(data_size):
        if i % 10000 == 0:
            print_progress(i, data_size, prefix='  Progress:', 
                          suffix=f'({i:,}/{data_size:,})')
        
        image, label = dataset[i]
        tensor = totensor(image).numpy().flatten()
        
        labels.append(label)
        pixel_means.append(np.mean(tensor))
        pixel_stds.append(np.std(tensor))
        non_zero_counts.append(np.sum(tensor > 0.1))
        
        # Sample pixels for distribution (every 100th image to save memory)
        if i % 100 == 0:
            all_pixels.extend(tensor.tolist())
    
    print_progress(data_size, data_size, prefix='  Progress:', 
                  suffix=f'({data_size:,}/{data_size:,})')
    print()
    
    # Compute statistics
    label_counts = Counter(labels)
    all_pixels = np.array(all_pixels)
    
    stats = {
        'dataset_size': data_size,
        'image_shape': (28, 28),
        'num_channels': 1,
        'num_classes': 10,
        'label_distribution': dict(sorted(label_counts.items())),
        'global_pixel_mean': float(np.mean(pixel_means)),
        'global_pixel_std': float(np.mean(pixel_stds)),
        'pixel_min': float(np.min(all_pixels)),
        'pixel_max': float(np.max(all_pixels)),
        'avg_non_zero_pixels': float(np.mean(non_zero_counts)),
        'std_non_zero_pixels': float(np.std(non_zero_counts)),
        'pixel_distribution': all_pixels,
        'per_image_means': pixel_means,
        'per_image_stds': pixel_stds,
    }
    
    # Print summary
    print(f"  Dataset Statistics:")
    print(f"    • Total images: {stats['dataset_size']:,}")
    print(f"    • Image shape: {stats['image_shape'][0]}×{stats['image_shape'][1]} pixels")
    print(f"    • Number of classes: {stats['num_classes']}")
    print(f"    • Global pixel mean: {stats['global_pixel_mean']:.4f}")
    print(f"    • Global pixel std: {stats['global_pixel_std']:.4f}")
    print(f"    • Pixel range: [{stats['pixel_min']:.2f}, {stats['pixel_max']:.2f}]")
    print(f"    • Avg non-zero pixels: {stats['avg_non_zero_pixels']:.1f} ± {stats['std_non_zero_pixels']:.1f}")
    print(f"\n  Label Distribution:")
    for label, count in stats['label_distribution'].items():
        pct = count / data_size * 100
        print(f"    Digit {label}: {count:,} ({pct:.1f}%)")
    
    print(f"\n  ✓ Statistics computed successfully")
    
    return stats

def generate_dataset_statistics_figure(stats: Dict[str, Any],
                                        save_dir: Path,
                                        timestamp: str,
                                        train: bool = True) -> None:
    """
    Generate comprehensive visualization of dataset statistics.
    
    Args:
        stats: Dictionary of computed statistics
        save_dir: Directory to save the figure
        timestamp: Timestamp for filename
        train: Whether this is training or test data
    """
    print_section("Generating Dataset Statistics Figures")
    
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Label Distribution (Bar Chart)
    ax1 = fig.add_subplot(2, 3, 1)
    labels = list(stats['label_distribution'].keys())
    counts = list(stats['label_distribution'].values())
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    bars = ax1.bar(labels, counts, color=colors)
    ax1.set_xlabel('Digit', fontsize=11)
    ax1.set_ylabel('Count', fontsize=11)
    ax1.set_title('Label Distribution', fontsize=12, fontweight='bold')
    ax1.set_xticks(labels)
    for bar, count in zip(bars, counts):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100, 
                f'{count:,}', ha='center', va='bottom', fontsize=8)
    
    # 2. Pixel Intensity Distribution (Histogram)
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.hist(stats['pixel_distribution'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax2.axvline(stats['global_pixel_mean'], color='red', linestyle='--', linewidth=2, label=f'Mean: {stats["global_pixel_mean"]:.3f}')
    ax2.set_xlabel('Pixel Intensity', fontsize=11)
    ax2.set_ylabel('Frequency', fontsize=11)
    ax2.set_title('Pixel Intensity Distribution', fontsize=12, fontweight='bold')
    ax2.legend()
    
    # 3. Per-Image Mean Distribution
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.hist(stats['per_image_means'], bins=50, color='forestgreen', alpha=0.7, edgecolor='black')
    ax3.axvline(np.mean(stats['per_image_means']), color='red', linestyle='--', linewidth=2)
    ax3.set_xlabel('Mean Pixel Intensity', fontsize=11)
    ax3.set_ylabel('Number of Images', fontsize=11)
    ax3.set_title('Per-Image Mean Distribution', fontsize=12, fontweight='bold')
    
    # 4. Per-Image Std Distribution
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.hist(stats['per_image_stds'], bins=50, color='coral', alpha=0.7, edgecolor='black')
    ax4.axvline(np.mean(stats['per_image_stds']), color='red', linestyle='--', linewidth=2)
    ax4.set_xlabel('Std of Pixel Intensity', fontsize=11)
    ax4.set_ylabel('Number of Images', fontsize=11)
    ax4.set_title('Per-Image Std Distribution', fontsize=12, fontweight='bold')
    
    # 5. Label Distribution (Pie Chart)
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.pie(counts, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
    ax5.set_title('Label Proportions', fontsize=12, fontweight='bold')
    
    # 6. Summary Statistics Text
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    summary_text = f"""
    MNIST {'Training' if train else 'Test'} Dataset Summary
    {'='*40}
    
    Total Images: {stats['dataset_size']:,}
    Image Shape: {stats['image_shape'][0]} × {stats['image_shape'][1]}
    Channels: {stats['num_channels']}
    Classes: {stats['num_classes']}
    
    Pixel Statistics:
      • Mean: {stats['global_pixel_mean']:.4f}
      • Std: {stats['global_pixel_std']:.4f}
      • Range: [{stats['pixel_min']:.2f}, {stats['pixel_max']:.2f}]
    
    Density Statistics:
      • Avg non-zero pixels: {stats['avg_non_zero_pixels']:.1f}
      • Std non-zero pixels: {stats['std_non_zero_pixels']:.1f}
    """
    ax6.text(0.1, 0.5, summary_text, transform=ax6.transAxes, fontsize=11,
             verticalalignment='center', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    dataset_type = 'train' if train else 'test'
    plt.suptitle(f'MNIST {"Training" if train else "Test"} Dataset Statistics\n{timestamp}', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = save_dir / f"dataset_statistics_{dataset_type}_{timestamp}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Dataset statistics figure saved to: {save_path}")

def generate_sample_images_figure(save_dir: Path, timestamp: str, train: bool = True) -> None:
    """
    Generate a figure showing sample images from each digit class.
    """
    print_section("Generating Sample Images Figure")
    
    dataset = torchvision.datasets.MNIST('./data/', download=True, train=train)
    
    # Collect samples for each digit
    samples_per_digit = {i: [] for i in range(10)}
    num_samples = 5
    
    for image, label in dataset:
        if len(samples_per_digit[label]) < num_samples:
            samples_per_digit[label].append(image)
        if all(len(v) >= num_samples for v in samples_per_digit.values()):
            break
    
    fig, axes = plt.subplots(10, num_samples, figsize=(num_samples * 1.5, 15))
    
    for digit in range(10):
        for j, image in enumerate(samples_per_digit[digit]):
            axes[digit, j].imshow(image, cmap='gray')
            axes[digit, j].axis('off')
        axes[digit, 0].set_ylabel(f'{digit}', fontsize=14, fontweight='bold', rotation=0, 
                                   labelpad=20, va='center')
    
    for j in range(num_samples):
        axes[0, j].set_title(f'Sample {j+1}', fontsize=10)
    
    dataset_type = 'train' if train else 'test'
    plt.suptitle(f'MNIST {"Training" if train else "Test"} Sample Images by Digit\n{timestamp}', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = save_dir / f"sample_images_{dataset_type}_{timestamp}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Sample images figure saved to: {save_path}")

def save_dataset_statistics_csv(stats: Dict[str, Any], 
                                 save_dir: Path, 
                                 timestamp: str,
                                 train: bool = True) -> None:
    """Save dataset statistics to CSV file."""
    dataset_type = 'train' if train else 'test'
    
    # Summary statistics
    summary_path = save_dir / f"dataset_stats_summary_{dataset_type}_{timestamp}.csv"
    summary_data = {
        'metric': ['dataset_size', 'image_height', 'image_width', 'num_channels', 
                   'num_classes', 'global_pixel_mean', 'global_pixel_std',
                   'pixel_min', 'pixel_max', 'avg_non_zero_pixels', 'std_non_zero_pixels'],
        'value': [stats['dataset_size'], stats['image_shape'][0], stats['image_shape'][1],
                  stats['num_channels'], stats['num_classes'], stats['global_pixel_mean'],
                  stats['global_pixel_std'], stats['pixel_min'], stats['pixel_max'],
                  stats['avg_non_zero_pixels'], stats['std_non_zero_pixels']]
    }
    
    with open(summary_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'value'])
        for m, v in zip(summary_data['metric'], summary_data['value']):
            writer.writerow([m, v])
    
    # Label distribution
    dist_path = save_dir / f"dataset_label_distribution_{dataset_type}_{timestamp}.csv"
    with open(dist_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['digit', 'count', 'percentage'])
        total = sum(stats['label_distribution'].values())
        for digit, count in stats['label_distribution'].items():
            writer.writerow([digit, count, count/total*100])
    
    print(f"  ✓ Statistics CSV saved to: {summary_path}")
    print(f"  ✓ Label distribution CSV saved to: {dist_path}")

# =============================================================================
# LATENT SPACE VISUALIZATION
# =============================================================================

def extract_latent_representations(model: nn.Module,
                                    num_samples: int = 1000,
                                    device: str = 'cpu') -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract latent space representations for MNIST samples.
    
    Args:
        model: Trained AutoEncoder model
        num_samples: Number of samples to extract
        device: Device to use
        
    Returns:
        Tuple of (latent_vectors, labels) as numpy arrays
    """
    print_section("Extracting Latent Representations")
    
    # Load MNIST test set with labels
    dataset = torchvision.datasets.MNIST('./data/', download=True, train=False)
    totensor = transforms.ToTensor()
    
    model.eval()
    latent_vectors = []
    labels = []
    
    print(f"  • Extracting {num_samples} latent representations...")
    
    with torch.inference_mode():
        for i in range(min(num_samples, len(dataset))):
            if i % 200 == 0:
                print_progress(i, num_samples, prefix='  Progress:', 
                              suffix=f'({i:,}/{num_samples:,})')
            
            image, label = dataset[i]
            tensor = totensor(image).unsqueeze(0).to(device)
            
            # Get latent representation
            latent = model.encode(tensor)
            latent_vectors.append(latent.cpu().numpy().flatten())
            labels.append(label)
    
    print_progress(num_samples, num_samples, prefix='  Progress:', 
                  suffix=f'({num_samples:,}/{num_samples:,})')
    print()
    
    latent_vectors = np.array(latent_vectors)
    labels = np.array(labels)
    
    print(f"  ✓ Extracted {len(latent_vectors)} latent vectors")
    print(f"  • Latent dimension: {latent_vectors.shape[1]}")
    
    return latent_vectors, labels

def visualize_latent_space_pca(latent_vectors: np.ndarray,
                                labels: np.ndarray,
                                save_dir: Path,
                                timestamp: str) -> Dict[str, float]:
    """
    Visualize latent space using PCA dimensionality reduction.
    
    Args:
        latent_vectors: Array of latent representations
        labels: Array of corresponding digit labels
        save_dir: Directory to save the figure
        timestamp: Timestamp for filename
        
    Returns:
        Dictionary with explained variance ratios
    """
    print_section("Generating PCA Latent Space Visualization")
    
    # Apply PCA
    pca = PCA(n_components=2)
    latent_2d = pca.fit_transform(latent_vectors)
    
    explained_var = pca.explained_variance_ratio_
    print(f"  • PCA explained variance: {explained_var[0]:.2%} + {explained_var[1]:.2%} = {sum(explained_var):.2%}")
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Scatter plot colored by digit
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    for digit in range(10):
        mask = labels == digit
        axes[0].scatter(latent_2d[mask, 0], latent_2d[mask, 1], 
                       c=[colors[digit]], label=str(digit), alpha=0.6, s=30)
    
    axes[0].set_xlabel(f'PC1 ({explained_var[0]:.1%} variance)', fontsize=12)
    axes[0].set_ylabel(f'PC2 ({explained_var[1]:.1%} variance)', fontsize=12)
    axes[0].set_title('Latent Space (PCA) - Colored by Digit', fontsize=13, fontweight='bold')
    axes[0].legend(title='Digit', loc='upper right', ncol=2)
    axes[0].grid(True, alpha=0.3)
    
    # Density plot
    from scipy.stats import gaussian_kde
    xy = np.vstack([latent_2d[:, 0], latent_2d[:, 1]])
    try:
        z = gaussian_kde(xy)(xy)
        idx = z.argsort()
        x, y, z = latent_2d[idx, 0], latent_2d[idx, 1], z[idx]
        scatter = axes[1].scatter(x, y, c=z, s=30, cmap='viridis', alpha=0.7)
        plt.colorbar(scatter, ax=axes[1], label='Density')
    except:
        axes[1].scatter(latent_2d[:, 0], latent_2d[:, 1], alpha=0.5, s=30)
    
    axes[1].set_xlabel(f'PC1 ({explained_var[0]:.1%} variance)', fontsize=12)
    axes[1].set_ylabel(f'PC2 ({explained_var[1]:.1%} variance)', fontsize=12)
    axes[1].set_title('Latent Space (PCA) - Density', fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(f'Latent Space Visualization (PCA)\n{timestamp}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = save_dir / f"latent_space_pca_{timestamp}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ PCA visualization saved to: {save_path}")
    
    return {'pc1_variance': explained_var[0], 'pc2_variance': explained_var[1]}

def visualize_latent_space_tsne(latent_vectors: np.ndarray,
                                 labels: np.ndarray,
                                 save_dir: Path,
                                 timestamp: str,
                                 perplexity: int = 30) -> None:
    """
    Visualize latent space using t-SNE dimensionality reduction.
    
    Args:
        latent_vectors: Array of latent representations
        labels: Array of corresponding digit labels
        save_dir: Directory to save the figure
        timestamp: Timestamp for filename
        perplexity: t-SNE perplexity parameter
    """
    print_section("Generating t-SNE Latent Space Visualization")
    
    print(f"  • Running t-SNE (perplexity={perplexity})...")
    print(f"  • This may take a moment...")
    
    # Apply t-SNE
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, max_iter=1000)
    latent_2d = tsne.fit_transform(latent_vectors)
    
    print(f"  ✓ t-SNE complete")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))
    
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    for digit in range(10):
        mask = labels == digit
        ax.scatter(latent_2d[mask, 0], latent_2d[mask, 1], 
                  c=[colors[digit]], label=str(digit), alpha=0.6, s=40)
    
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.set_title(f'Latent Space Visualization (t-SNE, perplexity={perplexity})\n{timestamp}', 
                 fontsize=14, fontweight='bold')
    ax.legend(title='Digit', loc='upper right', ncol=2, fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = save_dir / f"latent_space_tsne_{timestamp}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ t-SNE visualization saved to: {save_path}")

def generate_latent_space_analysis(latent_vectors: np.ndarray,
                                    labels: np.ndarray,
                                    save_dir: Path,
                                    timestamp: str) -> Dict[str, Any]:
    """
    Generate comprehensive latent space analysis.
    
    Args:
        latent_vectors: Array of latent representations
        labels: Array of corresponding digit labels
        save_dir: Directory to save outputs
        timestamp: Timestamp for filenames
        
    Returns:
        Dictionary with latent space statistics
    """
    print_section("Generating Latent Space Analysis")
    
    latent_dim = latent_vectors.shape[1]
    
    # Compute per-dimension statistics
    dim_means = np.mean(latent_vectors, axis=0)
    dim_stds = np.std(latent_vectors, axis=0)
    dim_mins = np.min(latent_vectors, axis=0)
    dim_maxs = np.max(latent_vectors, axis=0)
    
    # Compute per-class centroids
    centroids = {}
    for digit in range(10):
        mask = labels == digit
        centroids[digit] = np.mean(latent_vectors[mask], axis=0)
    
    # Create comprehensive figure
    fig = plt.figure(figsize=(16, 10))
    
    # 1. Per-dimension mean and std
    ax1 = fig.add_subplot(2, 3, 1)
    dims = np.arange(latent_dim)
    ax1.bar(dims - 0.2, dim_means, 0.4, label='Mean', color='steelblue')
    ax1.bar(dims + 0.2, dim_stds, 0.4, label='Std', color='coral')
    ax1.set_xlabel('Latent Dimension', fontsize=11)
    ax1.set_ylabel('Value', fontsize=11)
    ax1.set_title('Per-Dimension Statistics', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.set_xticks(dims)
    
    # 2. Per-dimension range
    ax2 = fig.add_subplot(2, 3, 2)
    for i in range(latent_dim):
        ax2.plot([i, i], [dim_mins[i], dim_maxs[i]], 'b-', linewidth=2)
        ax2.plot(i, dim_means[i], 'ro', markersize=6)
    ax2.set_xlabel('Latent Dimension', fontsize=11)
    ax2.set_ylabel('Value Range', fontsize=11)
    ax2.set_title('Latent Dimension Ranges', fontsize=12, fontweight='bold')
    ax2.set_xticks(dims)
    
    # 3. Latent vector norms by digit
    ax3 = fig.add_subplot(2, 3, 3)
    norms_by_digit = {d: np.linalg.norm(latent_vectors[labels == d], axis=1) for d in range(10)}
    bp = ax3.boxplot([norms_by_digit[d] for d in range(10)], labels=range(10), patch_artist=True)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax3.set_xlabel('Digit', fontsize=11)
    ax3.set_ylabel('L2 Norm', fontsize=11)
    ax3.set_title('Latent Vector Norms by Digit', fontsize=12, fontweight='bold')
    
    # 4. Centroid heatmap
    ax4 = fig.add_subplot(2, 3, 4)
    centroid_matrix = np.array([centroids[d] for d in range(10)])
    im = ax4.imshow(centroid_matrix, aspect='auto', cmap='RdBu_r')
    ax4.set_xlabel('Latent Dimension', fontsize=11)
    ax4.set_ylabel('Digit', fontsize=11)
    ax4.set_title('Class Centroids Heatmap', fontsize=12, fontweight='bold')
    ax4.set_yticks(range(10))
    ax4.set_xticks(range(latent_dim))
    plt.colorbar(im, ax=ax4)
    
    # 5. Inter-class distances
    ax5 = fig.add_subplot(2, 3, 5)
    distance_matrix = np.zeros((10, 10))
    for i in range(10):
        for j in range(10):
            distance_matrix[i, j] = np.linalg.norm(centroids[i] - centroids[j])
    im = ax5.imshow(distance_matrix, cmap='viridis')
    ax5.set_xlabel('Digit', fontsize=11)
    ax5.set_ylabel('Digit', fontsize=11)
    ax5.set_title('Inter-Class Centroid Distances', fontsize=12, fontweight='bold')
    ax5.set_xticks(range(10))
    ax5.set_yticks(range(10))
    plt.colorbar(im, ax=ax5)
    
    # 6. Summary text
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    summary_text = f"""
    Latent Space Analysis Summary
    {'='*35}
    
    Latent Dimension: {latent_dim}
    Number of Samples: {len(latent_vectors)}
    
    Global Statistics:
      • Mean of means: {np.mean(dim_means):.4f}
      • Mean of stds: {np.mean(dim_stds):.4f}
      • Overall range: [{np.min(latent_vectors):.2f}, {np.max(latent_vectors):.2f}]
    
    Class Separation:
      • Min inter-class dist: {np.min(distance_matrix[distance_matrix > 0]):.4f}
      • Max inter-class dist: {np.max(distance_matrix):.4f}
      • Mean inter-class dist: {np.mean(distance_matrix[distance_matrix > 0]):.4f}
    """
    ax6.text(0.1, 0.5, summary_text, transform=ax6.transAxes, fontsize=11,
             verticalalignment='center', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.suptitle(f'Comprehensive Latent Space Analysis\n{timestamp}', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = save_dir / f"latent_space_analysis_{timestamp}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Latent space analysis saved to: {save_path}")
    
    # Save statistics to CSV
    stats_path = save_dir / f"latent_space_stats_{timestamp}.csv"
    with open(stats_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['dimension', 'mean', 'std', 'min', 'max'])
        for i in range(latent_dim):
            writer.writerow([i, dim_means[i], dim_stds[i], dim_mins[i], dim_maxs[i]])
    
    print(f"  ✓ Latent statistics CSV saved to: {stats_path}")
    
    return {
        'latent_dim': latent_dim,
        'dim_means': dim_means.tolist(),
        'dim_stds': dim_stds.tolist(),
        'centroids': {str(k): v.tolist() for k, v in centroids.items()},
    }

# =============================================================================
# MAIN
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Image-to-Image Translation with AutoEncoders - CS6078 HW5",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Train with default settings (FIND_EDGES filter, 1 epoch)
    python kamp_hw5.py
    
    # Train with 3 epochs
    python kamp_hw5.py --epochs 3
    
    # Use a different filter
    python kamp_hw5.py --filter CONTOUR
    
    # Test a pretrained model
    python kamp_hw5.py --mode test --model_path path/to/model.pt
    
Available filters:
    FIND_EDGES, CONTOUR, EMBOSS, BLUR, SHARPEN, EDGE_ENHANCE, SMOOTH
        """
    )
    
    parser.add_argument( # Mode: train, test, or both
        "--mode", "-m",
        type=str,
        choices=['train', 'test', 'both'],
        default='both',
        help="Mode: train, test, or both (default: both)"
    )
    
    parser.add_argument( # Image filter
        "--filter", "-f",
        type=str,
        default=DEFAULT_CONFIG['filter'],
        choices=list(AVAILABLE_FILTERS.keys()),
        help=f"Image filter to use (default: {DEFAULT_CONFIG['filter']})"
    )
    
    parser.add_argument( # Number of epochs
        "--epochs", "-e",
        type=int,
        default=DEFAULT_CONFIG['epochs'],
        help=f"Number of training epochs (default: {DEFAULT_CONFIG['epochs']})"
    )
    
    parser.add_argument( # Batch size
        "--batch_size", "-b",
        type=int,
        default=DEFAULT_CONFIG['batch_size'],
        help=f"Batch size for training (default: {DEFAULT_CONFIG['batch_size']})"
    )
    
    parser.add_argument( # Latent dimensions
        "--latent_dims", "-l",
        type=int,
        default=DEFAULT_CONFIG['latent_dims'],
        help=f"Latent space dimensionality (default: {DEFAULT_CONFIG['latent_dims']})"
    )
    
    parser.add_argument( # Learning rate
        "--learning_rate", "-lr",
        type=float,
        default=DEFAULT_CONFIG['learning_rate'],
        help=f"Learning rate (default: {DEFAULT_CONFIG['learning_rate']})"
    )
    
    parser.add_argument( # Model path for testing
        "--model_path", "-p",
        type=str,
        default=None,
        help="Path to pretrained model for testing"
    )
    
    parser.add_argument( # Save directory
        "--save_dir", "-s",
        type=str,
        default=DEFAULT_CONFIG['save_dir'],
        help=f"Directory to save results (default: {DEFAULT_CONFIG['save_dir']})"
    )
    
    parser.add_argument( # Number of test samples to visualize
        "--num_test_samples", "-n",
        type=int,
        default=16,
        help="Number of test samples to visualize (default: 16)"
    )
    
    parser.add_argument( # Skip dataset statistics
        "--skip_dataset_stats",
        action='store_true',
        help="Skip generating dataset statistics"
    )
    
    parser.add_argument( # Skip latent space visualization
        "--skip_latent_viz",
        action='store_true',
        help="Skip latent space visualization"
    )
    
    parser.add_argument( # Number of latent samples for visualization
        "--num_latent_samples",
        type=int,
        default=1000,
        help="Number of samples for latent space visualization (default: 1000)"
    )
    
    parser.add_argument( # Comprehensive filter comparison
        "--compare_filters",
        action='store_true',
        help="Run comprehensive comparison across all filters (ignores other options)"
    )
    
    return parser.parse_args()

def run_dataset_statistics(dirs: Dict[str, Path], timestamp: str) -> None:
    """
    Run comprehensive MNIST dataset statistics and generate visualizations.
    This is called at the beginning of the main workflow.
    
    Args:
        dirs: Dictionary of output directories
        timestamp: Timestamp for file naming
    """
    from torchvision import datasets
    
    print_section("MNIST Dataset Statistics")
    print("  Loading MNIST dataset...")
    
    # Load datasets
    train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
    test_data = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())
    
    print()
    print("  " + "=" * 56)
    print("  MNIST DATASET SUMMARY")
    print("  " + "=" * 56)
    print()
    print(f"  Training Set: {len(train_data):,} images")
    print(f"  Test Set: {len(test_data):,} images")
    print(f"  Image Shape: 28×28 grayscale (1 channel)")
    print()
    
    # Get labels directly from targets (fast)
    train_labels = train_data.targets.tolist()
    test_labels = test_data.targets.tolist()
    
    train_counts = Counter(train_labels)
    test_counts = Counter(test_labels)
    
    print("  Label Distribution (Training):")
    for digit in range(10):
        print(f"    Digit {digit}: {train_counts[digit]:,} ({100*train_counts[digit]/len(train_data):.1f}%)")
    
    print()
    print("  Label Distribution (Test):")
    for digit in range(10):
        print(f"    Digit {digit}: {test_counts[digit]:,} ({100*test_counts[digit]/len(test_data):.1f}%)")
    
    # Pixel statistics
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=1000, shuffle=False)
    all_pixels = []
    for images, _ in train_loader:
        all_pixels.append(images.flatten())
    all_pixels = torch.cat(all_pixels)
    
    print()
    print("  Pixel Statistics (Training):")
    print(f"    Mean: {all_pixels.mean():.4f}")
    print(f"    Std: {all_pixels.std():.4f}")
    print(f"    Min: {all_pixels.min():.4f}")
    print(f"    Max: {all_pixels.max():.4f}")
    print()
    
    # Generate comprehensive visualization
    print("  Generating dataset statistics figure...")
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Sample images grid
    ax1 = fig.add_subplot(2, 3, 1)
    sample_indices = [train_labels.index(digit) for digit in range(10)]
    sample_grid = np.zeros((2*28, 5*28))
    for i, idx in enumerate(sample_indices):
        row, col = i // 5, i % 5
        img = train_data[idx][0].squeeze().numpy()
        sample_grid[row*28:(row+1)*28, col*28:(col+1)*28] = img
    ax1.imshow(sample_grid, cmap='gray')
    ax1.set_title('Sample Images (Digits 0-9)', fontsize=12)
    ax1.axis('off')
    
    # 2. Label distribution - Training
    ax2 = fig.add_subplot(2, 3, 2)
    digits = list(range(10))
    train_vals = [train_counts[d] for d in digits]
    bars = ax2.bar(digits, train_vals, color='steelblue', edgecolor='navy')
    ax2.set_xlabel('Digit', fontsize=10)
    ax2.set_ylabel('Count', fontsize=10)
    ax2.set_title('Training Set Distribution', fontsize=12)
    ax2.set_xticks(digits)
    for bar, val in zip(bars, train_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                f'{val:,}', ha='center', va='bottom', fontsize=8)
    
    # 3. Label distribution - Test
    ax3 = fig.add_subplot(2, 3, 3)
    test_vals = [test_counts[d] for d in digits]
    bars = ax3.bar(digits, test_vals, color='coral', edgecolor='darkred')
    ax3.set_xlabel('Digit', fontsize=10)
    ax3.set_ylabel('Count', fontsize=10)
    ax3.set_title('Test Set Distribution', fontsize=12)
    ax3.set_xticks(digits)
    for bar, val in zip(bars, test_vals):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f'{val:,}', ha='center', va='bottom', fontsize=8)
    
    # 4. Pixel intensity histogram
    ax4 = fig.add_subplot(2, 3, 4)
    pixel_sample = all_pixels[::100].numpy()
    ax4.hist(pixel_sample, bins=50, color='forestgreen', edgecolor='darkgreen', alpha=0.7)
    ax4.set_xlabel('Pixel Intensity', fontsize=10)
    ax4.set_ylabel('Frequency', fontsize=10)
    ax4.set_title('Pixel Intensity Distribution', fontsize=12)
    ax4.axvline(x=all_pixels.mean().item(), color='red', linestyle='--',
                label=f'Mean={all_pixels.mean():.3f}')
    ax4.legend()
    
    # 5. Mean image per digit
    ax5 = fig.add_subplot(2, 3, 5)
    mean_images = []
    for digit in range(10):
        digit_indices = [i for i, l in enumerate(train_labels) if l == digit][:500]
        digit_images = torch.stack([train_data[i][0] for i in digit_indices])
        mean_images.append(digit_images.mean(dim=0).squeeze().numpy())
    mean_grid = np.zeros((2*28, 5*28))
    for i, img in enumerate(mean_images):
        row, col = i // 5, i % 5
        mean_grid[row*28:(row+1)*28, col*28:(col+1)*28] = img
    ax5.imshow(mean_grid, cmap='viridis')
    ax5.set_title('Mean Image per Digit (0-9)', fontsize=12)
    ax5.axis('off')
    
    # 6. Summary statistics table
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    stats_text = f"""
    MNIST Dataset Summary
    ─────────────────────
    
    Training Images: 60,000
    Test Images: 10,000
    Image Size: 28 × 28 × 1
    
    Pixel Statistics:
    • Mean: {all_pixels.mean():.4f}
    • Std: {all_pixels.std():.4f}
    • Range: [0, 1]
    
    Class Balance:
    • Min samples: {min(train_counts.values()):,}
    • Max samples: {max(train_counts.values()):,}
    • Ratio: {max(train_counts.values())/min(train_counts.values()):.2f}
    """
    ax6.text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
             verticalalignment='center', transform=ax6.transAxes,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.suptitle('MNIST Dataset Analysis', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_path = dirs['figures'] / f'mnist_dataset_statistics_{timestamp}.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  ✓ Dataset statistics figure saved to: {output_path}")
    
    # Save CSV with statistics
    csv_path = dirs['logs'] / f'mnist_dataset_statistics_{timestamp}.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'value'])
        writer.writerow(['training_images', len(train_data)])
        writer.writerow(['test_images', len(test_data)])
        writer.writerow(['pixel_mean', f'{all_pixels.mean():.4f}'])
        writer.writerow(['pixel_std', f'{all_pixels.std():.4f}'])
        writer.writerow(['pixel_min', f'{all_pixels.min():.4f}'])
        writer.writerow(['pixel_max', f'{all_pixels.max():.4f}'])
        for digit in range(10):
            writer.writerow([f'train_digit_{digit}_count', train_counts[digit]])
        for digit in range(10):
            writer.writerow([f'test_digit_{digit}_count', test_counts[digit]])
    
    print(f"  ✓ Dataset statistics CSV saved to: {csv_path}")
    print()

def main():
    """Main entry point."""
    args = parse_args()
    
    # Check if filter comparison mode is requested
    if args.compare_filters:
        print_assignment_header()
        print_header("FILTER COMPARISON MODE")
        print("  Launching comprehensive filter comparison analysis...")
        print("  This will train and evaluate models for all 7 filters.")
        print()
        
        # Import and run the comparison script
        import subprocess
        cmd = [
            sys.executable,
            str(Path(__file__).parent / "kamp_hw5_filter_comparison.py"),
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--learning_rate", str(args.learning_rate),
            "--latent_dims", str(args.latent_dims),
            "--save_dir", args.save_dir,
        ]
        subprocess.run(cmd)
        return
    
    # Build config
    config = {
        'batch_size': args.batch_size,
        'latent_dims': args.latent_dims,
        'learning_rate': args.learning_rate,
        'epochs': args.epochs,
        'filter': args.filter,
        'log_interval': DEFAULT_CONFIG['log_interval'],
        'eval_interval': DEFAULT_CONFIG['eval_interval'],
        'save_dir': args.save_dir,
    }
    
    # Print standardized assignment header
    print_assignment_header()
    
    print_header("CS6078 GENERATIVE AI - HOMEWORK 5")
    print("  Image-to-Image Translation with AutoEncoders")
    print("  Author: Ryan Kamp")
    print("  University of Cincinnati")
    print()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = None
    dirs = None
    timestamp = get_timestamp()
    
    # Create directories early for dataset stats
    dirs = create_directories(config['save_dir'], timestamp)
    
    # Generate dataset statistics FIRST (before training)
    if not args.skip_dataset_stats:
        run_dataset_statistics(dirs, timestamp)
    
    # Training mode
    if args.mode in ['train', 'both']:
        model, dirs, timestamp = train_model(config)
    
    # Testing mode
    if args.mode in ['test', 'both']:
        if model is None:
            # Load pretrained model
            if args.model_path is None:
                print("Error: --model_path is required for test mode")
                sys.exit(1)
            
            print_section("Loading Pretrained Model")
            model = AutoEncoder(in_channels=1, latent_dims=config['latent_dims'])
            model.load_state_dict(torch.load(args.model_path, weights_only=True))
            print(f"  ✓ Loaded model from: {args.model_path}")
        
        model = model.to(device)
        
        # Run testing
        inputs, targets, predictions = test_model(
            model=model,
            filter_name=config['filter'],
            num_samples=args.num_test_samples,
            device=device
        )
        
        # Generate visualizations
        generate_comparison_figure(
            inputs, targets, predictions,
            dirs['figures'], timestamp, config['filter'],
            num_samples=min(8, args.num_test_samples)
        )
        
        generate_detailed_comparison(
            inputs, targets, predictions,
            dirs['figures'], timestamp, config['filter']
        )
        
        # Save test results
        test_results_path = dirs['logs'] / f"test_results_{timestamp}.csv"
        mse_per_sample = [
            torch.nn.functional.mse_loss(predictions[i], targets[i]).item()
            for i in range(len(predictions))
        ]
        
        with open(test_results_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['sample', 'mse_loss'])
            writer.writeheader()
            for i, mse in enumerate(mse_per_sample):
                writer.writerow({'sample': i, 'mse_loss': mse})
        
        avg_test_mse = np.mean(mse_per_sample)
        print(f"\n  • Average Test MSE: {avg_test_mse:.6f}")
        print(f"  • Test results saved to: {test_results_path}")
        
        # Latent space visualization
        if not args.skip_latent_viz:
            latent_vectors, latent_labels = extract_latent_representations(
                model=model,
                num_samples=args.num_latent_samples,
                device=device
            )
            
            # PCA visualization
            visualize_latent_space_pca(latent_vectors, latent_labels, dirs['figures'], timestamp)
            
            # t-SNE visualization
            visualize_latent_space_tsne(latent_vectors, latent_labels, dirs['figures'], timestamp)
            
            # Comprehensive latent analysis
            generate_latent_space_analysis(latent_vectors, latent_labels, dirs['figures'], timestamp)
    
    # Final summary
    print_header("EXECUTION COMPLETE")
    if dirs:
        print(f"  All results saved to: {dirs['base']}")
        print(f"\n  Contents:")
        for subdir_name, subdir_path in dirs.items():
            if subdir_name != 'base':
                files = list(subdir_path.glob('*'))
                print(f"    {subdir_name}/: {len(files)} files")
                for f in files:
                    print(f"      - {f.name}")
    
    print("\n  Thank you for using the HW5 Image Translation system!")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()
