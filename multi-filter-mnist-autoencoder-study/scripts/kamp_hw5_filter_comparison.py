#!/usr/bin/env python3
"""
kamp_hw5_filter_comparison.py - Comprehensive Filter Comparison Analysis
CS6078 Generative AI - Homework 5
University of Cincinnati

This script performs a comprehensive comparison of image-to-image translation
across all available PIL ImageFilter types. It trains separate AutoEncoder
models for each filter, evaluates them on the same test set, and generates
quantitative and qualitative comparison analyses.

Filters compared (Pillow ImageFilter kernels; Pillow leaves the outer border unfiltered,
2 pixels for BLUR and 1 pixel for the others):
    - FIND_EDGES: 3x3 Laplacian, negatives clipped to 0
    - CONTOUR: 255 plus the same Laplacian
    - EMBOSS: diagonal first difference plus 128
    - BLUR: 5x5 ring average
    - SHARPEN: 2 x center minus the neighbor mean
    - EDGE_ENHANCE: center plus half the Laplacian
    - SMOOTH: weighted 3x3 average

Usage:
    python kamp_hw5_filter_comparison.py                    # Run comparison
    python kamp_hw5_filter_comparison.py --epochs 3         # Train 3 epochs each
    python kamp_hw5_filter_comparison.py --max_batches 50 --num_eval_samples 50   # Quick check

Author: Ryan Kamp
Date: January 30, 2026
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
from collections import Counter
import time

# Import AutoEncoder from GA5A
from GA5A import AutoEncoder

# =============================================================================
# CONFIGURATION
# =============================================================================

# All available image filters for comparison
COMPARISON_FILTERS = {
    'FIND_EDGES': ImageFilter.FIND_EDGES,
    'CONTOUR': ImageFilter.CONTOUR,
    'EMBOSS': ImageFilter.EMBOSS,
    'BLUR': ImageFilter.BLUR,
    'SHARPEN': ImageFilter.SHARPEN,
    'EDGE_ENHANCE': ImageFilter.EDGE_ENHANCE,
    'SMOOTH': ImageFilter.SMOOTH,
}

# What each Pillow kernel computes (output clipped to [0, 255]; the outer border, 2 pixels for
# BLUR and 1 pixel for the others, is copied)
FILTER_DESCRIPTIONS = {
    'FIND_EDGES': '3x3 Laplacian (8 x center minus the 8 neighbors), negatives clipped to 0',
    'CONTOUR': '255 plus the 3x3 Laplacian: white, with dark marks just outside strokes',
    'EMBOSS': 'Center minus its lower-left neighbor, plus 128 (mid-gray)',
    'BLUR': 'Mean of the 16 border cells of a 5x5 window (a ring average)',
    'SHARPEN': '(32 x center - 2 x each neighbor) / 16: 2 x center minus the neighbor mean',
    'EDGE_ENHANCE': '(10 x center - each neighbor) / 2: center plus half the Laplacian',
    'SMOOTH': '(5 x center + each neighbor) / 13: weighted 3x3 average',
}

# Default configuration
DEFAULT_CONFIG = {
    'batch_size': 64,
    'latent_dims': 16,
    'learning_rate': 1e-4,
    'epochs': 1,
    'log_interval': 50,
}

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_timestamp() -> str:
    """Generate a timestamp string for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def print_assignment_header(script_name: str = None) -> None:
    """Print the standardized assignment header."""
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

def create_comparison_directories(base_dir: str, timestamp: str) -> Dict[str, Path]:
    """Create and return directory structure for comparison results."""
    base_path = Path(base_dir) / f"filter_comparison_{timestamp}"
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

def load_mnist_datasets() -> Tuple[torchvision.datasets.MNIST, torchvision.datasets.MNIST]:
    """Load MNIST training and test datasets."""
    print_section("Loading MNIST Dataset")
    
    train_data = torchvision.datasets.MNIST('./data/', download=True, train=True)
    test_data = torchvision.datasets.MNIST('./data/', download=True, train=False)
    
    print(f"  • Training set: {len(train_data):,} images")
    print(f"  • Test set: {len(test_data):,} images")
    
    return train_data, test_data

def create_filtered_dataset(dataset: torchvision.datasets.MNIST,
                             filter_obj: ImageFilter,
                             filter_name: str,
                             verbose: bool = True) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Create a dataset with input-target pairs for a specific filter.
    
    Args:
        dataset: MNIST dataset
        filter_obj: PIL ImageFilter object
        filter_name: Name of the filter for logging
        verbose: Whether to print progress
        
    Returns:
        List of (input_tensor, target_tensor) tuples
    """
    if verbose:
        print(f"    Applying {filter_name} filter...")
    
    totensor = transforms.ToTensor()
    filtered_data = []
    data_size = len(dataset)
    
    for i in range(data_size):
        if verbose and i % 10000 == 0 and i > 0:
            print_progress(i, data_size, prefix='      Progress:', 
                          suffix=f'({i:,}/{data_size:,})')
        
        original_image, _ = dataset[i]
        filtered_image = original_image.filter(filter_obj)
        filtered_data.append((totensor(original_image), totensor(filtered_image)))
    
    if verbose:
        print_progress(data_size, data_size, prefix='      Progress:', 
                      suffix=f'({data_size:,}/{data_size:,})')
        print()
    
    return filtered_data

def prepare_all_filtered_datasets(train_data: torchvision.datasets.MNIST,
                                   test_data: torchvision.datasets.MNIST,
                                   filters: Dict[str, ImageFilter]) -> Dict[str, Dict[str, Any]]:
    """
    Prepare filtered datasets for all filters.
    
    Returns:
        Dictionary with filter names as keys, containing train/test data
    """
    print_section("Preparing Filtered Datasets")
    
    all_datasets = {}
    
    for i, (filter_name, filter_obj) in enumerate(filters.items()):
        print(f"  [{i+1}/{len(filters)}] Processing {filter_name}:")
        
        train_filtered = create_filtered_dataset(train_data, filter_obj, filter_name, verbose=True)
        test_filtered = create_filtered_dataset(test_data, filter_obj, filter_name, verbose=False)
        
        all_datasets[filter_name] = {
            'train': train_filtered,
            'test': test_filtered,
            'filter_obj': filter_obj,
        }
    
    print(f"\n  ✓ All {len(filters)} filtered datasets prepared")
    
    return all_datasets

# =============================================================================
# TRAINING
# =============================================================================

def train_single_filter(filter_name: str,
                        train_data: List[Tuple[torch.Tensor, torch.Tensor]],
                        config: Dict[str, Any],
                        device: str = 'cpu') -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Train an AutoEncoder for a single filter.
    
    Returns:
        Tuple of (trained model, training metrics)
    """
    print(f"\n  Training model for {filter_name}...")
    
    # Create model
    model = AutoEncoder(in_channels=1, latent_dims=config['latent_dims'])
    model = model.to(device)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    
    # DataLoader
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=config['batch_size'],
        shuffle=True
    )
    
    # Training metrics
    batch_losses = []
    epoch_losses = []
    epoch_times = []
    
    max_batches_per_epoch = config.get('max_batches', None)
    batches_per_epoch = min(len(train_loader), max_batches_per_epoch) if max_batches_per_epoch else len(train_loader)
    total_batches = batches_per_epoch * config['epochs']
    batch_count = 0
    
    # Support max_batches for quick testing
    max_batches = config.get('max_batches', None)
    
    for epoch in range(1, config['epochs'] + 1):
        epoch_start = time.time()
        epoch_loss = 0.0
        epoch_batches = 0
        epoch_images = 0
        num_batches = len(train_loader)
        effective_batches = min(num_batches, max_batches) if max_batches else num_batches
        
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            # Stop early if max_batches is set
            if max_batches and batch_idx >= max_batches:
                break
                
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = torch.nn.functional.mse_loss(output, target)
            loss.backward()
            optimizer.step()
            
            batch_loss = loss.item()
            batch_losses.append(batch_loss)
            epoch_loss += batch_loss
            epoch_batches += 1
            epoch_images += data.size(0)
            batch_count += 1
            
            # Progress update
            if batch_idx % config['log_interval'] == 0 or batch_idx == effective_batches - 1:
                progress = batch_count / total_batches * 100 if not max_batches else (batch_count / (max_batches * config['epochs'])) * 100
                print(f"\r    Epoch {epoch}/{config['epochs']} | "
                      f"Batch {batch_idx+1}/{effective_batches} | "
                      f"Loss: {batch_loss:.6f} | "
                      f"Progress: {progress:.1f}%", end='', flush=True)
        
        epoch_time = time.time() - epoch_start
        avg_epoch_loss = epoch_loss / epoch_batches  # mean over the batches trained this epoch
        epoch_losses.append(avg_epoch_loss)
        epoch_times.append(epoch_time)
    
    print(f"\r    ✓ Training complete | Final Loss: {epoch_losses[-1]:.6f} | "
          f"Time: {sum(epoch_times):.1f}s" + " " * 20)
    
    metrics = {
        'filter_name': filter_name,
        'batch_losses': batch_losses,
        'epoch_losses': epoch_losses,
        'epoch_times': epoch_times,
        'final_loss': epoch_losses[-1],
        'total_time': sum(epoch_times),
        'images_per_epoch': epoch_images,
        'epochs': config['epochs'],
    }
    
    return model, metrics

def train_all_filters(all_datasets: Dict[str, Dict[str, Any]],
                       config: Dict[str, Any],
                       dirs: Dict[str, Path],
                       timestamp: str,
                       device: str = 'cpu') -> Dict[str, Dict[str, Any]]:
    """
    Train models for all filters and save results.
    
    Returns:
        Dictionary with filter results including models and metrics
    """
    print_header("TRAINING MODELS FOR ALL FILTERS")
    print(f"  Configuration:")
    print(f"    • Epochs per filter: {config['epochs']}")
    print(f"    • Batch size: {config['batch_size']}")
    print(f"    • Learning rate: {config['learning_rate']}")
    print(f"    • Latent dimensions: {config['latent_dims']}")
    print(f"    • Device: {device}")
    print(f"    • Filters: {len(all_datasets)}")
    if config.get('max_batches'):
        print(f"    • Max batches/epoch: {config['max_batches']} (QUICK TEST)")
    
    results = {}
    total_start = time.time()
    
    for i, (filter_name, dataset_info) in enumerate(all_datasets.items()):
        print(f"\n  ┌─ Filter {i+1}/{len(all_datasets)}: {filter_name} ─┐")
        
        # Train model
        model, metrics = train_single_filter(
            filter_name=filter_name,
            train_data=dataset_info['train'],
            config=config,
            device=device
        )
        
        # Save model
        model_path = dirs['models'] / f"model_{filter_name.lower()}_{timestamp}.pt"
        torch.save(model.state_dict(), model_path)
        metrics['model_path'] = str(model_path)
        
        # Save training log
        log_path = dirs['logs'] / f"training_{filter_name.lower()}_{timestamp}.csv"
        with open(log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['batch', 'loss'])
            for batch_idx, loss in enumerate(metrics['batch_losses']):
                writer.writerow([batch_idx, loss])
        metrics['log_path'] = str(log_path)
        
        results[filter_name] = {
            'model': model,
            'metrics': metrics,
            'test_data': dataset_info['test'],
        }
        
        print(f"  └─ Model saved: {model_path.name}")
    
    total_time = time.time() - total_start
    print(f"\n  ═══════════════════════════════════════════════════")
    print(f"  Total training time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"  Average per filter: {total_time/len(all_datasets):.1f}s")
    print(f"  ═══════════════════════════════════════════════════")
    
    return results

# =============================================================================
# TESTING & EVALUATION
# =============================================================================

def evaluate_single_filter(model: nn.Module,
                            test_data: List[Tuple[torch.Tensor, torch.Tensor]],
                            filter_name: str,
                            num_samples: int = 100,
                            device: str = 'cpu') -> Dict[str, Any]:
    """
    Evaluate a trained model on test data.
    
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    
    # Use DataLoader for consistent evaluation
    test_loader = torch.utils.data.DataLoader(
        test_data[:num_samples],
        batch_size=num_samples,
        shuffle=False
    )
    
    with torch.inference_mode():
        inputs, targets = next(iter(test_loader))
        inputs, targets = inputs.to(device), targets.to(device)
        predictions = model(inputs)
        
        # Compute metrics
        mse = torch.nn.functional.mse_loss(predictions, targets).item()
        mae = torch.nn.functional.l1_loss(predictions, targets).item()
        # Baseline: return the input digit unchanged
        identity_mse = torch.nn.functional.mse_loss(inputs, targets).item()
        
        # Per-sample MSE
        per_sample_mse = []
        for i in range(len(predictions)):
            sample_mse = torch.nn.functional.mse_loss(predictions[i], targets[i]).item()
            per_sample_mse.append(sample_mse)
    
    return {
        'filter_name': filter_name,
        'mse': mse,
        'mae': mae,
        'mse_std': np.std(per_sample_mse),
        'mse_min': np.min(per_sample_mse),
        'mse_max': np.max(per_sample_mse),
        'identity_mse': identity_mse,
        'num_samples': len(per_sample_mse),
        'per_sample_mse': per_sample_mse,
        'inputs': inputs.cpu(),
        'targets': targets.cpu(),
        'predictions': predictions.cpu(),
    }

def evaluate_all_filters(results: Dict[str, Dict[str, Any]],
                          num_samples: int = 100,
                          device: str = 'cpu') -> Dict[str, Dict[str, Any]]:
    """
    Evaluate all trained models.
    
    Returns:
        Dictionary with evaluation results for each filter
    """
    print_section("Evaluating All Models")
    
    eval_results = {}
    
    for filter_name, result in results.items():
        print(f"  Evaluating {filter_name}...")
        
        eval_result = evaluate_single_filter(
            model=result['model'],
            test_data=result['test_data'],
            filter_name=filter_name,
            num_samples=num_samples,
            device=device
        )
        
        eval_results[filter_name] = eval_result
        print(f"    MSE: {eval_result['mse']:.6f} | MAE: {eval_result['mae']:.6f}")
    
    print(f"\n  ✓ All {len(eval_results)} models evaluated")
    
    return eval_results

# =============================================================================
# VISUALIZATION
# =============================================================================

def generate_filter_comparison_grid(eval_results: Dict[str, Dict[str, Any]],
                                     save_dir: Path,
                                     timestamp: str) -> None:
    """
    Generate a comprehensive grid comparing all filters.
    """
    print_section("Generating Filter Comparison Grid")
    
    num_filters = len(eval_results)
    num_samples = 4
    
    fig, axes = plt.subplots(num_filters, num_samples * 3 + 1, 
                             figsize=(num_samples * 6 + 3, num_filters * 2.5))
    
    filter_names = list(eval_results.keys())
    
    for row, filter_name in enumerate(filter_names):
        result = eval_results[filter_name]
        
        # Filter label
        axes[row, 0].text(0.5, 0.5, filter_name, fontsize=11, fontweight='bold',
                         ha='center', va='center', transform=axes[row, 0].transAxes)
        axes[row, 0].axis('off')
        
        for col in range(num_samples):
            # Input
            axes[row, col * 3 + 1].imshow(result['inputs'][col].squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
            axes[row, col * 3 + 1].axis('off')
            if row == 0:
                axes[row, col * 3 + 1].set_title('Input', fontsize=9)
            
            # Target
            axes[row, col * 3 + 2].imshow(result['targets'][col].squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
            axes[row, col * 3 + 2].axis('off')
            if row == 0:
                axes[row, col * 3 + 2].set_title('Target', fontsize=9)
            
            # Prediction
            axes[row, col * 3 + 3].imshow(result['predictions'][col].squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
            axes[row, col * 3 + 3].axis('off')
            if row == 0:
                axes[row, col * 3 + 3].set_title('Predicted', fontsize=9)
    
    plt.suptitle(f'Filter Comparison: Image-to-Image Translation Results\n{timestamp}',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_path = save_dir / f"comparison_grid_{timestamp}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  ✓ Comparison grid saved to: {save_path}")

def generate_metric_comparison(eval_results: Dict[str, Dict[str, Any]],
                                training_results: Dict[str, Dict[str, Any]],
                                save_dir: Path,
                                timestamp: str) -> None:
    """
    Generate charts comparing metrics across all filters.
    """
    print_section("Generating Metric Comparison Charts")
    
    filter_names = list(eval_results.keys())
    num_filters = len(filter_names)
    
    # Extract metrics
    mse_values = [eval_results[f]['mse'] for f in filter_names]
    mae_values = [eval_results[f]['mae'] for f in filter_names]
    train_times = [training_results[f]['metrics']['total_time'] for f in filter_names]
    final_losses = [training_results[f]['metrics']['final_loss'] for f in filter_names]
    
    # Sort by MSE for ranking
    sorted_indices = np.argsort(mse_values)
    sorted_filters = [filter_names[i] for i in sorted_indices]
    sorted_mse = [mse_values[i] for i in sorted_indices]
    sorted_mae = [mae_values[i] for i in sorted_indices]
    sorted_times = [train_times[i] for i in sorted_indices]
    sorted_final_loss = [final_losses[i] for i in sorted_indices]
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, num_filters))
    
    # 1. MSE Comparison (sorted)
    bars = axes[0, 0].barh(sorted_filters, sorted_mse, color=colors)
    axes[0, 0].set_xlabel('Test MSE', fontsize=11)
    axes[0, 0].set_title('Test MSE by Filter', fontsize=12, fontweight='bold')
    axes[0, 0].invert_yaxis()
    for bar, val in zip(bars, sorted_mse):
        axes[0, 0].text(val + 0.001, bar.get_y() + bar.get_height()/2,
                       f'{val:.4f}', va='center', fontsize=9)
    
    # 2. MAE Comparison (sorted by MSE)
    bars = axes[0, 1].barh(sorted_filters, sorted_mae, color=colors)
    axes[0, 1].set_xlabel('Test MAE', fontsize=11)
    axes[0, 1].set_title('Test MAE by Filter', fontsize=12, fontweight='bold')
    axes[0, 1].invert_yaxis()
    for bar, val in zip(bars, sorted_mae):
        axes[0, 1].text(val + 0.001, bar.get_y() + bar.get_height()/2,
                       f'{val:.4f}', va='center', fontsize=9)
    
    # 3. Training Time Comparison
    bars = axes[0, 2].barh(sorted_filters, sorted_times, color=colors)
    axes[0, 2].set_xlabel('Training Time (seconds)', fontsize=11)
    axes[0, 2].set_title('Training Time by Filter', fontsize=12, fontweight='bold')
    axes[0, 2].invert_yaxis()
    for bar, val in zip(bars, sorted_times):
        axes[0, 2].text(val + 1, bar.get_y() + bar.get_height()/2,
                       f'{val:.1f}s', va='center', fontsize=9)
    
    # 4. Final Training Loss Comparison
    bars = axes[1, 0].barh(sorted_filters, sorted_final_loss, color=colors)
    axes[1, 0].set_xlabel('Final Training Loss', fontsize=11)
    axes[1, 0].set_title('Final Training Loss by Filter', fontsize=12, fontweight='bold')
    axes[1, 0].invert_yaxis()
    for bar, val in zip(bars, sorted_final_loss):
        axes[1, 0].text(val + 0.001, bar.get_y() + bar.get_height()/2,
                       f'{val:.4f}', va='center', fontsize=9)
    
    # 5. MSE Distribution Box Plot
    mse_per_sample = {f: eval_results[f]['per_sample_mse'] for f in sorted_filters}
    bp = axes[1, 1].boxplot([mse_per_sample[f] for f in sorted_filters], 
                            labels=sorted_filters, patch_artist=True, vert=False)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[1, 1].set_xlabel('Per-Sample MSE', fontsize=11)
    axes[1, 1].set_title('MSE Distribution by Filter', fontsize=12, fontweight='bold')
    
    # 6. Scatter: MSE vs Training Time
    axes[1, 2].scatter(mse_values, train_times, c=range(num_filters), 
                       cmap='viridis', s=200, alpha=0.7)
    for i, f in enumerate(filter_names):
        axes[1, 2].annotate(f, (mse_values[i], train_times[i]), 
                           xytext=(5, 5), textcoords='offset points', fontsize=9)
    axes[1, 2].set_xlabel('Test MSE', fontsize=11)
    axes[1, 2].set_ylabel('Training Time (s)', fontsize=11)
    axes[1, 2].set_title('MSE vs Training Time', fontsize=12, fontweight='bold')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.suptitle(f'Comprehensive Filter Comparison Metrics\n{timestamp}',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_path = save_dir / f"metric_comparison_{timestamp}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  ✓ Metric comparison saved to: {save_path}")

def generate_filter_difficulty_ranking(eval_results: Dict[str, Dict[str, Any]],
                                        save_dir: Path,
                                        timestamp: str) -> List[Tuple[str, float]]:
    """
    Generate a filter difficulty ranking chart.
    
    Returns:
        Sorted list of (filter_name, mse) tuples
    """
    print_section("Generating Filter Difficulty Ranking")
    
    filter_names = list(eval_results.keys())
    mse_values = [eval_results[f]['mse'] for f in filter_names]
    
    # Sort by MSE (lower = easier)
    sorted_pairs = sorted(zip(filter_names, mse_values), key=lambda x: x[1])
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    names = [p[0] for p in sorted_pairs]
    values = [p[1] for p in sorted_pairs]
    
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(names)))
    
    bars = ax.bar(range(len(names)), values, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=11)
    ax.set_ylabel('Test MSE', fontsize=12)
    ax.set_xlabel('Filter (sorted by test MSE)', fontsize=12)
    ax.set_title(f'Test MSE by Filter\n{timestamp}', fontsize=14, fontweight='bold')
    
    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
               f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Mark each filter's identity baseline (the input returned unchanged)
    identity = [eval_results[n]['identity_mse'] for n in names]
    ax.scatter(range(len(names)), identity, marker='_', s=600, color='black', zorder=3,
               label='Input returned unchanged')
    ax.legend(loc='upper left')
    
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    
    save_path = save_dir / f"filter_difficulty_ranking_{timestamp}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  ✓ Difficulty ranking saved to: {save_path}")
    
    return sorted_pairs

def generate_sample_outputs_per_filter(eval_results: Dict[str, Dict[str, Any]],
                                        save_dir: Path,
                                        timestamp: str) -> None:
    """
    Generate individual sample output figures for each filter.
    """
    print_section("Generating Per-Filter Sample Outputs")
    
    for filter_name, result in eval_results.items():
        num_samples = 8
        
        fig, axes = plt.subplots(3, num_samples, figsize=(num_samples * 2, 6))
        
        for i in range(num_samples):
            axes[0, i].imshow(result['inputs'][i].squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
            axes[0, i].axis('off')
            
            axes[1, i].imshow(result['targets'][i].squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
            axes[1, i].axis('off')
            
            axes[2, i].imshow(result['predictions'][i].squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
            axes[2, i].axis('off')
        
        # Row labels
        for ax, label in zip(axes[:, 0], ['Input', f'Target ({filter_name})', 'Predicted']):
            ax.annotate(label, xy=(-0.1, 0.5), xycoords='axes fraction',
                       fontsize=10, ha='right', va='center', fontweight='bold')
        
        plt.suptitle(f'{filter_name} Filter: Translation Results\nTest MSE: {result["mse"]:.6f}\n{timestamp}',
                     fontsize=12, fontweight='bold')
        plt.tight_layout()
        
        save_path = save_dir / f"samples_{filter_name.lower()}_{timestamp}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"    ✓ {filter_name} samples saved")
    
    print(f"\n  ✓ All per-filter samples saved")

# =============================================================================
# ANALYSIS & REPORTING
# =============================================================================

def save_comparison_summary_csv(eval_results: Dict[str, Dict[str, Any]],
                                 training_results: Dict[str, Dict[str, Any]],
                                 save_dir: Path,
                                 timestamp: str) -> None:
    """
    Save comprehensive comparison summary to CSV.
    """
    print_section("Saving Comparison Summary CSV")
    
    summary_path = save_dir / f"comparison_summary_{timestamp}.csv"
    
    with open(summary_path, 'w', newline='') as f:
        fieldnames = ['filter', 'test_mse', 'test_mae', 'mse_std', 'mse_min', 'mse_max',
                      'identity_mse', 'final_train_loss', 'training_time_s', 'epochs', 'rank']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        # Sort by MSE for ranking
        sorted_filters = sorted(eval_results.keys(), 
                               key=lambda x: eval_results[x]['mse'])
        
        for rank, filter_name in enumerate(sorted_filters, 1):
            eval_r = eval_results[filter_name]
            train_r = training_results[filter_name]['metrics']
            
            writer.writerow({
                'filter': filter_name,
                'test_mse': f"{eval_r['mse']:.6f}",
                'test_mae': f"{eval_r['mae']:.6f}",
                'mse_std': f"{eval_r['mse_std']:.6f}",
                'mse_min': f"{eval_r['mse_min']:.6f}",
                'mse_max': f"{eval_r['mse_max']:.6f}",
                'identity_mse': f"{eval_r['identity_mse']:.6f}",
                'final_train_loss': f"{train_r['final_loss']:.6f}",
                'training_time_s': f"{train_r['total_time']:.2f}",
                'epochs': train_r['epochs'],
                'rank': rank,
            })
    
    print(f"  ✓ Summary CSV saved to: {summary_path}")

def generate_comparison_analysis_markdown(eval_results: Dict[str, Dict[str, Any]],
                                           training_results: Dict[str, Dict[str, Any]],
                                           difficulty_ranking: List[Tuple[str, float]],
                                           save_dir: Path,
                                           timestamp: str,
                                           config: Dict[str, Any],
                                           device: str = 'cpu') -> None:
    """
    Write a Markdown summary of the run. Every statement in it is computed from this run's
    training metrics and evaluation results.
    """
    print_section("Generating Comparison Analysis Report")
    
    ranked = [f for f, _ in difficulty_ranking]
    lowest, highest = ranked[0], ranked[-1]
    mse = {f: eval_results[f]['mse'] for f in ranked}
    metrics = {f: training_results[f]['metrics'] for f in ranked}
    n_test = eval_results[lowest]['num_samples']
    images = metrics[lowest]['images_per_epoch']
    times = [metrics[f]['total_time'] for f in ranked]
    
    lines = [
        "# Filter Comparison Summary",
        "",
        f"Run {timestamp} on {device}. One model per filter (the course autoencoder, `GA5A.py`), "
        f"{config['epochs']} epoch(s) of {images:,} training images each, "
        f"scored on the first {n_test:,} MNIST test images (the same images for every filter).",
        "",
        "## Configuration",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Epochs | {config['epochs']} |",
        f"| Batches per epoch | {'all' if not config.get('max_batches') else config['max_batches']} |",
        f"| Training images per epoch | {images:,} |",
        f"| Batch size | {config['batch_size']} |",
        f"| Learning rate | {config['learning_rate']} |",
        f"| Latent dimensions | {config['latent_dims']} |",
        f"| Test images scored | {n_test:,} (the first {n_test:,} of the test split) |",
        "",
        "## Filters",
        "",
        "| Filter | Pillow kernel |",
        "|---|---|",
    ]
    lines += [f"| {f} | {FILTER_DESCRIPTIONS[f]} |" for f in ranked]
    lines += [
        "",
        "## Results, sorted by test MSE",
        "",
        "| Rank | Filter | Test MSE | Test MAE | MSE SD | MSE min | MSE max | Identity MSE | Last-epoch train loss | Training time (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rank, f in enumerate(ranked, 1):
        r = eval_results[f]
        lines.append(f"| {rank} | {f} | {r['mse']:.6f} | {r['mae']:.6f} | {r['mse_std']:.6f} | {r['mse_min']:.6f} | "
                     f"{r['mse_max']:.6f} | {r['identity_mse']:.6f} | {metrics[f]['final_loss']:.6f} | "
                     f"{metrics[f]['total_time']:.1f} |")
    worse = [f for f in ranked if eval_results[f]['mse'] > eval_results[f]['identity_mse']]
    lines += [
        "",
        "Identity MSE is the error of returning the input digit unchanged, on the same test images. "
        "MSE SD is the standard deviation of the per-image errors (not a standard error).",
        "",
        "## Computed observations",
        "",
        f"- Lowest test MSE: {lowest} ({mse[lowest]:.6f}); highest: {highest} ({mse[highest]:.6f}), "
        f"{mse[highest] / mse[lowest]:.1f} times the lowest. The ratio depends on each target's pixel scale "
        "as well as on the model.",
        f"- Test MSE above the identity baseline (the model does worse than returning the input): "
        f"{', '.join(worse) if worse else 'none'}.",
    ]
    if config['epochs'] > 1:
        changes = {f: 100 * (metrics[f]['epoch_losses'][-1] - metrics[f]['epoch_losses'][-2]) /
                   metrics[f]['epoch_losses'][-2] for f in ranked}
        falling = [f for f in ranked if changes[f] < 0]
        lines.append(f"- Training loss change in the last epoch: {min(changes.values()):+.1f}% to "
                     f"{max(changes.values()):+.1f}%; still falling for {len(falling)} of {len(ranked)} filters.")
    lines.append(f"- Training time per filter: {min(times):.1f} s to {max(times):.1f} s "
                 f"(total {sum(times):.1f} s).")
    lines += [
        "",
        "## Files",
        "",
        f"- `logs/comparison_summary_{timestamp}.csv`: the results table above",
        f"- `logs/training_<filter>_{timestamp}.csv`: per-batch training loss",
        f"- `figures/`: comparison grid, metric charts, MSE chart with the identity baseline, per-filter samples",
        f"- `models/model_<filter>_{timestamp}.pt`: trained weights",
        "",
    ]
    
    report_path = save_dir / f"filter_comparison_analysis_{timestamp}.md"
    with open(report_path, 'w') as f:
        f.write("\n".join(lines))
    
    print(f"  ✓ Analysis report saved to: {report_path}")

# =============================================================================
# MAIN
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Filter Comparison Analysis - CS6078 HW5",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run comparison with default settings (1 epoch per filter)
    python kamp_hw5_filter_comparison.py

    # Train for 3 epochs per filter
    python kamp_hw5_filter_comparison.py --epochs 3

    # Specify output directory
    python kamp_hw5_filter_comparison.py --save_dir my_results
        """
    )
    
    parser.add_argument( # Number of epochs
        "--epochs", "-e",
        type=int,
        default=DEFAULT_CONFIG['epochs'],
        help=f"Number of training epochs per filter (default: {DEFAULT_CONFIG['epochs']})"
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
    
    parser.add_argument( # Save directory
        "--save_dir", "-s",
        type=str,
        default='hw5_results',
        help="Directory to save results (default: hw5_results)"
    )
    
    parser.add_argument( # Number of evaluation samples
        "--num_eval_samples",
        type=int,
        default=100,
        help="Number of samples for evaluation (default: 100)"
    )
    
    parser.add_argument( # Max batches for quick testing
        "--max_batches",
        type=int,
        default=None,
        help="Maximum batches per epoch for quick testing (default: None = all batches)"
    )
    
    return parser.parse_args()

def main():
    """Main entry point for filter comparison."""
    args = parse_args()
    timestamp = get_timestamp()
    
    # Print header
    print_assignment_header()
    
    print_header("FILTER COMPARISON ANALYSIS")
    print("  Comparing Image-to-Image Translation Across All Filters")
    print("  Author: Ryan Kamp")
    print("  University of Cincinnati")
    print()
    
    # Configuration
    config = {
        'batch_size': args.batch_size,
        'latent_dims': args.latent_dims,
        'learning_rate': args.learning_rate,
        'epochs': args.epochs,
        'log_interval': DEFAULT_CONFIG['log_interval'],
        'max_batches': args.max_batches,
    }
    
    print(f"  Timestamp: {timestamp}")
    print(f"  Filters to compare: {len(COMPARISON_FILTERS)}")
    print(f"  Epochs per filter: {config['epochs']}")
    if config['max_batches']:
        print(f"  Max batches per epoch: {config['max_batches']} (QUICK TEST MODE)")
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Device: {device}")
    
    # Execution time estimate
    print()
    print("  ┌─────────────────────────────────────────────────────────┐")
    print("  │              ESTIMATED EXECUTION TIME                   │")
    print("  ├─────────────────────────────────────────────────────────┤")
    if config['max_batches']:
        # Quick test mode
        if device == 'cuda':
            est_time = config['max_batches'] * len(COMPARISON_FILTERS) * config['epochs'] * 0.05
        else:
            est_time = config['max_batches'] * len(COMPARISON_FILTERS) * config['epochs'] * 0.8
        print(f"  │  Quick Test Mode ({config['max_batches']} batches/epoch)              │")
    else:
        # Full training (938 batches per epoch for MNIST with batch_size=64)
        batches_per_epoch = 938
        if device == 'cuda':
            # GPU: ~0.02s per batch
            est_time = batches_per_epoch * len(COMPARISON_FILTERS) * config['epochs'] * 0.02
            est_time += 120  # Dataset prep overhead
        else:
            # CPU: ~0.15s per batch
            est_time = batches_per_epoch * len(COMPARISON_FILTERS) * config['epochs'] * 0.15
            est_time += 180  # Dataset prep overhead
    
    if est_time < 60:
        time_str = f"{est_time:.0f} seconds"
    elif est_time < 3600:
        time_str = f"{est_time/60:.1f} minutes"
    else:
        time_str = f"{est_time/3600:.1f} hours"
    
    if device == 'cuda':
        print(f"  │  GPU ({device}): ~{time_str:20s}          │")
        cpu_time = est_time * 7.5  # GPU is ~7.5x faster
        if cpu_time < 60:
            cpu_str = f"{cpu_time:.0f} seconds"
        elif cpu_time < 3600:
            cpu_str = f"{cpu_time/60:.1f} minutes"
        else:
            cpu_str = f"{cpu_time/3600:.1f} hours"
        print(f"  │  (CPU would take: ~{cpu_str})                     │")
    else:
        print(f"  │  CPU: ~{time_str:25s}               │")
        gpu_time = est_time / 7.5
        if gpu_time < 60:
            gpu_str = f"{gpu_time:.0f} seconds"
        elif gpu_time < 3600:
            gpu_str = f"{gpu_time/60:.1f} minutes"
        else:
            gpu_str = f"{gpu_time/3600:.1f} hours"
        print(f"  │  (GPU would take: ~{gpu_str})                      │")
    print("  └─────────────────────────────────────────────────────────┘")
    print()
    
    # Create directories
    dirs = create_comparison_directories(args.save_dir, timestamp)
    print(f"  Output directory: {dirs['base']}")
    
    # Load datasets
    train_data, test_data = load_mnist_datasets()
    
    # Prepare all filtered datasets
    all_datasets = prepare_all_filtered_datasets(train_data, test_data, COMPARISON_FILTERS)
    
    # Train all models
    training_results = train_all_filters(all_datasets, config, dirs, timestamp, device)
    
    # Evaluate all models
    eval_results = evaluate_all_filters(training_results, args.num_eval_samples, device)
    
    # Generate visualizations
    generate_filter_comparison_grid(eval_results, dirs['figures'], timestamp)
    generate_metric_comparison(eval_results, training_results, dirs['figures'], timestamp)
    difficulty_ranking = generate_filter_difficulty_ranking(eval_results, dirs['figures'], timestamp)
    generate_sample_outputs_per_filter(eval_results, dirs['figures'], timestamp)
    
    # Save data files
    save_comparison_summary_csv(eval_results, training_results, dirs['logs'], timestamp)
    
    # Generate analysis report
    generate_comparison_analysis_markdown(eval_results, training_results, 
                                          difficulty_ranking, dirs['base'], 
                                          timestamp, config, device)
    
    # Final summary
    print_header("COMPARISON COMPLETE")
    print(f"  All results saved to: {dirs['base']}")
    print()
    print("  ┌─────────────────────────────────────────────────────────┐")
    print("  │                  FILTER RANKING SUMMARY                 │")
    print("  ├─────────────────────────────────────────────────────────┤")
    for rank, (filter_name, mse) in enumerate(difficulty_ranking, 1):
        indicator = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else "  "
        print(f"  │ {indicator} {rank}. {filter_name:15s} MSE: {mse:.6f}           │")
    print("  └─────────────────────────────────────────────────────────┘")
    print()
    print(f"  Best filter: {difficulty_ranking[0][0]} (MSE: {difficulty_ranking[0][1]:.6f})")
    print(f"  Worst filter: {difficulty_ranking[-1][0]} (MSE: {difficulty_ranking[-1][1]:.6f})")
    print()
    print(f"  📊 Analysis report: {dirs['base']}/filter_comparison_analysis_{timestamp}.md")
    print()
    print("  Thank you for using the Filter Comparison Analysis!")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()
