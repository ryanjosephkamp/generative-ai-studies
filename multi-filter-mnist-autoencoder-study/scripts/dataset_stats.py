#!/usr/bin/env python3
"""
dataset_stats.py - MNIST Dataset Statistics and Visualization
CS6078 Generative AI - Homework 5
University of Cincinnati

This script generates summary statistics and visualizations for the MNIST dataset.

Usage: python dataset_stats.py

Author: Ryan Kamp
Date: January 30, 2026
"""

import torch
from torchvision import datasets, transforms
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from datetime import datetime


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


def main():
    # Print standardized assignment header
    print_assignment_header()
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"hw5_results/dataset_stats_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load MNIST
    print("Loading MNIST dataset...")
    train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
    test_data = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())
    
    print('='*60)
    print('MNIST DATASET STATISTICS')
    print('='*60)
    print()
    print(f'Training Set: {len(train_data):,} images')
    print(f'Test Set: {len(test_data):,} images')
    print(f'Image Shape: 28×28 grayscale (1 channel)')
    print()
    
    # Compute label statistics (use targets directly for speed)
    train_labels = train_data.targets.tolist()
    test_labels = test_data.targets.tolist()
    
    train_counts = Counter(train_labels)
    test_counts = Counter(test_labels)
    
    print('Label Distribution (Training):')
    for digit in range(10):
        print(f'  Digit {digit}: {train_counts[digit]:,} ({100*train_counts[digit]/len(train_data):.1f}%)')
        
    print()
    print('Label Distribution (Test):')
    for digit in range(10):
        print(f'  Digit {digit}: {test_counts[digit]:,} ({100*test_counts[digit]/len(test_data):.1f}%)')
    
    # Pixel statistics
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=1000, shuffle=False)
    all_pixels = []
    for images, _ in train_loader:
        all_pixels.append(images.flatten())
    all_pixels = torch.cat(all_pixels)
    
    print()
    print('Pixel Statistics (Training):')
    print(f'  Mean: {all_pixels.mean():.4f}')
    print(f'  Std: {all_pixels.std():.4f}')
    print(f'  Min: {all_pixels.min():.4f}')
    print(f'  Max: {all_pixels.max():.4f}')
    
    # Generate visualization
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Sample images grid
    ax1 = fig.add_subplot(2, 3, 1)
    sample_indices = []
    for digit in range(10):
        idx = train_labels.index(digit)
        sample_indices.append(idx)
    
    sample_grid = np.zeros((2*28, 5*28))
    for i, idx in enumerate(sample_indices):
        row = i // 5
        col = i % 5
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
    pixel_sample = all_pixels[::100].numpy()  # Sample for efficiency
    ax4.hist(pixel_sample, bins=50, color='forestgreen', edgecolor='darkgreen', alpha=0.7)
    ax4.set_xlabel('Pixel Intensity', fontsize=10)
    ax4.set_ylabel('Frequency', fontsize=10)
    ax4.set_title('Pixel Intensity Distribution', fontsize=12)
    ax4.axvline(x=all_pixels.mean().item(), color='red', linestyle='--', label=f'Mean={all_pixels.mean():.3f}')
    ax4.legend()
    
    # 5. Mean image per digit
    ax5 = fig.add_subplot(2, 3, 5)
    mean_images = []
    for digit in range(10):
        digit_indices = [i for i, l in enumerate(train_labels) if l == digit]
        digit_images = torch.stack([train_data[i][0] for i in digit_indices[:500]])
        mean_img = digit_images.mean(dim=0).squeeze().numpy()
        mean_images.append(mean_img)
    
    mean_grid = np.zeros((2*28, 5*28))
    for i, img in enumerate(mean_images):
        row = i // 5
        col = i % 5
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
    
    output_path = os.path.join(output_dir, f'mnist_statistics_{timestamp}.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print()
    print(f'✓ Statistics figure saved to: {output_path}')
    print()

if __name__ == "__main__":
    main()
