#!/usr/bin/env python3
"""
kamp_hw5_test.py - Testing Script for Image-to-Image Translation
CS6078 Generative AI - Homework 5
University of Cincinnati

This script tests a pretrained AutoEncoder for image-to-image translation,
similar to GA5C.py but designed for the translation task.

Features:
    - Load and test pretrained translation model
    - Visualize input, target, and predicted images
    - Calculate and report test metrics
    - Save comparison figures with timestamps

Usage:
    python kamp_hw5_test.py --model_path hw5_results/exp_xxx/models/model.pt
    python kamp_hw5_test.py --model_path model.pt --filter FIND_EDGES
    python kamp_hw5_test.py --model_path model.pt --num_samples 32

Author: Ryan Kamp
Date: January 30, 2026
"""

import torch
import torchvision
from PIL import ImageFilter
from torchvision import transforms
import matplotlib.pyplot as plt
import matplotlib as mpl
import argparse
import os
import csv
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Tuple, List, Dict, Optional

# Import AutoEncoder from GA5A
from GA5A import AutoEncoder

# =============================================================================
# CONFIGURATION
# =============================================================================

AVAILABLE_FILTERS = {
    'FIND_EDGES': ImageFilter.FIND_EDGES,
    'CONTOUR': ImageFilter.CONTOUR,
    'EMBOSS': ImageFilter.EMBOSS,
    'BLUR': ImageFilter.BLUR,
    'SHARPEN': ImageFilter.SHARPEN,
    'EDGE_ENHANCE': ImageFilter.EDGE_ENHANCE,
    'SMOOTH': ImageFilter.SMOOTH,
}

# Set matplotlib style
mpl.rcParams["image.cmap"] = "gray"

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
    import sys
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

def print_header(text: str, width: int = 70) -> None:
    """Print a formatted header."""
    print("\n" + "=" * width)
    print(f" {text} ".center(width))
    print("=" * width + "\n")

def print_section(text: str, width: int = 50) -> None:
    """Print a formatted section header."""
    print(f"\n{'─' * width}")
    print(f"  {text}")
    print(f"{'─' * width}\n")

# =============================================================================
# DATA LOADING
# =============================================================================

def load_test_data(filter_name: str, 
                   num_samples: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Load test data for image translation.
    
    Args:
        filter_name: Name of the PIL ImageFilter to apply
        num_samples: Number of test samples to load
        
    Returns:
        Tuple of (input_batch, target_batch) tensors
    """
    print_section("Loading Test Data")
    
    # Load MNIST test set
    dataset = torchvision.datasets.MNIST('./data/', download=True, train=False)
    
    # Get filter
    if filter_name not in AVAILABLE_FILTERS:
        raise ValueError(f"Filter '{filter_name}' not available. Choose from: {list(AVAILABLE_FILTERS.keys())}")
    image_filter = AVAILABLE_FILTERS[filter_name]
    
    print(f"  • Dataset: MNIST test set")
    print(f"  • Filter: {filter_name}")
    print(f"  • Samples: {num_samples}")
    
    totensor = transforms.ToTensor()
    inputs = []
    targets = []
    
    for i in range(min(num_samples, len(dataset))):
        original_image, _ = dataset[i]
        filtered_image = original_image.filter(image_filter)
        inputs.append(totensor(original_image))
        targets.append(totensor(filtered_image))
    
    input_batch = torch.stack(inputs)
    target_batch = torch.stack(targets)
    
    print(f"  ✓ Loaded {len(inputs)} test samples")
    
    return input_batch, target_batch

# =============================================================================
# MODEL TESTING
# =============================================================================

def test_model(model: torch.nn.Module,
               inputs: torch.Tensor,
               targets: torch.Tensor,
               device: str = 'cpu') -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Test the model on input images.
    
    Args:
        model: Trained AutoEncoder model
        inputs: Input image tensor
        targets: Target image tensor (ground truth)
        device: Device to use
        
    Returns:
        Tuple of (predictions, metrics_dict)
    """
    print_section("Running Inference")
    
    model = model.to(device)
    model.eval()
    
    inputs = inputs.to(device)
    targets = targets.to(device)
    
    with torch.inference_mode():
        predictions = model(inputs)
    
    # Calculate metrics
    mse_loss = torch.nn.functional.mse_loss(predictions, targets).item()
    mae_loss = torch.nn.functional.l1_loss(predictions, targets).item()
    
    # Per-sample MSE
    per_sample_mse = [
        torch.nn.functional.mse_loss(predictions[i], targets[i]).item()
        for i in range(len(predictions))
    ]
    
    metrics = {
        'mse_loss': mse_loss,
        'mae_loss': mae_loss,
        'min_sample_mse': min(per_sample_mse),
        'max_sample_mse': max(per_sample_mse),
        'std_sample_mse': float(np.std(per_sample_mse)),
        'per_sample_mse': per_sample_mse,
    }
    
    print(f"  • MSE Loss: {mse_loss:.6f}")
    print(f"  • MAE Loss: {mae_loss:.6f}")
    print(f"  • MSE Range: [{metrics['min_sample_mse']:.6f}, {metrics['max_sample_mse']:.6f}]")
    print(f"  • MSE Std Dev: {metrics['std_sample_mse']:.6f}")
    
    return predictions.cpu(), metrics

# =============================================================================
# VISUALIZATION
# =============================================================================

def show_comparison(inputs: torch.Tensor,
                    targets: torch.Tensor,
                    predictions: torch.Tensor,
                    filter_name: str,
                    save_path: Optional[Path] = None,
                    show: bool = True) -> None:
    """
    Display a comparison of input, target, and predicted images.
    
    Similar to the visualization in GA5C.py but for translation.
    
    Args:
        inputs: Original input images
        targets: Ground truth filtered images
        predictions: Model predictions
        filter_name: Name of the filter used
        save_path: Path to save the figure (optional)
        show: Whether to display the figure
    """
    print_section("Generating Comparison Visualization")
    
    num_samples = min(8, inputs.shape[0])
    
    fig, axes = plt.subplots(3, num_samples, figsize=(num_samples * 2, 6))
    
    row_labels = ['Original', f'Target ({filter_name})', 'Predicted']
    
    for i in range(num_samples):
        for row, (data, label) in enumerate(zip(
            [inputs, targets, predictions], row_labels
        )):
            axes[row, i].imshow(data[i].squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
            axes[row, i].axis('off')
    
    # Add row labels
    for ax, label in zip(axes[:, 0], row_labels):
        ax.set_ylabel(label, fontsize=12, fontweight='bold', rotation=0, 
                     ha='right', va='center', labelpad=60)
    
    plt.suptitle(f'Image-to-Image Translation Test Results\n{filter_name} Filter', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Figure saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()

def show_detailed_results(inputs: torch.Tensor,
                          targets: torch.Tensor,
                          predictions: torch.Tensor,
                          per_sample_mse: List[float],
                          filter_name: str,
                          save_path: Optional[Path] = None,
                          show: bool = True) -> None:
    """
    Display detailed results with error analysis.
    """
    print_section("Generating Detailed Results")
    
    num_samples = min(4, inputs.shape[0])
    
    fig = plt.figure(figsize=(16, 4 * num_samples))
    
    for i in range(num_samples):
        input_img = inputs[i].squeeze().numpy()
        target_img = targets[i].squeeze().numpy()
        pred_img = predictions[i].squeeze().numpy()
        error_img = np.abs(target_img - pred_img)
        
        # Input
        ax1 = fig.add_subplot(num_samples, 5, i * 5 + 1)
        ax1.imshow(input_img, cmap='gray', vmin=0, vmax=1)
        ax1.set_title('Original' if i == 0 else '')
        ax1.axis('off')
        
        # Target
        ax2 = fig.add_subplot(num_samples, 5, i * 5 + 2)
        ax2.imshow(target_img, cmap='gray', vmin=0, vmax=1)
        ax2.set_title(f'Target ({filter_name})' if i == 0 else '')
        ax2.axis('off')
        
        # Prediction
        ax3 = fig.add_subplot(num_samples, 5, i * 5 + 3)
        ax3.imshow(pred_img, cmap='gray', vmin=0, vmax=1)
        ax3.set_title('Predicted' if i == 0 else '')
        ax3.axis('off')
        
        # Error map
        ax4 = fig.add_subplot(num_samples, 5, i * 5 + 4)
        im = ax4.imshow(error_img, cmap='hot', vmin=0, vmax=0.5)
        ax4.set_title('Error Map' if i == 0 else '')
        ax4.axis('off')
        plt.colorbar(im, ax=ax4, fraction=0.046)
        
        # MSE annotation
        ax5 = fig.add_subplot(num_samples, 5, i * 5 + 5)
        ax5.text(0.5, 0.5, f'Sample {i+1}\nMSE: {per_sample_mse[i]:.4f}',
                ha='center', va='center', fontsize=14, 
                transform=ax5.transAxes,
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        ax5.axis('off')
        ax5.set_title('Metrics' if i == 0 else '')
    
    plt.suptitle(f'Detailed Translation Test Results\n{filter_name} Filter', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Detailed results saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()

def save_test_results(metrics: Dict[str, float],
                      save_path: Path,
                      filter_name: str,
                      model_path: str,
                      timestamp: str) -> None:
    """Save test results to CSV file."""
    print_section("Saving Test Results")
    
    # Summary file
    summary_data = {
        'timestamp': timestamp,
        'model_path': model_path,
        'filter': filter_name,
        'mse_loss': metrics['mse_loss'],
        'mae_loss': metrics['mae_loss'],
        'min_sample_mse': metrics['min_sample_mse'],
        'max_sample_mse': metrics['max_sample_mse'],
        'std_sample_mse': metrics['std_sample_mse'],
    }
    
    summary_path = save_path / f"test_summary_{timestamp}.csv"
    with open(summary_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=summary_data.keys())
        writer.writeheader()
        writer.writerow(summary_data)
    
    print(f"  ✓ Summary saved to: {summary_path}")
    
    # Per-sample results
    per_sample_path = save_path / f"test_per_sample_{timestamp}.csv"
    with open(per_sample_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['sample_id', 'mse_loss'])
        writer.writeheader()
        for i, mse in enumerate(metrics['per_sample_mse']):
            writer.writerow({'sample_id': i, 'mse_loss': mse})
    
    print(f"  ✓ Per-sample results saved to: {per_sample_path}")

# =============================================================================
# MAIN
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Test Image-to-Image Translation Model - CS6078 HW5",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Test with a specific model
    python kamp_hw5_test.py --model_path hw5_results/exp_xxx/models/model.pt

    # Test with different number of samples
    python kamp_hw5_test.py --model_path model.pt --num_samples 32

    # Test with a different filter
    python kamp_hw5_test.py --model_path model.pt --filter CONTOUR
        """
    )
    
    parser.add_argument( # Model path
        "--model_path", "-m",
        type=str,
        required=True,
        help="Path to the pretrained model file (.pt)"
    )
    
    parser.add_argument( # Filter type
        "--filter", "-f",
        type=str,
        default='FIND_EDGES',
        choices=list(AVAILABLE_FILTERS.keys()),
        help="Image filter used during training (default: FIND_EDGES)"
    )
    
    parser.add_argument( # Latent dimensions
        "--latent_dims", "-l",
        type=int,
        default=16,
        help="Latent space dimensionality (must match trained model, default: 16)"
    )
    
    parser.add_argument( # Number of samples
        "--num_samples", "-n",
        type=int,
        default=16,
        help="Number of test samples (default: 16)"
    )
    
    parser.add_argument( # Output directory
        "--output_dir", "-o",
        type=str,
        default='hw5_test_results',
        help="Directory to save test results (default: hw5_test_results)"
    )
    
    parser.add_argument( # No show flag
        "--no_show",
        action='store_true',
        help="Don't display figures (only save them)"
    )
    
    return parser.parse_args()

def main():
    """Main entry point."""
    args = parse_args()
    timestamp = get_timestamp()
    
    # Print standardized assignment header
    print_assignment_header()
    
    print_header("CS6078 HW5 - IMAGE TRANSLATION TEST")
    print(f"  Timestamp: {timestamp}")
    print(f"  Model: {args.model_path}")
    print(f"  Filter: {args.filter}")
    print(f"  Samples: {args.num_samples}")
    
    # Create output directory
    output_dir = Path(args.output_dir) / f"test_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Output dir: {output_dir}")
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Device: {device}")
    
    # Load model
    print_section("Loading Model")
    model = AutoEncoder(in_channels=1, latent_dims=args.latent_dims)
    model.load_state_dict(torch.load(args.model_path, weights_only=True))
    print(f"  ✓ Model loaded from: {args.model_path}")
    
    # Load test data
    inputs, targets = load_test_data(args.filter, args.num_samples)
    
    # Run inference
    predictions, metrics = test_model(model, inputs, targets, device)
    
    # Visualizations
    comparison_path = output_dir / f"comparison_{args.filter.lower()}_{timestamp}.png"
    show_comparison(
        inputs, targets, predictions, 
        args.filter, 
        save_path=comparison_path,
        show=not args.no_show
    )
    
    detailed_path = output_dir / f"detailed_{args.filter.lower()}_{timestamp}.png"
    show_detailed_results(
        inputs, targets, predictions,
        metrics['per_sample_mse'],
        args.filter,
        save_path=detailed_path,
        show=not args.no_show
    )
    
    # Save results
    save_test_results(metrics, output_dir, args.filter, args.model_path, timestamp)
    
    # Final summary
    print_header("TEST COMPLETE")
    print(f"  MSE Loss: {metrics['mse_loss']:.6f}")
    print(f"  MAE Loss: {metrics['mae_loss']:.6f}")
    print(f"  Results saved to: {output_dir}")
    print()

if __name__ == "__main__":
    main()
