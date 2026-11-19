# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 7 – Diffusion Models (Chapter 4 of Hands-on GenAI)
# Date: February 08, 2026
# kamp_hw7.py

"""
Comprehensive Diffusion Model Training and Analysis Script

This script extends the basic assignment to conduct a systematic study on how
the number of training epochs affects diffusion model performance using the
Smithsonian butterflies dataset.

Usage:
    python kamp_hw7.py [--epochs 1,2,3] [--test] [--seed N]

    --epochs: Comma-separated list of epoch counts (default: 1,2,3,4,5,6,7,8,9,10)
    --test: Run in test mode with reduced epochs for verification
    --seed: Seed for Python, NumPy, and PyTorch (default: none, as in the reported run)

Each epoch count is a separate run that reloads the 50-epoch checkpoint and trains that many
epochs with a new optimizer. Each run saves its final model (about 253 MB), its sample figures,
and its statistics; the run folder also gets all_results.json, summary_metrics.csv,
timing_data.csv, and the files written by results_summary.py.
"""

import os
import sys
import json
import argparse
import random
import shutil
import time
from datetime import datetime
from pathlib import Path
from io import StringIO
import warnings
warnings.filterwarnings('ignore')

import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

from results_summary import summarize

# Import required libraries with individual error handling
IMPORT_ERRORS = []

try:
    from datasets import load_dataset
    DATASETS_AVAILABLE = True
except ImportError as e:
    DATASETS_AVAILABLE = False
    IMPORT_ERRORS.append(f"datasets: {e}")

try:
    from torchvision import transforms
except ImportError as e:
    IMPORT_ERRORS.append(f"torchvision: {e}")

try:
    from diffusers import DDPMScheduler, DDPMPipeline, UNet2DModel
except ImportError as e:
    IMPORT_ERRORS.append(f"diffusers: {e}")

# Try to import genaibook (optional)
try:
    from genaibook.core import show_images, plot_noise_and_denoise
    GENAIBOOK_AVAILABLE = True
except ImportError:
    GENAIBOOK_AVAILABLE = False

if IMPORT_ERRORS:
    print("="*70)
    print("IMPORT WARNINGS")
    print("="*70)
    for err in IMPORT_ERRORS:
        print(f"  - {err}")
    print("\nSome features may not work. Consider running on Google Colab.")
    print("="*70)

# =============================================================================
# CONFIGURATION
# =============================================================================

HEADER = """
======================================================================
Author: Ryan Kamp
Affiliation: Department of Computer Science, University of Cincinnati
Location: Cincinnati, OH, USA
GitHub: https://github.com/ryanjosephkamp
Course: CS6078 Generative AI
Assignment: Assignment 7 – Diffusion Models (Chapter 4 of Hands-on GenAI)
Date: February 08, 2026
kamp_hw7.py Printout
======================================================================
"""

# Default configuration
DEFAULT_CONFIG = {
    'epochs': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'base_epoch': 50,
    'batch_size': 16,
    'image_size': 64,
    'num_train_timesteps': 1000,
    'beta_start': 0.001,
    'beta_end': 0.02,
    'learning_rate': 1e-4,
    'num_generated_images': 4,
    'denoising_vis_interval': 100,  # Show denoising progress every N steps
}

# =============================================================================
# CONSOLE OUTPUT CAPTURE
# =============================================================================

class OutputCapture:
    """Capture console output for saving to file."""
    
    def __init__(self):
        self.captured = StringIO()
        self.original_stdout = sys.stdout
        
    def start(self):
        """Start capturing output."""
        sys.stdout = self
        
    def stop(self):
        """Stop capturing and restore original stdout."""
        sys.stdout = self.original_stdout
        
    def write(self, text):
        """Write to both console and capture buffer."""
        self.original_stdout.write(text)
        self.captured.write(text)
        
    def flush(self):
        """Flush both streams."""
        self.original_stdout.flush()
        
    def get_output(self):
        """Get captured output."""
        return self.captured.getvalue()

# =============================================================================
# DIRECTORY MANAGEMENT
# =============================================================================

def get_project_root():
    """Get the project root directory."""
    script_dir = Path(__file__).parent
    return script_dir.parent

def setup_directories(timestamp, epochs, base_epoch):
    """Create the directory structure for outputs."""
    root = get_project_root()
    
    # Create hw7_output if it doesn't exist
    output_root = root / 'hw7_output'
    output_root.mkdir(exist_ok=True)
    
    # Create timestamped output folder
    run_dir = output_root / f'output_{timestamp}'
    run_dir.mkdir(exist_ok=True)
    
    # Create epoch-specific folders
    epoch_dirs = {}
    for epoch in epochs:
        total_epochs = base_epoch + epoch
        epoch_dir = run_dir / f'GA7Fepoch{total_epochs}'
        epoch_dir.mkdir(exist_ok=True)
        
        # Create result subfolders
        (epoch_dir / 'GA7E_results').mkdir(exist_ok=True)
        (epoch_dir / 'GA7G_results').mkdir(exist_ok=True)
        (epoch_dir / 'GA7H_results').mkdir(exist_ok=True)
        
        epoch_dirs[epoch] = epoch_dir
    
    return run_dir, epoch_dirs

def get_pretrained_model_path():
    """Get the path to the pretrained model."""
    root = get_project_root()
    
    # Check multiple possible locations
    possible_paths = [
        root / 'hw7_models' / 'given_pretrained_model' / 'GA7Fepoch50.pt',
        root / 'hw7_output' / 'original_model' / 'GA7Fepoch50.pt',
        root / 'hw7_scripts' / 'GA7Fepoch50.pt',
        root / 'GA7Fepoch50.pt',
    ]
    
    for path in possible_paths:
        if path.exists():
            return path
    
    raise FileNotFoundError(
        f"Pretrained model not found. Searched in:\n" + 
        "\n".join(str(p) for p in possible_paths)
    )

# =============================================================================
# MODEL DEFINITION
# =============================================================================

def create_model():
    """Create the UNet2D model architecture."""
    return UNet2DModel(
        in_channels=3,
        sample_size=64,
        block_out_channels=(64, 128, 256, 512),
        down_block_types=(
            "DownBlock2D",
            "DownBlock2D",
            "AttnDownBlock2D",
            "AttnDownBlock2D",
        ),
        up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
    )

def create_scheduler():
    """Create the DDPM scheduler."""
    return DDPMScheduler(
        num_train_timesteps=DEFAULT_CONFIG['num_train_timesteps'],
        beta_start=DEFAULT_CONFIG['beta_start'],
        beta_end=DEFAULT_CONFIG['beta_end']
    )

# =============================================================================
# DATA LOADING
# =============================================================================

def load_butterfly_dataset():
    """Load and preprocess the butterfly dataset."""
    if not DATASETS_AVAILABLE:
        raise RuntimeError(
            "The 'datasets' library is not available or has import errors.\n"
            "Please run this script on Google Colab or fix the local environment.\n"
            "To fix locally, try: pip install --upgrade datasets urllib3 botocore"
        )
    
    print("\n[DATA] Loading Smithsonian butterflies dataset...")
    dataset = load_dataset("huggan/smithsonian_butterflies_subset", split="train")
    
    image_size = DEFAULT_CONFIG['image_size']
    preprocess = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    
    def transform(examples):
        examples = [preprocess(image) for image in examples["image"]]
        return {"images": examples}
    
    dataset.set_transform(transform)
    
    train_dataloader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=DEFAULT_CONFIG['batch_size'], 
        shuffle=True
    )
    
    print(f"[DATA] Loaded {len(dataset)} images, {len(train_dataloader)} batches")
    return train_dataloader

# =============================================================================
# TRAINING
# =============================================================================

def train_model(model, scheduler, train_dataloader, num_epochs, save_path, device='cpu'):
    """Train the model for the given number of epochs and save its final weights.

    Returns the per-batch losses and the per-epoch mean losses.
    """
    model = model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=DEFAULT_CONFIG['learning_rate'])
    
    training_losses = []
    epoch_losses = []
    
    print(f"\n[TRAINING] Starting training for {num_epochs} epoch(s)...")
    print(f"[TRAINING] Device: {device}")
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        batch_count = 0
        
        progress_bar = tqdm(
            train_dataloader, 
            desc=f"Epoch {epoch + 1}/{num_epochs}",
            leave=True
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            clean_images = batch["images"].to(device)
            noise = torch.randn(clean_images.shape, device=device)
            
            timesteps = torch.randint(
                0,
                scheduler.config.num_train_timesteps,
                (clean_images.shape[0],),
                device=device
            ).long()
            
            noisy_images = scheduler.add_noise(clean_images, noise, timesteps)
            noise_pred = model(noisy_images, timesteps, return_dict=False)[0]
            loss = torch.nn.functional.mse_loss(noise_pred, noise)
            
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            loss_val = loss.item()
            training_losses.append(loss_val)
            epoch_loss += loss_val
            batch_count += 1
            
            progress_bar.set_postfix({'loss': f'{loss_val:.4f}'})
        
        avg_epoch_loss = epoch_loss / batch_count
        epoch_losses.append(avg_epoch_loss)
        print(f"[TRAINING] Epoch {epoch + 1} complete. Average loss: {avg_epoch_loss:.4f}")
    
    # Save final model
    print(f"\n[TRAINING] Saving model to {save_path}")
    torch.save(model.state_dict(), save_path)
    
    return model, training_losses, epoch_losses

# =============================================================================
# IMAGE GENERATION - GA7E Style
# =============================================================================

def generate_images_ga7e(model, scheduler, save_path, device='cpu'):
    """Generate images using DDPMPipeline (GA7E style)."""
    print("\n[GA7E] Generating images using DDPMPipeline...")
    
    model = model.to(device)
    model.eval()
    
    pipeline = DDPMPipeline(unet=model, scheduler=scheduler)
    pipeline = pipeline.to(device)
    
    with torch.inference_mode():
        images = pipeline(batch_size=DEFAULT_CONFIG['num_generated_images']).images
    
    # Create figure
    fig, axes = plt.subplots(1, len(images), figsize=(4 * len(images), 4))
    if len(images) == 1:
        axes = [axes]
    
    for ax, img in zip(axes, images):
        ax.imshow(img)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"[GA7E] Saved generated images to {save_path}")
    
    # Compute image statistics
    stats = compute_image_statistics(images)
    return images, stats

# =============================================================================
# IMAGE GENERATION - GA7G Style
# =============================================================================

def generate_images_ga7g(model, scheduler, save_dir, device='cpu'):
    """Generate images with manual denoising loop (GA7G style)."""
    print("\n[GA7G] Generating images with manual denoising loop...")
    
    model = model.to(device)
    model.eval()
    
    output_log = []
    output_log.append("# GA7G Generation Output\n")
    output_log.append(f"Generated at: {datetime.now().isoformat()}\n\n")
    
    # Random starting point
    sample = torch.randn(
        DEFAULT_CONFIG['num_generated_images'], 
        3, 
        DEFAULT_CONFIG['image_size'], 
        DEFAULT_CONFIG['image_size'],
        device=device
    )
    
    scheduler.set_timesteps(DEFAULT_CONFIG['num_train_timesteps'])
    
    intermediate_images = []
    timestep_values = []
    
    for t in tqdm(scheduler.timesteps, desc="Denoising"):
        with torch.inference_mode():
            noise_pred = model(sample, t)["sample"]
        
        sample = scheduler.step(noise_pred, t, sample).prev_sample
        
        if t % DEFAULT_CONFIG['denoising_vis_interval'] == 0:
            timestep_val = t.item()
            timestep_values.append(timestep_val)
            
            # Save intermediate image
            img_tensor = sample.clip(-1, 1) * 0.5 + 0.5
            intermediate_images.append(img_tensor.cpu())
            
            output_log.append(f"Timestep: {timestep_val}\n")
            
            # Save intermediate visualization
            fig, axes = plt.subplots(1, DEFAULT_CONFIG['num_generated_images'], 
                                    figsize=(4 * DEFAULT_CONFIG['num_generated_images'], 4))
            if DEFAULT_CONFIG['num_generated_images'] == 1:
                axes = [axes]
            
            for ax, img in zip(axes, img_tensor.cpu()):
                ax.imshow(img.permute(1, 2, 0).numpy())
                ax.axis('off')
            
            plt.suptitle(f'Timestep: {timestep_val}')
            plt.tight_layout()
            plt.savefig(save_dir / f'GA7G_step_{timestep_val}.png', dpi=150, bbox_inches='tight')
            plt.close()
    
    # Save final images
    final_img = sample.clip(-1, 1) * 0.5 + 0.5
    fig, axes = plt.subplots(1, DEFAULT_CONFIG['num_generated_images'], 
                            figsize=(4 * DEFAULT_CONFIG['num_generated_images'], 4))
    if DEFAULT_CONFIG['num_generated_images'] == 1:
        axes = [axes]
    
    for ax, img in zip(axes, final_img.cpu()):
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.axis('off')
    
    plt.suptitle('Final Generated Images')
    plt.tight_layout()
    plt.savefig(save_dir / 'GA7G_final.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save output log
    with open(save_dir / 'GA7G_output.md', 'w') as f:
        f.write('\n'.join(output_log))
    
    print(f"[GA7G] Saved outputs to {save_dir}")
    
    # Convert to PIL images for stats
    final_images = [
        Image.fromarray(np.round(img.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        for img in final_img.cpu()
    ]
    
    stats = compute_image_statistics(final_images)
    stats['num_denoising_steps'] = len(timestep_values)
    
    return final_images, intermediate_images, stats

# =============================================================================
# IMAGE GENERATION - GA7H Style
# =============================================================================

def generate_images_ga7h(model, scheduler, save_dir, device='cpu'):
    """Generate images with detailed noise/denoise plots (GA7H style)."""
    print("\n[GA7H] Generating images with noise/denoise visualization...")
    
    model = model.to(device)
    model.eval()
    
    output_log = []
    output_log.append("# GA7H Generation Output\n")
    output_log.append(f"Generated at: {datetime.now().isoformat()}\n\n")
    
    # Random starting point
    image = torch.randn(
        DEFAULT_CONFIG['num_generated_images'], 
        3, 
        DEFAULT_CONFIG['image_size'], 
        DEFAULT_CONFIG['image_size'],
        device=device
    )
    
    scheduler.set_timesteps(DEFAULT_CONFIG['num_train_timesteps'])
    
    intermediate_data = []
    
    for i, t in enumerate(tqdm(scheduler.timesteps, desc="Denoising")):
        with torch.inference_mode():
            noise_pred = model(image, t)["sample"]
        
        scheduler_output = scheduler.step(noise_pred, t, image)
        image = scheduler_output.prev_sample
        
        if i % DEFAULT_CONFIG['denoising_vis_interval'] == 0 or i == len(scheduler.timesteps) - 1:
            output_log.append(f"Step: {i}, Timestep: {t.item()}\n")
            
            # Save the scheduler output data
            intermediate_data.append({
                'step': i,
                'timestep': t.item(),
                'prev_sample': scheduler_output.prev_sample.cpu(),
                'pred_original_sample': getattr(scheduler_output, 'pred_original_sample', None),
            })
            
            # Create visualization
            fig, axes = plt.subplots(2, DEFAULT_CONFIG['num_generated_images'], 
                                    figsize=(4 * DEFAULT_CONFIG['num_generated_images'], 8))
            
            # Current sample (top row)
            for j in range(DEFAULT_CONFIG['num_generated_images']):
                img = scheduler_output.prev_sample[j].cpu().clip(-1, 1) * 0.5 + 0.5
                axes[0, j].imshow(img.permute(1, 2, 0).numpy())
                axes[0, j].set_title(f'Sample {j+1}')
                axes[0, j].axis('off')
            
            # Predicted original (bottom row) if available
            if hasattr(scheduler_output, 'pred_original_sample') and scheduler_output.pred_original_sample is not None:
                for j in range(DEFAULT_CONFIG['num_generated_images']):
                    pred = scheduler_output.pred_original_sample[j].cpu().clip(-1, 1) * 0.5 + 0.5
                    axes[1, j].imshow(pred.permute(1, 2, 0).numpy())
                    axes[1, j].set_title(f'Pred Original {j+1}')
                    axes[1, j].axis('off')
            else:
                for j in range(DEFAULT_CONFIG['num_generated_images']):
                    axes[1, j].text(0.5, 0.5, 'N/A', ha='center', va='center', transform=axes[1, j].transAxes)
                    axes[1, j].axis('off')
            
            plt.suptitle(f'Step {i} (Timestep {t.item()})')
            plt.tight_layout()
            plt.savefig(save_dir / f'GA7H_step_{i}.png', dpi=150, bbox_inches='tight')
            plt.close()
    
    # Save final image
    final_img = image.clip(-1, 1) * 0.5 + 0.5
    fig, axes = plt.subplots(1, DEFAULT_CONFIG['num_generated_images'], 
                            figsize=(4 * DEFAULT_CONFIG['num_generated_images'], 4))
    if DEFAULT_CONFIG['num_generated_images'] == 1:
        axes = [axes]
    
    for ax, img in zip(axes, final_img.cpu()):
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.axis('off')
    
    plt.suptitle('Final Generated Images')
    plt.tight_layout()
    plt.savefig(save_dir / 'GA7H_final.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save output log
    with open(save_dir / 'GA7H_output.md', 'w') as f:
        f.write('\n'.join(output_log))
    
    print(f"[GA7H] Saved outputs to {save_dir}")
    
    # Convert to PIL images for stats
    final_images = [
        Image.fromarray(np.round(img.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        for img in final_img.cpu()
    ]
    
    stats = compute_image_statistics(final_images)
    stats['num_visualization_steps'] = len(intermediate_data)
    
    return final_images, intermediate_data, stats

# =============================================================================
# IMAGE QUALITY METRICS
# =============================================================================

def compute_image_statistics(images):
    """Compute various statistics for generated images."""
    stats = {
        'mean_brightness': [],
        'std_brightness': [],
        'mean_r': [], 'mean_g': [], 'mean_b': [],
        'std_r': [], 'std_g': [], 'std_b': [],
        'dynamic_range': [],
        'edge_density': [],
    }
    
    for img in images:
        if isinstance(img, Image.Image):
            img_array = np.array(img) / 255.0
        else:
            img_array = np.array(img)
        
        # Brightness (grayscale conversion)
        if len(img_array.shape) == 3:
            gray = 0.299 * img_array[:,:,0] + 0.587 * img_array[:,:,1] + 0.114 * img_array[:,:,2]
        else:
            gray = img_array
        
        stats['mean_brightness'].append(gray.mean())
        stats['std_brightness'].append(gray.std())
        
        # Color channel statistics
        if len(img_array.shape) == 3:
            stats['mean_r'].append(img_array[:,:,0].mean())
            stats['mean_g'].append(img_array[:,:,1].mean())
            stats['mean_b'].append(img_array[:,:,2].mean())
            stats['std_r'].append(img_array[:,:,0].std())
            stats['std_g'].append(img_array[:,:,1].std())
            stats['std_b'].append(img_array[:,:,2].std())
        
        # Dynamic range
        stats['dynamic_range'].append(gray.max() - gray.min())
        
        # Edge density (simple Sobel-like approximation)
        sobel_x = np.abs(np.diff(gray, axis=1))
        sobel_y = np.abs(np.diff(gray, axis=0))
        edge_density = (sobel_x.mean() + sobel_y.mean()) / 2
        stats['edge_density'].append(edge_density)
    
    # Compute averages
    avg_stats = {}
    for key, values in stats.items():
        if values:
            avg_stats[f'avg_{key}'] = np.mean(values)
            avg_stats[f'std_{key}'] = np.std(values)
    
    return avg_stats

# =============================================================================
# RESULTS FILES
# =============================================================================

def to_builtin(value):
    """Convert NumPy scalars and arrays to plain Python values for JSON."""
    if isinstance(value, dict):
        return {k: to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value

def save_results_files(run_dir, all_results, timing_data, metadata):
    """Write all_results.json, summary_metrics.csv, and timing_data.csv in the notebook's layout.

    all_results.json also keeps the per-batch training losses of every run.
    """
    results_for_json = {}
    summary_rows = []
    for epoch in sorted(all_results):
        data = all_results[epoch]
        results_for_json[str(epoch)] = {
            'total_epochs': data['total_epochs'],
            'epoch_dir': str(data['epoch_dir']),
            'ga7e_stats': data.get('ga7e_stats', {}),
            'ga7g_stats': data.get('ga7g_stats', {}),
            'ga7h_stats': data.get('ga7h_stats', {}),
            'epoch_losses': data.get('epoch_losses', []),
            'training_losses': data.get('training_losses', []),
        }
        row = {'additional_epochs': epoch, 'total_epochs': data['total_epochs']}
        for script in ['ga7e', 'ga7g', 'ga7h']:
            for key, value in data.get(f'{script}_stats', {}).items():
                row[f'{script}_{key}'] = value
        summary_rows.append(row)

    output_json = {'metadata': metadata, 'results': results_for_json, 'timing': timing_data}
    json_path = run_dir / 'all_results.json'
    with open(json_path, 'w') as f:
        json.dump(to_builtin(output_json), f, indent=2)
    pd.DataFrame(to_builtin(summary_rows)).to_csv(run_dir / 'summary_metrics.csv', index=False)
    pd.DataFrame(to_builtin(timing_data)).to_csv(run_dir / 'timing_data.csv', index=False)
    print(f"[RESULTS] Saved all_results.json, summary_metrics.csv, and timing_data.csv to {run_dir}")
    return json_path

def save_printout(output_capture, save_dir, all_results):
    """Save console printout to markdown file with embedded images."""
    print("\n[PRINTOUT] Saving console output...")
    
    printout = []
    printout.append("# kamp_hw7.py Execution Log\n\n")
    printout.append("## Console Output\n\n")
    printout.append("```\n")
    printout.append(output_capture.get_output())
    printout.append("```\n\n")
    
    printout.append("## Generated Images\n\n")
    
    for epoch in sorted(all_results.keys()):
        data = all_results[epoch]
        total_epochs = data['total_epochs']
        epoch_dir = data['epoch_dir']
        
        printout.append(f"### Epoch {total_epochs}\n\n")
        
        # GA7E images
        ga7e_img = epoch_dir / 'GA7E_results' / f'GA7E_{total_epochs}.png'
        if ga7e_img.exists():
            rel_path = ga7e_img.relative_to(save_dir)
            printout.append(f"#### GA7E Generated Images\n")
            printout.append(f"![GA7E Epoch {total_epochs}]({rel_path})\n\n")
        
        # GA7G final
        ga7g_img = epoch_dir / 'GA7G_results' / 'GA7G_final.png'
        if ga7g_img.exists():
            rel_path = ga7g_img.relative_to(save_dir)
            printout.append(f"#### GA7G Final Images\n")
            printout.append(f"![GA7G Epoch {total_epochs}]({rel_path})\n\n")
        
        # GA7H final
        ga7h_img = epoch_dir / 'GA7H_results' / 'GA7H_final.png'
        if ga7h_img.exists():
            rel_path = ga7h_img.relative_to(save_dir)
            printout.append(f"#### GA7H Final Images\n")
            printout.append(f"![GA7H Epoch {total_epochs}]({rel_path})\n\n")
    
    with open(save_dir / 'PRINTOUT.md', 'w') as f:
        f.write(''.join(printout))
    
    print(f"[PRINTOUT] Saved to {save_dir / 'PRINTOUT.md'}")

# =============================================================================
# PROGRESS FILE
# =============================================================================

def save_progress_checkpoint(checkpoint_path, all_results, current_epoch, status):
    """Write the results so far after each run, so a stopped run leaves its numbers behind."""
    checkpoint = {
        'all_results': {k: {
            'total_epochs': v['total_epochs'],
            'epoch_dir': str(v['epoch_dir']),
            'ga7e_stats': v.get('ga7e_stats', {}),
            'ga7g_stats': v.get('ga7g_stats', {}),
            'ga7h_stats': v.get('ga7h_stats', {}),
            'epoch_losses': v.get('epoch_losses', []),
            'training_losses': v.get('training_losses', []),
        } for k, v in all_results.items()},
        'current_epoch': current_epoch,
        'status': status,
        'timestamp': datetime.now().isoformat(),
    }
    
    with open(checkpoint_path, 'w') as f:
        json.dump(to_builtin(checkpoint), f, indent=2)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def set_seed(seed):
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Diffusion Model Training and Analysis')
    parser.add_argument('--epochs', type=str, default=None,
                       help='Comma-separated list of epoch counts')
    parser.add_argument('--test', action='store_true',
                       help='Run in test mode with reduced epochs')
    parser.add_argument('--seed', type=int, default=None,
                       help='Seed for Python, NumPy, and PyTorch (default: none)')
    args = parser.parse_args()
    pipeline_start = time.time()
    
    # Initialize output capture
    output_capture = OutputCapture()
    output_capture.start()
    
    # Print header
    print(HEADER)
    
    # Determine epochs to use
    if args.test:
        epochs = [1, 2]
        print("[CONFIG] Running in TEST mode with epochs:", epochs)
    elif args.epochs:
        epochs = [int(e.strip()) for e in args.epochs.split(',')]
        print("[CONFIG] Using custom epochs:", epochs)
    else:
        epochs = DEFAULT_CONFIG['epochs']
        print("[CONFIG] Using default epochs:", epochs)
    print(f"[CONFIG] {len(epochs)} runs, {sum(epochs)} training epochs; each run saves one model of about 253 MB")
    
    if args.seed is not None:
        set_seed(args.seed)
        print(f"[CONFIG] Seed: {args.seed}")
    else:
        print("[CONFIG] No seed set")
    
    # Setup
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print(f"\n[SETUP] Timestamp: {timestamp}")
    
    # Determine device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[SETUP] Using device: {device}")
    
    # Create directories
    print("\n[SETUP] Creating directory structure...")
    run_dir, epoch_dirs = setup_directories(timestamp, epochs, DEFAULT_CONFIG['base_epoch'])
    print(f"[SETUP] Output directory: {run_dir}")
    
    # Get pretrained model path
    try:
        pretrained_path = get_pretrained_model_path()
        print(f"[SETUP] Pretrained model: {pretrained_path}")
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print("[ERROR] Please ensure GA7Fepoch50.pt is available")
        output_capture.stop()
        return
    
    # Load dataset
    try:
        train_dataloader = load_butterfly_dataset()
    except Exception as e:
        print(f"[ERROR] Failed to load dataset: {e}")
        output_capture.stop()
        return
    
    # Create scheduler
    scheduler = create_scheduler()
    
    # Progress file path
    checkpoint_path = run_dir / 'progress_checkpoint.json'
    
    # Store all results
    all_results = {}
    timing_data = []
    
    # Process each epoch count
    print("\n" + "="*70)
    print("STARTING TRAINING AND EVALUATION PIPELINE")
    print("="*70)
    
    for epoch_idx, epoch in enumerate(epochs):
        total_epochs = DEFAULT_CONFIG['base_epoch'] + epoch
        epoch_dir = epoch_dirs[epoch]
        
        print(f"\n{'='*70}")
        print(f"PROCESSING: {epoch} additional epoch(s) -> Total {total_epochs} epochs")
        print(f"Progress: {epoch_idx + 1}/{len(epochs)}")
        print(f"{'='*70}")
        model_start = time.time()
        
        # Initialize result storage
        all_results[epoch] = {
            'total_epochs': total_epochs,
            'epoch_dir': epoch_dir,
        }
        
        # Create fresh model and load pretrained weights
        print("\n[MODEL] Loading pretrained model...")
        model = create_model()
        model.load_state_dict(torch.load(pretrained_path, weights_only=True, map_location=device))
        
        # Train for additional epochs
        model_save_path = epoch_dir / f'GA7Fepoch{total_epochs}.pt'
        train_start = time.time()
        model, training_losses, epoch_losses = train_model(
            model, scheduler, train_dataloader, epoch, model_save_path, device
        )
        train_time = time.time() - train_start
        
        all_results[epoch]['training_losses'] = training_losses
        all_results[epoch]['epoch_losses'] = epoch_losses
        
        # Generate images using GA7E style
        start = time.time()
        ga7e_save_path = epoch_dir / 'GA7E_results' / f'GA7E_{total_epochs}.png'
        _, ga7e_stats = generate_images_ga7e(model, scheduler, ga7e_save_path, device)
        ga7e_time = time.time() - start
        all_results[epoch]['ga7e_stats'] = ga7e_stats
        
        # Generate images using GA7G style
        start = time.time()
        ga7g_save_dir = epoch_dir / 'GA7G_results'
        _, _, ga7g_stats = generate_images_ga7g(model, scheduler, ga7g_save_dir, device)
        ga7g_time = time.time() - start
        all_results[epoch]['ga7g_stats'] = ga7g_stats
        
        # Generate images using GA7H style
        start = time.time()
        ga7h_save_dir = epoch_dir / 'GA7H_results'
        _, _, ga7h_stats = generate_images_ga7h(model, scheduler, ga7h_save_dir, device)
        ga7h_time = time.time() - start
        all_results[epoch]['ga7h_stats'] = ga7h_stats
        
        timing_data.append({
            'additional_epochs': epoch,
            'total_epochs': total_epochs,
            'train_time_sec': train_time,
            'ga7e_time_sec': ga7e_time,
            'ga7g_time_sec': ga7g_time,
            'ga7h_time_sec': ga7h_time,
            'total_time_sec': time.time() - model_start,
        })
        
        # Save progress after each run
        save_progress_checkpoint(checkpoint_path, all_results, epoch, 'completed')
        
        print(f"\n[COMPLETE] Finished processing epoch {epoch}")
        print(f"  Training: {train_time:.1f}s, GA7E: {ga7e_time:.1f}s, GA7G: {ga7g_time:.1f}s, GA7H: {ga7h_time:.1f}s")
        
        # Clean up to free memory
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()
    
    # Results files and summary computed from them
    print("\n" + "="*70)
    print("WRITING RESULTS")
    print("="*70)
    metadata = {
        'timestamp': timestamp,
        'device': device,
        'gpu_name': torch.cuda.get_device_name(0) if device == 'cuda' else 'N/A',
        'config': {**DEFAULT_CONFIG, 'epochs': epochs},
        'seed': args.seed,
        'torch_version': torch.__version__,
        'total_execution_time_sec': time.time() - pipeline_start,
    }
    json_path = save_results_files(run_dir, all_results, timing_data, metadata)
    summarize(json_path)
    print("[RESULTS] Saved loss_by_run.csv, loss_by_run.png, and results_summary.md")
    
    # Stop capturing and save printout
    output_capture.stop()
    save_printout(output_capture, run_dir, all_results)
    
    print("\n" + "="*70)
    print("EXECUTION COMPLETE")
    print("="*70)
    print(f"\nAll outputs saved to: {run_dir}")
    print("\nKey files:")
    print("  - all_results.json, summary_metrics.csv, timing_data.csv")
    print("  - results_summary.md, loss_by_run.csv, loss_by_run.png")
    print("  - PRINTOUT.md")

if __name__ == '__main__':
    main()
