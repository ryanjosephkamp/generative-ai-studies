# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 9 – Denoising and Classifier-Free Guidance with Stable Diffusion
# Date: February 26, 2026
# sd_experiment.py

"""
Core experiment runner for the Stable Diffusion denoising and classifier-free
guidance parametric study. Implements the manual SD pipeline (as in GA11C.py)
with configurable num_inference_steps and guidance_scale, and captures
intermediate latent images at first, middle, and last denoising steps.
"""

import os
import time
import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from utils import save_image, save_image_pil, print_section_header, print_subsection_header, format_time


# ============================================================================
# Pipeline Loading
# ============================================================================

def load_pipeline(model_id: str, device=None):
    """
    Load the Stable Diffusion v1.5 pipeline.

    Args:
        model_id: HuggingFace model identifier.
        device: Target device ('cuda' or 'cpu'). Auto-detected if None.

    Returns:
        (pipe, device_str): The loaded pipeline and the device string.
    """
    from diffusers import StableDiffusionPipeline

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"  Loading Stable Diffusion pipeline: {model_id}")
    print(f"  Target device: {device}")

    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe = pipe.to(device)

    # Disable safety checker to avoid filtering experimental outputs
    pipe.safety_checker = None
    pipe.requires_safety_checker = False

    print(f"  Pipeline loaded successfully (dtype={dtype})")
    return pipe, device


# ============================================================================
# Text Embedding Preparation
# ============================================================================

def prepare_text_embeddings(pipe, prompt: str, device: str):
    """
    Tokenize and encode the prompt and unconditional (empty) string through
    the CLIP text encoder, then concatenate for classifier-free guidance.

    Args:
        pipe: Loaded StableDiffusionPipeline.
        prompt: The text prompt (string).
        device: Device string.

    Returns:
        text_embeddings: Concatenated [unconditional, conditional] embeddings.
    """
    # Wrap prompt in list if needed
    prompt_list = [prompt] if isinstance(prompt, str) else prompt

    text_input = pipe.tokenizer(
        prompt_list, padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        return_tensors="pt"
    )
    uncond_input = pipe.tokenizer(
        [""], padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        return_tensors="pt"
    )

    with torch.inference_mode():
        text_embeddings = pipe.text_encoder(text_input.input_ids.to(device))[0]
        uncond_embeddings = pipe.text_encoder(uncond_input.input_ids.to(device))[0]

    # Concatenate: [unconditional, conditional]
    text_embeddings = torch.cat([uncond_embeddings, text_embeddings])
    return text_embeddings


# ============================================================================
# Base Latent Generation
# ============================================================================

def generate_base_latent(pipe, height: int, width: int, seed: int, device: str):
    """
    Generate the base random latent noise tensor with a fixed seed.
    This same tensor is reused across all parameter combinations.

    Args:
        pipe: Loaded pipeline (to get in_channels config).
        height: Image height in pixels.
        width: Image width in pixels.
        seed: Random seed for reproducibility.
        device: Device string.

    Returns:
        base_latent: Unscaled latent noise tensor.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latent_shape = (1, pipe.unet.config.in_channels, height // 8, width // 8)
    base_latent = torch.randn(latent_shape, generator=generator)
    return base_latent


# ============================================================================
# Image Decoding
# ============================================================================

def decode_latents(pipe, latents, device: str):
    """
    Decode latent representations through the VAE to produce a pixel-space image.

    Args:
        pipe: Loaded pipeline.
        latents: Latent tensor to decode.
        device: Device string.

    Returns:
        image: Decoded image tensor (1, C, H, W) in [0, 1] range.
    """
    scaled_latents = (1 / pipe.vae.config.scaling_factor * latents).to(dtype=pipe.vae.dtype, device=device)
    with torch.inference_mode():
        image = pipe.vae.decode(scaled_latents).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    return image


# ============================================================================
# Single Case Runner
# ============================================================================

def run_single_case(
    pipe,
    text_embeddings,
    base_latent,
    num_steps: int,
    guidance_scale: float,
    save_dir: str,
    height: int,
    width: int,
    device: str,
    verbose: bool = False,
):
    """
    Run the Stable Diffusion denoising loop for a single (num_steps, guidance_scale)
    combination and save intermediate + final images.

    Args:
        pipe: Loaded pipeline.
        text_embeddings: Pre-computed [uncond, cond] embeddings.
        base_latent: Unscaled base noise tensor (same for all cases).
        num_steps: Number of denoising steps.
        guidance_scale: Classifier-free guidance scale.
        save_dir: Directory to save images for this case.
        height: Image height.
        width: Image width.
        device: Device string.
        verbose: Whether to print per-step info.

    Returns:
        metrics: Dict with generation metrics.
    """
    os.makedirs(save_dir, exist_ok=True)
    start_time = time.time()

    # ---- Edge case: 0 steps = pure noise ----
    if num_steps == 0:
        latents = base_latent.clone().to(device)
        image = decode_latents(pipe, latents, device)
        img_tensor = image[0].cpu()

        save_image(img_tensor, os.path.join(save_dir, "final.png"),
                   title=f"Steps=0, Guidance={guidance_scale:.1f}")
        save_image_pil(img_tensor, os.path.join(save_dir, "final_hq.png"))

        # Also save as first/middle/last (all same for 0 steps)
        save_image_pil(img_tensor, os.path.join(save_dir, "step_first.png"))
        save_image_pil(img_tensor, os.path.join(save_dir, "step_middle.png"))
        save_image_pil(img_tensor, os.path.join(save_dir, "step_last.png"))

        elapsed = time.time() - start_time
        metrics = compute_image_metrics(img_tensor, num_steps, guidance_scale, elapsed)
        return metrics

    # ---- Set up scheduler and scale latents ----
    pipe.scheduler.set_timesteps(num_steps, device=device)
    latents = base_latent.clone().to(device, dtype=pipe.unet.dtype) * pipe.scheduler.init_noise_sigma

    # Determine which step indices to save (first, middle, last)
    total_steps = len(pipe.scheduler.timesteps)
    save_indices = sorted(set([0, total_steps // 2, total_steps - 1]))

    # ---- Denoising loop ----
    for i, t in enumerate(pipe.scheduler.timesteps):
        # Duplicate latents for unconditional + conditional
        latent_input = torch.cat([latents] * 2)
        latent_input = pipe.scheduler.scale_model_input(latent_input, t)

        # UNet forward pass — predict noise residuals
        with torch.inference_mode():
            noise_pred = pipe.unet(
                latent_input, t,
                encoder_hidden_states=text_embeddings
            ).sample

        # Split into unconditional and conditional predictions
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)

        # Classifier-free guidance
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

        # Scheduler step — update latents
        latents = pipe.scheduler.step(noise_pred, t, latents).prev_sample

        # Save intermediate image at selected steps
        if i in save_indices:
            image = decode_latents(pipe, latents, device)
            img_tensor = image[0].cpu()

            step_label = {0: "first", total_steps // 2: "middle", total_steps - 1: "last"}
            label = step_label.get(i, f"step_{i}")
            save_image_pil(img_tensor, os.path.join(save_dir, f"step_{label}.png"))

            if verbose:
                print(f"    Saved intermediate at step {i+1}/{total_steps} ({label})")

    # ---- Decode and save final image ----
    final_image = decode_latents(pipe, latents, device)
    final_tensor = final_image[0].cpu()

    save_image(final_tensor, os.path.join(save_dir, "final.png"),
               title=f"Steps={num_steps}, Guidance={guidance_scale:.1f}")
    save_image_pil(final_tensor, os.path.join(save_dir, "final_hq.png"))

    elapsed = time.time() - start_time
    metrics = compute_image_metrics(final_tensor, num_steps, guidance_scale, elapsed)
    return metrics


# ============================================================================
# Image Metrics
# ============================================================================

def compute_image_metrics(
    image_tensor, num_steps: int, guidance_scale: float, elapsed: float
) -> dict:
    """
    Compute descriptive statistics for a generated image.
    Since there is no ground-truth reference image, we compute pixel-level
    statistics that characterize image quality and content.

    Args:
        image_tensor: Image tensor (C, H, W) in [0, 1].
        num_steps: Number of inference steps used.
        guidance_scale: Guidance scale used.
        elapsed: Generation time in seconds.

    Returns:
        Dictionary of metrics.
    """
    img_np = image_tensor.detach().cpu().float().numpy()  # (C, H, W)

    # Per-channel statistics
    mean_pixel = float(np.mean(img_np))
    std_pixel = float(np.std(img_np))

    # Saturation: percentage of color-channel values that are near 0 or near 1 (< 0.02 or > 0.98)
    saturated = np.sum((img_np < 0.02) | (img_np > 0.98))
    total = img_np.size
    saturation_pct = float(saturated / total * 100)

    # Dynamic range: difference between max and min pixel values
    dynamic_range = float(np.max(img_np) - np.min(img_np))

    # Colorfulness (simplified): std across channels
    if img_np.shape[0] == 3:
        channel_means = [np.mean(img_np[c]) for c in range(3)]
        colorfulness = float(np.std(channel_means))
    else:
        colorfulness = 0.0

    # Entropy (simplified via histogram)
    hist, _ = np.histogram(img_np.flatten(), bins=256, range=(0, 1))
    hist = hist / hist.sum()
    hist = hist[hist > 0]
    entropy = float(-np.sum(hist * np.log2(hist)))

    return {
        "num_inference_steps": num_steps,
        "guidance_scale": guidance_scale,
        "mean_pixel": round(mean_pixel, 6),
        "std_pixel": round(std_pixel, 6),
        "saturation_pct": round(saturation_pct, 4),
        "dynamic_range": round(dynamic_range, 6),
        "colorfulness": round(colorfulness, 6),
        "entropy": round(entropy, 4),
        "generation_time_sec": round(elapsed, 3),
    }


# ============================================================================
# Full Experiment Runner
# ============================================================================

def run_experiment(
    pipe,
    param_grid: list,
    prompt: str,
    seed: int,
    height: int,
    width: int,
    exp_dir: str,
    device: str,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Run the full parametric experiment over all (num_steps, guidance_scale)
    combinations in param_grid.

    Args:
        pipe: Loaded StableDiffusionPipeline.
        param_grid: List of (num_steps, guidance_scale) tuples.
        prompt: Text prompt.
        seed: Random seed.
        height: Image height.
        width: Image width.
        exp_dir: Experiment directory path.
        device: Device string.
        verbose: Verbose output per case.

    Returns:
        DataFrame with metrics for all cases.
    """
    print_section_header("Running Stable Diffusion Experiment")
    print(f"  Prompt: \"{prompt}\"")
    print(f"  Seed: {seed}")
    print(f"  Image size: {height}×{width}")
    print(f"  Total cases: {len(param_grid)}")
    print(f"  Device: {device}")
    print()

    # Prepare text embeddings (once for all cases)
    print("  Preparing text embeddings...")
    text_embeddings = prepare_text_embeddings(pipe, prompt, device)
    print("  Text embeddings ready.")
    print()

    # Generate base latent (once for all cases — same noise for fair comparison)
    print(f"  Generating base latent noise (seed={seed})...")
    base_latent = generate_base_latent(pipe, height, width, seed, device)
    print(f"  Base latent shape: {list(base_latent.shape)}")
    print()

    # Run all cases
    images_dir = os.path.join(exp_dir, "images", "individual")
    all_metrics = []
    total_start = time.time()

    pbar = tqdm(param_grid, desc="Experiment Progress", unit="case", ncols=100)
    for num_steps, guidance_scale in pbar:
        pbar.set_postfix_str(f"steps={num_steps}, g={guidance_scale:.1f}")

        # Create per-case directory
        case_dir_name = f"steps_{num_steps:03d}_guidance_{guidance_scale:05.1f}"
        case_dir = os.path.join(images_dir, case_dir_name)

        metrics = run_single_case(
            pipe=pipe,
            text_embeddings=text_embeddings,
            base_latent=base_latent,
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            save_dir=case_dir,
            height=height,
            width=width,
            device=device,
            verbose=verbose,
        )
        all_metrics.append(metrics)

    total_elapsed = time.time() - total_start
    pbar.close()

    # Save metrics to CSV
    df = pd.DataFrame(all_metrics)
    csv_path = os.path.join(exp_dir, "data", "metrics.csv")
    df.to_csv(csv_path, index=False)

    print()
    print_subsection_header("Experiment Complete")
    print(f"  Total cases completed: {len(all_metrics)}")
    print(f"  Total experiment time: {format_time(total_elapsed)}")
    print(f"  Average time per case: {format_time(total_elapsed / max(len(all_metrics), 1))}")
    print(f"  Metrics saved to: {csv_path}")
    print(f"  Images saved to: {images_dir}")
    print()

    # Print summary statistics
    print("  Metrics Summary:")
    print(f"    Mean pixel intensity: {df['mean_pixel'].mean():.4f} ± {df['mean_pixel'].std():.4f}")
    print(f"    Mean saturation %:    {df['saturation_pct'].mean():.2f} ± {df['saturation_pct'].std():.2f}")
    print(f"    Mean entropy:         {df['entropy'].mean():.2f} ± {df['entropy'].std():.2f}")
    print()

    return df
