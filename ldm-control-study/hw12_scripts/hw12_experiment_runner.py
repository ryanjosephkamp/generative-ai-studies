"""
HW12 Experiment Runner — Pipeline-specific generation functions.
Each function wraps a specific diffusion pipeline with standardized
parameter handling, seed control, and timing.
"""

import torch
from pathlib import Path
from hw12_data_utils import timer, save_image, append_csv_row, now_iso


def make_generator(seed, device="cuda"):
    """Create a seeded torch.Generator for reproducibility."""
    return torch.Generator(device=device).manual_seed(seed)


# --- GA17A: Img2Img (SDXL Refiner) ---
def run_ga17a(pipeline, prompt, init_image, strength, seed,
              save_dir, csv_path, sub_experiment="", extra_meta=None):
    """Run a single GA17A-style img2img generation."""
    generator = make_generator(seed)
    with timer(f"GA17A s={strength} seed={seed}") as t:
        result = pipeline(
            prompt=prompt,
            image=init_image,
            strength=strength,
            generator=generator,
        ).images[0]

    # Save image
    img_name = f"ga17a_{sub_experiment}_strength_{strength:.2f}_seed{seed}.png"
    img_path = save_image(result, save_dir / img_name, label=img_name)

    # Log to CSV
    row = [
        extra_meta.get("experiment", "exp2") if extra_meta else "exp2",
        sub_experiment, "GA17A", seed, prompt,
        extra_meta.get("prompt_type", "default") if extra_meta else "default",
        extra_meta.get("input_image", "toy_astronauts") if extra_meta else "toy_astronauts",
        strength, "", "",  # guidance_scale, num_inference_steps (pipeline defaults)
        str(img_path.relative_to(img_path.parent.parent)),
        t["elapsed_sec"], now_iso()
    ]
    append_csv_row(csv_path, row)
    return result


# --- GA17B: Inpainting (SDXL Base) ---
def run_ga17b(pipeline, prompt, init_image, mask_image, strength,
              num_inference_steps, seed, save_dir, csv_path,
              sub_experiment="", extra_meta=None):
    """Run a single GA17B-style inpainting generation."""
    generator = make_generator(seed)
    effective_steps = round(strength * num_inference_steps)

    with timer(f"GA17B s={strength} n={num_inference_steps} seed={seed}") as t:
        result = pipeline(
            prompt=prompt,
            image=init_image,
            mask_image=mask_image,
            num_inference_steps=num_inference_steps,
            strength=strength,
            width=init_image.size[0],
            height=init_image.size[1],  # corrected from script's "heigth" typo
            generator=generator,
        ).images[0]

    img_name = f"ga17b_{sub_experiment}_s{strength:.2f}_n{num_inference_steps}_seed{seed}.png"
    img_path = save_image(result, save_dir / img_name, label=img_name)

    row = [
        extra_meta.get("experiment", "exp3") if extra_meta else "exp3",
        sub_experiment, "GA17B", seed, prompt,
        extra_meta.get("prompt_type", "default") if extra_meta else "default",
        strength, num_inference_steps, effective_steps, "",
        str(img_path.relative_to(img_path.parent.parent)),
        t["elapsed_sec"], now_iso()
    ]
    append_csv_row(csv_path, row)
    return result


# --- GA17C: Compel Prompt Weighting (SDXL Base) ---
def run_ga17c(pipeline, compel, prompt_raw, seed, num_inference_steps,
              save_dir, csv_path, sub_experiment="", extra_meta=None):
    """Run a single GA17C-style Compel generation."""
    generator = make_generator(seed)
    conditioning, pooled = compel(prompt_raw)

    with timer(f"GA17C prompt='{prompt_raw[:40]}...' seed={seed}") as t:
        result = pipeline(
            prompt_embeds=conditioning,
            pooled_prompt_embeds=pooled,
            num_inference_steps=num_inference_steps,
            generator=generator,
        ).images[0]

    img_name = f"ga17c_{sub_experiment}_seed{seed}.png"
    img_path = save_image(result, save_dir / img_name, label=img_name)

    row = [
        extra_meta.get("experiment", "exp4") if extra_meta else "exp4",
        sub_experiment, "GA17C", seed, prompt_raw,
        extra_meta.get("content_prompt", ""),
        extra_meta.get("style_prompt", ""),
        extra_meta.get("weight_content", ""),
        extra_meta.get("weight_style", ""),
        extra_meta.get("token_emphasis", ""),
        extra_meta.get("approx_scale", ""),
        num_inference_steps,
        str(img_path.relative_to(img_path.parent.parent)),
        t["elapsed_sec"], now_iso()
    ]
    append_csv_row(csv_path, row)
    return result


# --- GA17D: SEGA (SD v1.4) ---
def run_ga17d(pipeline, prompt, negative_prompt, editing_prompt,
              edit_guidance_scale, edit_warmup_steps, edit_threshold,
              edit_momentum_scale, edit_mom_beta, reverse_editing_direction,
              seed, num_inference_steps, save_dir, csv_path,
              sub_experiment="", extra_meta=None):
    """Run a single GA17D-style SEGA generation."""
    generator = make_generator(seed, device="cpu")  # SD v1.4 may need CPU generator

    kwargs = dict(
        prompt=prompt,
        negative_prompt=negative_prompt,
        generator=generator,
        num_inference_steps=num_inference_steps,
    )
    # Only add editing parameters if editing_prompt is provided
    if editing_prompt:
        kwargs.update(dict(
            editing_prompt=editing_prompt,
            edit_guidance_scale=edit_guidance_scale,
            edit_warmup_steps=edit_warmup_steps,
            edit_threshold=edit_threshold,
            edit_momentum_scale=edit_momentum_scale,
            edit_mom_beta=edit_mom_beta,
            reverse_editing_direction=reverse_editing_direction,
        ))

    with timer(f"GA17D edit='{editing_prompt}' seed={seed}") as t:
        result = pipeline(**kwargs).images[0]

    edit_str = str(editing_prompt) if editing_prompt else "none"
    img_name = f"ga17d_{sub_experiment}_seed{seed}.png"
    img_path = save_image(result, save_dir / img_name, label=img_name)

    row = [
        extra_meta.get("experiment", "exp5") if extra_meta else "exp5",
        sub_experiment, "GA17D", seed, prompt, edit_str,
        str(edit_guidance_scale), str(edit_warmup_steps), str(edit_threshold),
        edit_momentum_scale, edit_mom_beta, str(reverse_editing_direction),
        num_inference_steps,
        str(img_path.relative_to(img_path.parent.parent)),
        t["elapsed_sec"], now_iso()
    ]
    append_csv_row(csv_path, row)
    return result


# --- GA17E: LEDITS++ (SD v1.5) ---
def run_ga17e(pipeline, input_image, editing_prompt, reverse_editing_direction,
              edit_guidance_scale, edit_threshold, num_inversion_steps, skip,
              seed, save_dir, csv_path, sub_experiment="", extra_meta=None,
              apply_edit=True):
    """Run a single GA17E-style LEDITS++ inversion + editing."""
    # Step 1: Inversion
    with timer(f"GA17E inversion skip={skip} steps={num_inversion_steps}") as t_inv:
        pipeline.invert(
            image=input_image,
            num_inversion_steps=num_inversion_steps,
            skip=skip,
        )

    # Step 2: Editing (or reconstruction-only)
    with timer(f"GA17E editing prompt='{editing_prompt}'") as t_edit:
        if apply_edit:
            result = pipeline(
                editing_prompt=editing_prompt,
                reverse_editing_direction=reverse_editing_direction,
                edit_guidance_scale=edit_guidance_scale,
                edit_threshold=edit_threshold,
            ).images[0]
        else:
            # Reconstruction only — denoise without editing
            result = pipeline(
                editing_prompt=[],
                edit_guidance_scale=[],
                edit_threshold=[],
            ).images[0]

    total_time = t_inv["elapsed_sec"] + t_edit["elapsed_sec"]
    img_name = f"ga17e_{sub_experiment}_skip{skip:.2f}_seed{seed}.png"
    img_path = save_image(result, save_dir / img_name, label=img_name)

    row = [
        extra_meta.get("experiment", "exp6") if extra_meta else "exp6",
        sub_experiment, "GA17E", seed, "man_in_glasses",
        str(editing_prompt), str(reverse_editing_direction),
        skip, num_inversion_steps, str(edit_guidance_scale), str(edit_threshold),
        str(img_path.relative_to(img_path.parent.parent)),
        t_inv["elapsed_sec"], t_edit["elapsed_sec"], total_time, now_iso()
    ]
    append_csv_row(csv_path, row)
    return result
