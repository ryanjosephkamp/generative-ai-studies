# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 9 – Denoising and Classifier-Free Guidance with Stable Diffusion
# Date: February 26, 2026
# config.py

"""
Shared constants, author information, default parameters, and utility functions
for the HW9 Stable Diffusion denoising and classifier-free guidance experiment.
"""

import numpy as np

# ============================================================================
# Author & Course Information
# ============================================================================

AUTHOR_INFO = {
    "name": "Ryan Kamp",
    "affiliation": "Department of Computer Science, University of Cincinnati",
    "location": "Cincinnati, OH, USA",
    "github": "https://github.com/ryanjosephkamp",
}

COURSE_INFO = {
    "course": "CS6078 Generative AI",
    "assignment": "Assignment 9 – Denoising and Classifier-Free Guidance with Stable Diffusion",
    "date": "February 26, 2026",
}

# ============================================================================
# Model & Generation Defaults
# ============================================================================

DEFAULT_PARAMS = {
    "model_id": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "prompt": "Acrylic palette knife painting of a flower",
    "height": 512,
    "width": 512,
    "seed": 42,
}

# ============================================================================
# Experiment Presets
# ============================================================================

MINIMAL_PRESET = {
    "min_steps": 0,
    "max_steps": 30,
    "step_inc": 30,
    "min_guidance": 0.0,
    "max_guidance": 7.5,
    "guidance_inc": 7.5,
}

FULL_PRESET = {
    "min_steps": 0,
    "max_steps": 30,
    "step_inc": 1,
    "min_guidance": 0.0,
    "max_guidance": 30.0,
    "guidance_inc": 1.0,
}

# ============================================================================
# Helper Functions
# ============================================================================


def get_script_header(script_name: str) -> str:
    """Return the standard script comment header."""
    return (
        f"# Author: {AUTHOR_INFO['name']}\n"
        f"# Affiliation: {AUTHOR_INFO['affiliation']}\n"
        f"# Location: {AUTHOR_INFO['location']}\n"
        f"# GitHub: {AUTHOR_INFO['github']}\n"
        f"# Course: {COURSE_INFO['course']}\n"
        f"# Assignment: {COURSE_INFO['assignment']}\n"
        f"# Date: {COURSE_INFO['date']}\n"
        f"# {script_name}.py\n"
    )


def get_console_banner(script_name: str) -> str:
    """Return the standard console printout banner."""
    sep = "=" * 70
    return (
        f"{sep}\n"
        f"Author: {AUTHOR_INFO['name']}\n"
        f"Affiliation: {AUTHOR_INFO['affiliation']}\n"
        f"Location: {AUTHOR_INFO['location']}\n"
        f"GitHub: {AUTHOR_INFO['github']}\n"
        f"Course: {COURSE_INFO['course']}\n"
        f"Assignment: {COURSE_INFO['assignment']}\n"
        f"Date: {COURSE_INFO['date']}\n"
        f"{script_name}.py Printout\n"
        f"{sep}"
    )


def generate_param_grid(
    min_steps: int,
    max_steps: int,
    step_inc: int,
    min_guidance: float,
    max_guidance: float,
    guidance_inc: float,
) -> list:
    """
    Generate a list of (num_inference_steps, guidance_scale) tuples
    covering the specified parameter ranges.

    Returns:
        List of (int, float) tuples.
    """
    # Build steps range — ensure endpoints are included
    if step_inc <= 0:
        steps_values = [min_steps]
    else:
        steps_values = list(range(min_steps, max_steps + 1, step_inc))
        if max_steps not in steps_values:
            steps_values.append(max_steps)

    # Build guidance range — use numpy for float precision
    if guidance_inc <= 0:
        guidance_values = [min_guidance]
    else:
        guidance_values = list(np.arange(min_guidance, max_guidance + guidance_inc / 2, guidance_inc))
        # Ensure max endpoint is included (float precision guard)
        guidance_values = [round(g, 4) for g in guidance_values]
        if round(max_guidance, 4) not in guidance_values:
            guidance_values.append(round(max_guidance, 4))

    # Build full grid
    grid = []
    for s in steps_values:
        for g in guidance_values:
            grid.append((int(s), float(g)))

    return grid


def get_preset(preset_name: str) -> dict:
    """Return preset parameters by name."""
    presets = {
        "minimal": MINIMAL_PRESET,
        "full": FULL_PRESET,
    }
    return presets.get(preset_name, MINIMAL_PRESET)
