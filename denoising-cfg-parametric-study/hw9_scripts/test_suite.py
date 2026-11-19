# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 9 – Denoising and Classifier-Free Guidance with Stable Diffusion
# Date: February 26, 2026
# test_suite.py

"""
Pre-flight test suite for validating all HW9 modules before uploading to
Google Colab. Tests configuration, utilities, experiment helpers, analysis,
and report generation using mock/synthetic data (no GPU or SD model required).

Usage:
    python test_suite.py
"""

import os
import sys
import time
import shutil
import tempfile
import traceback
import importlib

import numpy as np
import pandas as pd

# Ensure hw9_scripts is on the path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


# ============================================================================
# Test Infrastructure
# ============================================================================

class TestResults:
    """Accumulates pass/fail counts and details for all tests."""

    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []
        self.details = []

    def record_pass(self, name: str, message: str = ""):
        self.passed += 1
        self.details.append(("PASS", name, message))

    def record_fail(self, name: str, message: str):
        self.failed += 1
        self.errors.append((name, message))
        self.details.append(("FAIL", name, message))

    @property
    def total(self):
        return self.passed + self.failed

    @property
    def all_passed(self):
        return self.failed == 0


results = TestResults()


def run_test(test_name: str, test_fn):
    """Run a single test function and record the result."""
    try:
        test_fn()
        results.record_pass(test_name)
        print(f"    ✓ {test_name}")
    except AssertionError as e:
        results.record_fail(test_name, str(e))
        print(f"    ✗ {test_name}: {e}")
    except Exception as e:
        tb = traceback.format_exc()
        results.record_fail(test_name, f"{type(e).__name__}: {e}\n{tb}")
        print(f"    ✗ {test_name}: {type(e).__name__}: {e}")


# ============================================================================
# Banner & Formatting
# ============================================================================

from config import (
    AUTHOR_INFO, COURSE_INFO, DEFAULT_PARAMS,
    MINIMAL_PRESET, FULL_PRESET,
    get_script_header, get_console_banner,
    generate_param_grid, get_preset,
)
from utils import (
    TeeLogger, setup_experiment_dir,
    print_section_header, print_subsection_header,
    format_time, get_device_info,
    tensor_to_numpy, save_image, save_image_pil,
)


def _get_test_banner():
    """Return the test-suite console banner using project style."""
    return get_console_banner("test_suite")


# ============================================================================
# 1. Config Module Tests
# ============================================================================

def test_author_info_keys():
    for key in ("name", "affiliation", "location", "github"):
        assert key in AUTHOR_INFO, f"Missing AUTHOR_INFO key: {key}"

def test_course_info_keys():
    for key in ("course", "assignment", "date"):
        assert key in COURSE_INFO, f"Missing COURSE_INFO key: {key}"

def test_course_date():
    assert COURSE_INFO["date"] == "February 26, 2026", (
        f"COURSE_INFO date mismatch: {COURSE_INFO['date']}"
    )

def test_default_params_keys():
    for key in ("model_id", "prompt", "height", "width", "seed"):
        assert key in DEFAULT_PARAMS, f"Missing DEFAULT_PARAMS key: {key}"

def test_default_params_values():
    assert DEFAULT_PARAMS["seed"] == 42
    assert DEFAULT_PARAMS["height"] == 512
    assert DEFAULT_PARAMS["width"] == 512

def test_minimal_preset_structure():
    for key in ("min_steps", "max_steps", "step_inc", "min_guidance", "max_guidance", "guidance_inc"):
        assert key in MINIMAL_PRESET, f"Missing MINIMAL_PRESET key: {key}"

def test_full_preset_structure():
    for key in ("min_steps", "max_steps", "step_inc", "min_guidance", "max_guidance", "guidance_inc"):
        assert key in FULL_PRESET, f"Missing FULL_PRESET key: {key}"

def test_get_script_header():
    header = get_script_header("test_suite")
    assert "Ryan Kamp" in header
    assert "test_suite.py" in header

def test_get_console_banner():
    banner = get_console_banner("test_suite")
    assert "Ryan Kamp" in banner
    assert "test_suite.py Printout" in banner
    assert "=" * 70 in banner

def test_generate_param_grid_minimal():
    grid = generate_param_grid(**MINIMAL_PRESET)
    # MINIMAL: steps (0, 30) x guidance (0.0, 7.5) = 4 cases
    assert len(grid) == 4, f"Expected 4 cases, got {len(grid)}"
    for steps, guidance in grid:
        assert isinstance(steps, int), f"Steps should be int, got {type(steps)}"
        assert isinstance(guidance, float), f"Guidance should be float, got {type(guidance)}"

def test_generate_param_grid_full():
    grid = generate_param_grid(**FULL_PRESET)
    assert len(grid) == 961, f"Expected 961 cases, got {len(grid)}"

def test_generate_param_grid_single():
    grid = generate_param_grid(10, 10, 1, 7.5, 7.5, 1.0)
    assert len(grid) == 1, f"Expected 1 case, got {len(grid)}"
    assert grid[0] == (10, 7.5)

def test_generate_param_grid_endpoints_included():
    grid = generate_param_grid(0, 30, 10, 0.0, 7.5, 2.5)
    steps_set = {s for s, _ in grid}
    guidance_set = {g for _, g in grid}
    assert 0 in steps_set, "Min steps endpoint missing"
    assert 30 in steps_set, "Max steps endpoint missing"
    assert 0.0 in guidance_set, "Min guidance endpoint missing"
    assert 7.5 in guidance_set, "Max guidance endpoint missing"

def test_get_preset():
    assert get_preset("minimal") == MINIMAL_PRESET
    assert get_preset("full") == FULL_PRESET
    assert get_preset("nonexistent") == MINIMAL_PRESET  # fallback


# ============================================================================
# 2. Utils Module Tests
# ============================================================================

def test_format_time_seconds():
    assert format_time(5.3) == "5.3s"
    assert format_time(0.0) == "0.0s"

def test_format_time_minutes():
    result = format_time(125.5)
    assert "2m" in result and "5.5s" in result, f"Unexpected format: {result}"

def test_format_time_hours():
    result = format_time(3661.0)
    assert "1h" in result and "1m" in result, f"Unexpected format: {result}"

def test_get_device_info():
    info = get_device_info()
    assert "pytorch_version" in info
    assert "cuda_available" in info
    assert "device" in info

def test_setup_experiment_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        exp_dir = setup_experiment_dir(tmpdir)
        assert os.path.isdir(exp_dir)
        assert os.path.isdir(os.path.join(exp_dir, "figures"))
        assert os.path.isdir(os.path.join(exp_dir, "images", "individual"))
        assert os.path.isdir(os.path.join(exp_dir, "data"))
        # Check exp dir name format
        dirname = os.path.basename(exp_dir)
        assert dirname.startswith("exp_"), f"Dir should start with 'exp_': {dirname}"

def test_tee_logger():
    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = os.path.join(tmpdir, "test.log")
        logger = TeeLogger(log_path)
        print("TeeLogger test message")
        logger.close()
        with open(log_path) as f:
            contents = f.read()
        assert "TeeLogger test message" in contents

def test_print_section_header(capsys=None):
    # Just ensure it runs without error
    print_section_header("Test Section")

def test_print_subsection_header():
    print_subsection_header("Test Subsection")

def test_tensor_to_numpy():
    import torch
    t = torch.rand(3, 64, 64)
    arr = tensor_to_numpy(t)
    assert arr.shape == (64, 64, 3), f"Expected (64, 64, 3), got {arr.shape}"
    assert arr.min() >= 0.0 and arr.max() <= 1.0

def test_save_image():
    import torch
    with tempfile.TemporaryDirectory() as tmpdir:
        t = torch.rand(3, 64, 64)
        path = os.path.join(tmpdir, "test_img.png")
        save_image(t, path, title="Test")
        assert os.path.isfile(path), f"Image not saved: {path}"
        assert os.path.getsize(path) > 0

def test_save_image_pil():
    import torch
    with tempfile.TemporaryDirectory() as tmpdir:
        t = torch.rand(3, 64, 64)
        path = os.path.join(tmpdir, "test_pil.png")
        save_image_pil(t, path)
        assert os.path.isfile(path)
        from PIL import Image
        img = Image.open(path)
        assert img.size == (64, 64)


# ============================================================================
# 3. Experiment Module Tests (no model required)
# ============================================================================

def test_compute_image_metrics():
    from sd_experiment import compute_image_metrics
    import torch
    img = torch.rand(3, 64, 64)
    metrics = compute_image_metrics(img, num_steps=10, guidance_scale=7.5, elapsed=1.23)

    required_keys = [
        "num_inference_steps", "guidance_scale", "mean_pixel", "std_pixel",
        "saturation_pct", "dynamic_range", "colorfulness", "entropy",
        "generation_time_sec",
    ]
    for key in required_keys:
        assert key in metrics, f"Missing metric: {key}"

    assert metrics["num_inference_steps"] == 10
    assert metrics["guidance_scale"] == 7.5
    assert 0.0 <= metrics["mean_pixel"] <= 1.0
    assert metrics["std_pixel"] >= 0.0
    assert metrics["entropy"] >= 0.0
    assert metrics["generation_time_sec"] == 1.23

def test_compute_image_metrics_saturated():
    """Test metrics on a fully saturated (all-white) image."""
    from sd_experiment import compute_image_metrics
    import torch
    img = torch.ones(3, 64, 64)
    metrics = compute_image_metrics(img, num_steps=5, guidance_scale=0.0, elapsed=0.5)
    assert metrics["mean_pixel"] == 1.0
    assert metrics["saturation_pct"] > 0, "All-white image should have high saturation"
    assert metrics["dynamic_range"] == 0.0

def test_compute_image_metrics_black():
    """Test metrics on a fully black image."""
    from sd_experiment import compute_image_metrics
    import torch
    img = torch.zeros(3, 64, 64)
    metrics = compute_image_metrics(img, num_steps=0, guidance_scale=0.0, elapsed=0.1)
    assert metrics["mean_pixel"] == 0.0
    assert metrics["saturation_pct"] > 0, "All-black image should have high saturation"


# ============================================================================
# 4. Analysis Module Tests (synthetic data)
# ============================================================================

def _create_synthetic_experiment(tmpdir):
    """Create a synthetic experiment directory with mock data and images."""
    exp_dir = os.path.join(tmpdir, "exp_test")
    images_dir = os.path.join(exp_dir, "images", "individual")
    data_dir = os.path.join(exp_dir, "data")
    figures_dir = os.path.join(exp_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    # Synthetic parameter grid
    steps_values = [0, 10, 30]
    guidance_values = [0.0, 7.5]
    records = []

    for steps in steps_values:
        for guidance in guidance_values:
            case_dir = os.path.join(images_dir, f"steps_{steps:03d}_guidance_{guidance:05.1f}")
            os.makedirs(case_dir, exist_ok=True)

            # Create dummy images (small solid-color PNGs)
            from PIL import Image
            for fname in ["step_first.png", "step_middle.png", "step_last.png",
                          "final.png", "final_hq.png"]:
                img = Image.fromarray(
                    np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
                )
                img.save(os.path.join(case_dir, fname))

            records.append({
                "num_inference_steps": steps,
                "guidance_scale": guidance,
                "mean_pixel": np.random.uniform(0.3, 0.7),
                "std_pixel": np.random.uniform(0.1, 0.3),
                "saturation_pct": np.random.uniform(0, 20),
                "dynamic_range": np.random.uniform(0.5, 1.0),
                "colorfulness": np.random.uniform(0.01, 0.15),
                "entropy": np.random.uniform(5, 8),
                "generation_time_sec": np.random.uniform(0.5, 5.0),
            })

    df = pd.DataFrame(records)
    csv_path = os.path.join(data_dir, "metrics.csv")
    df.to_csv(csv_path, index=False)

    return exp_dir, csv_path, df


def test_generate_heatmaps():
    from sd_analysis import generate_heatmaps
    with tempfile.TemporaryDirectory() as tmpdir:
        exp_dir, csv_path, df = _create_synthetic_experiment(tmpdir)
        figures_dir = os.path.join(exp_dir, "figures")
        saved = generate_heatmaps(df, figures_dir)
        assert len(saved) > 0, "No heatmaps generated"
        for path in saved:
            assert os.path.isfile(path), f"Heatmap not found: {path}"

def test_generate_line_plots():
    from sd_analysis import generate_line_plots
    with tempfile.TemporaryDirectory() as tmpdir:
        exp_dir, csv_path, df = _create_synthetic_experiment(tmpdir)
        figures_dir = os.path.join(exp_dir, "figures")
        saved = generate_line_plots(df, figures_dir)
        assert len(saved) > 0, "No line plots generated"

def test_generate_comparison_grid():
    from sd_analysis import generate_comparison_grid
    with tempfile.TemporaryDirectory() as tmpdir:
        exp_dir, csv_path, df = _create_synthetic_experiment(tmpdir)
        figures_dir = os.path.join(exp_dir, "figures")
        saved = generate_comparison_grid(exp_dir, figures_dir)
        assert len(saved) > 0, "No comparison grid generated"

def test_generate_progression_strips():
    from sd_analysis import generate_progression_strips
    with tempfile.TemporaryDirectory() as tmpdir:
        exp_dir, csv_path, df = _create_synthetic_experiment(tmpdir)
        figures_dir = os.path.join(exp_dir, "figures")
        saved = generate_progression_strips(exp_dir, figures_dir, df)
        assert len(saved) > 0, "No progression strips generated"

def test_generate_summary_mosaic():
    from sd_analysis import generate_summary_mosaic
    with tempfile.TemporaryDirectory() as tmpdir:
        exp_dir, csv_path, df = _create_synthetic_experiment(tmpdir)
        figures_dir = os.path.join(exp_dir, "figures")
        saved = generate_summary_mosaic(exp_dir, df, figures_dir)
        assert len(saved) > 0, "No mosaic generated"

def test_generate_timing_plot():
    from sd_analysis import generate_timing_plot
    with tempfile.TemporaryDirectory() as tmpdir:
        exp_dir, csv_path, df = _create_synthetic_experiment(tmpdir)
        figures_dir = os.path.join(exp_dir, "figures")
        saved = generate_timing_plot(df, figures_dir)
        assert len(saved) == 1, "Expected exactly 1 timing plot"

def test_run_analysis_orchestrator():
    from sd_analysis import run_analysis
    with tempfile.TemporaryDirectory() as tmpdir:
        exp_dir, csv_path, df = _create_synthetic_experiment(tmpdir)
        all_figures = run_analysis(exp_dir, csv_path)
        assert isinstance(all_figures, dict)
        expected_keys = ["heatmaps", "line_plots", "comparison", "progression", "mosaic", "timing"]
        for key in expected_keys:
            assert key in all_figures, f"Missing figure category: {key}"


# ============================================================================
# 5. Report Generator Tests (synthetic data)
# ============================================================================

def test_generate_experiment_report():
    from report_generator import generate_experiment_report
    with tempfile.TemporaryDirectory() as tmpdir:
        exp_dir, csv_path, df = _create_synthetic_experiment(tmpdir)
        config = {
            "timestamp": "2026-02-26 12:00:00",
            "preset": "minimal",
            "param_grid_info": MINIMAL_PRESET,
            "total_cases": len(df),
            "prompt": DEFAULT_PARAMS["prompt"],
            "seed": 42, "height": 512, "width": 512,
            "model_id": DEFAULT_PARAMS["model_id"],
            "platform": "Test",
        }
        report_path = generate_experiment_report(exp_dir, df, {}, config)
        assert os.path.isfile(report_path), f"Experiment report not created: {report_path}"
        with open(report_path) as f:
            content = f.read()
        assert "Ryan Kamp" in content
        assert "February 26, 2026" in content
        assert "Experiment Report" in content
        assert "Summary Statistics" in content

def test_generate_reports_orchestrator():
    from report_generator import generate_reports
    with tempfile.TemporaryDirectory() as tmpdir:
        exp_dir, csv_path, df = _create_synthetic_experiment(tmpdir)
        config = {
            "timestamp": "2026-02-26 12:00:00",
            "preset": "minimal",
            "param_grid_info": MINIMAL_PRESET,
            "total_cases": len(df),
            "prompt": DEFAULT_PARAMS["prompt"],
            "seed": 42, "height": 512, "width": 512,
            "model_id": DEFAULT_PARAMS["model_id"],
            "platform": "Test",
        }
        report_paths = generate_reports(exp_dir, csv_path, {}, config)
        assert "experiment_report" in report_paths
        assert os.path.isfile(report_paths["experiment_report"])


# ============================================================================
# 6. Integration Test: End-to-End (offline)
# ============================================================================

def test_end_to_end_offline():
    """
    Simulate the full pipeline without the actual SD model:
    config → param grid → synthetic metrics → analysis → reports.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Step 1: Config & grid
        grid = generate_param_grid(**MINIMAL_PRESET)
        assert len(grid) == 4

        # Step 2: Create experiment dir
        exp_dir = setup_experiment_dir(tmpdir)
        assert os.path.isdir(exp_dir)

        # Step 3: Create synthetic experiment data
        _, csv_path, df = _create_synthetic_experiment(tmpdir)
        # Copy CSV into exp_dir structure
        target_csv = os.path.join(exp_dir, "data", "metrics.csv")
        shutil.copy2(csv_path, target_csv)
        # Copy mock images into exp_dir
        src_images = os.path.join(os.path.dirname(csv_path), "..", "images", "individual")
        dst_images = os.path.join(exp_dir, "images", "individual")
        if os.path.isdir(src_images):
            shutil.copytree(src_images, dst_images, dirs_exist_ok=True)

        # Step 4: Run analysis
        from sd_analysis import run_analysis
        figures = run_analysis(exp_dir, target_csv)
        assert isinstance(figures, dict)

        # Step 5: Generate reports
        from report_generator import generate_reports
        config = {
            "timestamp": "2026-02-26 12:00:00",
            "preset": "minimal",
            "param_grid_info": MINIMAL_PRESET,
            "total_cases": len(df),
            "prompt": DEFAULT_PARAMS["prompt"],
            "seed": 42, "height": 512, "width": 512,
            "model_id": DEFAULT_PARAMS["model_id"],
            "platform": "Test",
        }
        reports = generate_reports(exp_dir, target_csv, figures, config)
        assert "experiment_report" in reports
        assert os.path.isfile(reports["experiment_report"])


# ============================================================================
# 7. Import Sanity Checks
# ============================================================================

def test_import_config():
    import config as _cfg
    assert hasattr(_cfg, "AUTHOR_INFO")

def test_import_utils():
    import utils as _utils
    assert hasattr(_utils, "TeeLogger")

def test_import_sd_experiment():
    import sd_experiment as _exp
    assert hasattr(_exp, "compute_image_metrics")
    assert hasattr(_exp, "run_single_case")
    assert hasattr(_exp, "run_experiment")

def test_import_sd_analysis():
    import sd_analysis as _ana
    assert hasattr(_ana, "run_analysis")

def test_import_report_generator():
    import report_generator as _rg
    assert hasattr(_rg, "generate_reports")


# ============================================================================
# Main Runner
# ============================================================================

def main():
    start_time = time.time()

    # Print banner
    print(_get_test_banner())
    print()

    print_section_header("HW9 Pre-Flight Test Suite")
    print("  Validating all modules before Colab upload.")
    print("  No GPU or Stable Diffusion model download required.")
    print()

    # ---- Group 1: Config Module ----
    print_subsection_header("1. Config Module Tests")
    config_tests = [
        ("author_info_keys", test_author_info_keys),
        ("course_info_keys", test_course_info_keys),
        ("course_date", test_course_date),
        ("default_params_keys", test_default_params_keys),
        ("default_params_values", test_default_params_values),
        ("minimal_preset_structure", test_minimal_preset_structure),
        ("full_preset_structure", test_full_preset_structure),
        ("get_script_header", test_get_script_header),
        ("get_console_banner", test_get_console_banner),
        ("generate_param_grid_minimal", test_generate_param_grid_minimal),
        ("generate_param_grid_full", test_generate_param_grid_full),
        ("generate_param_grid_single", test_generate_param_grid_single),
        ("generate_param_grid_endpoints", test_generate_param_grid_endpoints_included),
        ("get_preset", test_get_preset),
    ]
    for name, fn in config_tests:
        run_test(name, fn)

    # ---- Group 2: Utils Module ----
    print_subsection_header("2. Utils Module Tests")
    utils_tests = [
        ("format_time_seconds", test_format_time_seconds),
        ("format_time_minutes", test_format_time_minutes),
        ("format_time_hours", test_format_time_hours),
        ("get_device_info", test_get_device_info),
        ("setup_experiment_dir", test_setup_experiment_dir),
        ("tee_logger", test_tee_logger),
        ("print_section_header", test_print_section_header),
        ("print_subsection_header", test_print_subsection_header),
        ("tensor_to_numpy", test_tensor_to_numpy),
        ("save_image", test_save_image),
        ("save_image_pil", test_save_image_pil),
    ]
    for name, fn in utils_tests:
        run_test(name, fn)

    # ---- Group 3: Experiment Module ----
    print_subsection_header("3. Experiment Module Tests")
    experiment_tests = [
        ("compute_image_metrics", test_compute_image_metrics),
        ("compute_image_metrics_saturated", test_compute_image_metrics_saturated),
        ("compute_image_metrics_black", test_compute_image_metrics_black),
    ]
    for name, fn in experiment_tests:
        run_test(name, fn)

    # ---- Group 4: Analysis Module ----
    print_subsection_header("4. Analysis Module Tests")
    analysis_tests = [
        ("generate_heatmaps", test_generate_heatmaps),
        ("generate_line_plots", test_generate_line_plots),
        ("generate_comparison_grid", test_generate_comparison_grid),
        ("generate_progression_strips", test_generate_progression_strips),
        ("generate_summary_mosaic", test_generate_summary_mosaic),
        ("generate_timing_plot", test_generate_timing_plot),
        ("run_analysis_orchestrator", test_run_analysis_orchestrator),
    ]
    for name, fn in analysis_tests:
        run_test(name, fn)

    # ---- Group 5: Report Generator ----
    print_subsection_header("5. Report Generator Tests")
    report_tests = [
        ("generate_experiment_report", test_generate_experiment_report),
        ("generate_reports_orchestrator", test_generate_reports_orchestrator),
    ]
    for name, fn in report_tests:
        run_test(name, fn)

    # ---- Group 6: Integration ----
    print_subsection_header("6. Integration Tests")
    integration_tests = [
        ("end_to_end_offline", test_end_to_end_offline),
    ]
    for name, fn in integration_tests:
        run_test(name, fn)

    # ---- Group 7: Import Checks ----
    print_subsection_header("7. Import Sanity Checks")
    import_tests = [
        ("import_config", test_import_config),
        ("import_utils", test_import_utils),
        ("import_sd_experiment", test_import_sd_experiment),
        ("import_sd_analysis", test_import_sd_analysis),
        ("import_report_generator", test_import_report_generator),
    ]
    for name, fn in import_tests:
        run_test(name, fn)

    # ---- Summary ----
    elapsed = time.time() - start_time

    print_section_header("Test Suite Summary")
    print(f"  Total tests:   {results.total}")
    print(f"  Passed:        {results.passed}")
    print(f"  Failed:        {results.failed}")
    print(f"  Time:          {format_time(elapsed)}")
    print()

    if results.all_passed:
        print("  ✓ ALL TESTS PASSED — Ready for Colab upload!")
    else:
        print("  ✗ SOME TESTS FAILED:")
        for name, msg in results.errors:
            print(f"    - {name}: {msg[:200]}")
    print()

    # Return exit code
    return 0 if results.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
