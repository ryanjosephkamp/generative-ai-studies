# hw15_scripts/verification_scripts/verify_figures.py
"""
Verification script for Step 5 (IMPL-5): Figure generation.

Checks that the report figures exist in hw15_reports/figures/, are
non-trivial in size, and that figure_map.csv lists them.

Run after hw15_figure_gen.py and gen_tradeoff_table_v2.py.
"""

from pathlib import Path
import csv
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REPORT_FIGS = PROJECT_ROOT / "hw15_reports" / "figures"


def verify():
    """Run all figure verification tests. Prints results and returns True if all pass."""
    passed = 0
    total = 4

    report_figs = list(REPORT_FIGS.glob("*.png"))

    # Test 1: Minimum figure count
    try:
        assert len(report_figs) >= 20, f"Expected at least 20 report figures, found {len(report_figs)}"
        print("TEST 1 PASS: Figure directory is populated.")
        passed += 1
    except Exception as e:
        print(f"TEST 1 FAIL: {e}")

    # Test 2: Key figures exist
    try:
        key_figures = [
            "exp1_baseline_spectrograms.png",
            "exp2_step_count_spectral_centroid.png",
            "exp2_step_count_runtime.png",
            "exp3_guidance_spectral_centroid.png",
            "exp4_prompt_spectral_centroid.png",
            "exp5_duration_spectral_centroid.png",
            "exp6_seed_reproducibility_l2.png",
            "exp7_cross_pipeline_spectral.png",
            "exp7_cross_pipeline_tradeoff_table.png",
        ]
        for fig_name in key_figures:
            assert (REPORT_FIGS / fig_name).exists(), f"Missing key figure: {fig_name}"
        print("TEST 2 PASS: Key figures exist.")
        passed += 1
    except Exception as e:
        print(f"TEST 2 FAIL: {e}")

    # Test 3: Figures are non-trivial in size
    try:
        for fig_path in report_figs:
            assert fig_path.stat().st_size > 5_000, f"Suspiciously small figure: {fig_path.name}"
        print("TEST 3 PASS: All figures are non-trivial in size.")
        passed += 1
    except Exception as e:
        print(f"TEST 3 FAIL: {e}")

    # Test 4: figure_map.csv exists and has proper structure
    try:
        figure_map = REPORT_FIGS / "figure_map.csv"
        assert figure_map.exists(), "figure_map.csv missing"
        with open(figure_map, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames
            rows = list(reader)
        for col in ("Figure Name", "Experiment", "Source", "Description"):
            assert col in headers, f"Missing '{col}' column"
        listed = {r["Figure Name"] for r in rows}
        unlisted = sorted(f.name for f in report_figs if f.name not in listed)
        assert not unlisted, f"Figures not in figure_map.csv: {unlisted}"
        print("TEST 4 PASS: figure_map.csv is valid.")
        passed += 1
    except Exception as e:
        print(f"TEST 4 FAIL: {e}")

    print(f"\nFigure Verification: {passed}/{total} tests passed.")
    if passed == total:
        print("STEP 5 VERIFICATION: ALL TESTS PASSED")
    return passed == total


if __name__ == "__main__":
    sys.exit(0 if verify() else 1)
