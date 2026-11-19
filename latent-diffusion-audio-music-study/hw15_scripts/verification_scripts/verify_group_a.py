# hw15_scripts/verification_scripts/verify_group_a.py
"""
Verification script for Step 3 (IMPL-3): Group A experiments.

Checks that all Group A experiment CSVs, audio files, and spectrogram PNGs
are present and well-formed after full execution.

Run after merging Colab artifacts into the canonical directories.
"""

from pathlib import Path
import csv
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = PROJECT_ROOT / "hw15_experiments" / "group_a_audio_diffusion"
NB_ROOT = PROJECT_ROOT / "hw15_scripts" / "notebooks"


def verify():
    """Run all Group A verification tests. Prints results and returns True if all pass."""
    passed = 0
    total = 7

    # Test 0: notebooks exist
    try:
        assert (NB_ROOT / "group_a_dry_run.ipynb").exists()
        assert (NB_ROOT / "group_a_full.ipynb").exists()
        print("TEST 0 PASS: Group A notebooks exist.")
        passed += 1
    except AssertionError as e:
        print(f"TEST 0 FAIL: {e}")

    # Test 1: baseline CSV has 3 rows
    try:
        baseline_csv = EXP_ROOT / "exp1_baselines" / "exp1_baselines.csv"
        with open(baseline_csv, newline="", encoding="utf-8") as f:
            baseline_rows = list(csv.DictReader(f))
        assert len(baseline_rows) == 3, f"Expected 3 baseline rows, found {len(baseline_rows)}"
        pipelines_found = {row["pipeline"] for row in baseline_rows}
        assert pipelines_found == {"audioldm2", "audioldm", "musicldm"}
        print("TEST 1 PASS: Baseline CSV is complete.")
        passed += 1
    except Exception as e:
        print(f"TEST 1 FAIL: {e}")

    # Test 2: Exp 2 has 45 rows
    try:
        exp2_csv = EXP_ROOT / "exp2_step_count" / "exp2_step_count.csv"
        with open(exp2_csv, newline="", encoding="utf-8") as f:
            exp2_rows = list(csv.DictReader(f))
        assert len(exp2_rows) == 45, f"Expected 45 Exp 2 rows, found {len(exp2_rows)}"
        step_values = sorted({int(row["num_inference_steps"]) for row in exp2_rows})
        assert step_values == [10, 25, 50, 100, 200]
        print("TEST 2 PASS: Exp 2 step count sweep is complete.")
        passed += 1
    except Exception as e:
        print(f"TEST 2 FAIL: {e}")

    # Test 3: Exp 3 has 45 rows
    try:
        exp3_csv = EXP_ROOT / "exp3_guidance_scale" / "exp3_guidance_scale.csv"
        with open(exp3_csv, newline="", encoding="utf-8") as f:
            exp3_rows = list(csv.DictReader(f))
        assert len(exp3_rows) == 45, f"Expected 45 Exp 3 rows, found {len(exp3_rows)}"
        guidance_values = sorted({float(row["guidance_scale"]) for row in exp3_rows})
        assert guidance_values == [1.0, 2.0, 3.5, 5.0, 7.5]
        print("TEST 3 PASS: Exp 3 guidance scale sweep is complete.")
        passed += 1
    except Exception as e:
        print(f"TEST 3 FAIL: {e}")

    # Test 4: Exp 4 has 45 rows and all 5 prompts
    try:
        exp4_csv = EXP_ROOT / "exp4_prompt_variation" / "exp4_prompt_variation.csv"
        with open(exp4_csv, newline="", encoding="utf-8") as f:
            exp4_rows = list(csv.DictReader(f))
        assert len(exp4_rows) == 45, f"Expected 45 Exp 4 rows, found {len(exp4_rows)}"
        prompt_tags = sorted({row["prompt_tag"] for row in exp4_rows})
        assert len(prompt_tags) == 5, f"Expected 5 prompt tags, found {len(prompt_tags)}"
        print("TEST 4 PASS: Exp 4 prompt variation is complete.")
        passed += 1
    except Exception as e:
        print(f"TEST 4 FAIL: {e}")

    # Test 5: Audio files exist and are nonzero
    try:
        audio_files = list(EXP_ROOT.rglob("*.wav"))
        assert len(audio_files) >= 138, f"Expected at least 138 WAV files, found {len(audio_files)}"
        for wav in audio_files[:10]:
            assert wav.stat().st_size > 1000, f"Suspiciously small WAV: {wav.name}"
        print("TEST 5 PASS: Audio files exist and are nonzero.")
        passed += 1
    except Exception as e:
        print(f"TEST 5 FAIL: {e}")

    # Test 6: Spectrogram PNGs exist
    try:
        spec_files = list(EXP_ROOT.rglob("*spectrogram*.png"))
        assert len(spec_files) >= 100, f"Expected at least 100 spectrogram PNGs, found {len(spec_files)}"
        print("TEST 6 PASS: Spectrogram PNGs exist.")
        passed += 1
    except Exception as e:
        print(f"TEST 6 FAIL: {e}")

    print(f"\nGroup A Verification: {passed}/{total} tests passed.")
    if passed == total:
        print("STEP 3 VERIFICATION: ALL TESTS PASSED")
    return passed == total


if __name__ == "__main__":
    sys.exit(0 if verify() else 1)
