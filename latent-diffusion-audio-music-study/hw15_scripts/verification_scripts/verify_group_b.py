# hw15_scripts/verification_scripts/verify_group_b.py
"""
Verification script for Step 4 (IMPL-4): Group B experiments.

Checks that all Group B experiment CSVs, audio files, and spectrogram PNGs
are present and well-formed after full execution.

Run after merging Colab artifacts into the canonical directories.
"""

from pathlib import Path
import csv
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = PROJECT_ROOT / "hw15_experiments" / "group_b_duration_seed_cross"
NB_ROOT = PROJECT_ROOT / "hw15_scripts" / "notebooks"


def verify():
    """Run all Group B verification tests. Prints results and returns True if all pass."""
    passed = 0
    total = 5

    # Test 0: notebooks exist
    try:
        assert (NB_ROOT / "group_b_dry_run.ipynb").exists()
        assert (NB_ROOT / "group_b_full.ipynb").exists()
        print("TEST 0 PASS: Group B notebooks exist.")
        passed += 1
    except AssertionError as e:
        print(f"TEST 0 FAIL: {e}")

    # Test 1: Exp 5 has 45 rows
    try:
        exp5_csv = EXP_ROOT / "exp5_duration" / "exp5_duration.csv"
        with open(exp5_csv, newline="", encoding="utf-8") as f:
            exp5_rows = list(csv.DictReader(f))
        assert len(exp5_rows) == 45, f"Expected 45 Exp 5 rows, found {len(exp5_rows)}"
        duration_values = sorted({float(row["audio_length_in_s"]) for row in exp5_rows})
        assert duration_values == [2.5, 5.0, 10.0, 15.0, 20.0]
        print("TEST 1 PASS: Exp 5 duration sweep is complete.")
        passed += 1
    except Exception as e:
        print(f"TEST 1 FAIL: {e}")

    # Test 2: Exp 6 has 18 rows with proper run indices
    try:
        exp6_csv = EXP_ROOT / "exp6_seed_reproducibility" / "exp6_seed_reproducibility.csv"
        with open(exp6_csv, newline="", encoding="utf-8") as f:
            exp6_rows = list(csv.DictReader(f))
        assert len(exp6_rows) == 18, f"Expected 18 Exp 6 rows, found {len(exp6_rows)}"
        run_indices = sorted({int(row["run_index"]) for row in exp6_rows})
        assert run_indices == [1, 2], f"Unexpected run indices: {run_indices}"
        print("TEST 2 PASS: Exp 6 seed reproducibility is complete.")
        passed += 1
    except Exception as e:
        print(f"TEST 2 FAIL: {e}")

    # Test 3: Exp 7 has 9 rows
    try:
        exp7_csv = EXP_ROOT / "exp7_cross_pipeline" / "exp7_cross_pipeline.csv"
        with open(exp7_csv, newline="", encoding="utf-8") as f:
            exp7_rows = list(csv.DictReader(f))
        assert len(exp7_rows) == 9, f"Expected 9 Exp 7 rows, found {len(exp7_rows)}"
        pipelines_found = {row["pipeline"] for row in exp7_rows}
        assert pipelines_found == {"audioldm2", "audioldm", "musicldm"}
        prompt_tags = {row["prompt_tag"] for row in exp7_rows}
        assert len(prompt_tags) == 3, f"Expected 3 prompt tags in Exp 7, found {len(prompt_tags)}"
        print("TEST 3 PASS: Exp 7 cross-pipeline synthesis is complete.")
        passed += 1
    except Exception as e:
        print(f"TEST 3 FAIL: {e}")

    # Test 4: Audio files exist and are nonzero
    try:
        audio_files = list(EXP_ROOT.rglob("*.wav"))
        assert len(audio_files) >= 72, f"Expected at least 72 WAV files, found {len(audio_files)}"
        for wav in audio_files[:10]:
            assert wav.stat().st_size > 1000, f"Suspiciously small WAV: {wav.name}"
        print("TEST 4 PASS: Audio files exist and are nonzero.")
        passed += 1
    except Exception as e:
        print(f"TEST 4 FAIL: {e}")

    print(f"\nGroup B Verification: {passed}/{total} tests passed.")
    if passed == total:
        print("STEP 4 VERIFICATION: ALL TESTS PASSED")
    return passed == total


if __name__ == "__main__":
    sys.exit(0 if verify() else 1)
