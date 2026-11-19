"""Smoke tests for convergence_study.py and convergence_analysis.py (CPU, no downloads).

The job runs on a miniature random model: it is stopped partway, three of its files are
damaged the way a stopped run leaves them, and a second start must finish the job and redo
exactly the damaged units, matching a run that was never stopped. The analysis then runs on a
handful of synthetic images and on the job's own output, with both CLIP judges from the
local cache.

Usage:
    python test_convergence.py
"""

import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"), HF_HUB_OFFLINE="1")


def run(*args):
    t0 = time.time()
    r = subprocess.run([sys.executable, *args], cwd=HERE, env=ENV, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"failed: {' '.join(args)}")
    return r.stdout, time.time() - t0


def ok(msg):
    print(f"  ok  {msg}", flush=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        stopped, fresh = os.path.join(tmp, "stopped"), os.path.join(tmp, "fresh")
        out, secs = run("convergence_study.py", "--out", stopped, "--device", "cpu", "--smoke",
                        "--max-units", "15")
        assert "Stopped after 15 new units" in out and not os.path.exists(os.path.join(stopped, "DONE.json"))
        ok(f"job stopped after 15 of 41 units ({secs:.0f}s)")

        units = sorted(os.listdir(os.path.join(stopped, "units")))
        lost_json, short_png = units[3][:-5], units[7][:-5]
        os.remove(os.path.join(stopped, "units", lost_json + ".json"))
        with open(os.path.join(stopped, "images", short_png + ".png"), "r+b") as f:
            f.truncate(100)
        with open(os.path.join(stopped, "images", "leftover.png.partial"), "wb") as f:
            f.write(b"x")

        out, secs = run("convergence_study.py", "--out", stopped, "--device", "cpu", "--smoke")
        assert "13 of 41 units already done." in out, out[:500]
        progress = [l for l in out.splitlines() if l.startswith("[")]
        assert len(progress) == 28 and all(l.endswith("s") for l in progress)
        redone = {l.split()[1] for l in progress}
        assert lost_json in redone and short_png in redone
        assert not [n for n in os.listdir(os.path.join(stopped, "images")) if n.endswith(".partial")]
        done = json.load(open(os.path.join(stopped, "DONE.json")))
        assert done["units_total"] == 41 and len(done["sessions"]) == 2
        assert done["units"] == {"noise": 1, "pndm-leading": 16, "pndm-trailing": 12,
                                 "ddim-leading": 6, "ddim-trailing": 6}
        ok(f"second start redid the 2 damaged units, finished 41 of 41, wrote DONE.json ({secs:.0f}s)")

        run("convergence_study.py", "--out", fresh, "--device", "cpu", "--smoke")
        same = 0
        for name in os.listdir(os.path.join(fresh, "images")):
            for sub in ("images", "latents"):
                n = name if sub == "images" else name[:-4] + ".npy"
                a = open(os.path.join(stopped, sub, n), "rb").read()
                b = open(os.path.join(fresh, sub, n), "rb").read()
                assert a == b, (sub, n)
                same += 1
        ok(f"stopped-and-resumed output is byte for byte the fresh run's ({same} files)")

        def rec(uid):
            return json.load(open(os.path.join(stopped, "units", uid + ".json")))

        assert rec("pndm-leading_p0_s42_g07.5_n002")["timesteps"] == [501, 1, 1]
        assert rec("pndm-trailing_p0_s42_g07.5_n002")["timesteps"] == [999, 499, 499]
        assert rec("pndm-leading_p0_s42_g07.5_n001")["unet_passes"] == 1
        assert rec("ddim-trailing_p0_s42_g07.5_n003")["timesteps"] == [999, 666, 332]
        assert rec("ddim-leading_p0_s42_g07.5_n003")["timesteps"] == [667, 334, 1]
        assert rec("noise_s42")["unet_passes"] == 0
        env = json.load(open(os.path.join(stopped, "env", sorted(os.listdir(os.path.join(stopped, "env")))[0])))
        assert env["versions"]["diffusers"] and env["cudnn_benchmark"] is False
        ok("timesteps per arm are SD 1.5's (leading 501,1,1; trailing 999,499,499; DDIM 999,666,332)")

        analysis = os.path.join(tmp, "analysis")
        out, secs = run("convergence_analysis.py", "--smoke", "--out", analysis)
        preds = json.load(open(os.path.join(analysis, "predictions.json")))
        assert [p["id"] for p in preds] == [1, 2, 3, 4, 5, 6, 7]
        judges = {p["id"]: p["judge"] for p in preds}
        assert all(judges[i].startswith("OpenAI") for i in (1, 2, 3, 4, 7))
        assert all(judges[i].startswith("LAION") for i in (5, 6))
        assert all(len(p["other_judges"]) == 1 for p in preds)
        p2 = preds[1]["measured"]["pndm"]["n2_trailing_minus_leading"]
        assert p2["n"] == 4 and 0 <= p2["k_positive"] <= 4 and set(p2["per_prompt_median"]) == {"0", "1"}
        p4 = preds[3]["measured"]
        cal = p4["calibration_at_7.5_50_steps"]
        assert set(cal) == {"same prompt, other seed", "other prompt, same seed"}
        assert {"clip_cos", "laion_cos", "ssim"} <= set(cal["same prompt, other seed"])
        assert set(p4["threshold_position"]) == {"cos", "ssim"} and p4["never_counts_as"] == 50
        for name in ("scores", "step_pairs", "to_50_steps", "spacing", "spacing_summary", "settled_steps",
                     "calibration_50_steps", "grid_scores", "grid_step_pairs", "grid_vs_this_run",
                     "grid_report_summary", "grid_report_correlations", "grid_report_sensitivity",
                     "grid_report_by_guidance"):
            assert os.path.exists(os.path.join(analysis, name + ".csv")), name
        import pandas as pd
        scores = pd.read_csv(os.path.join(analysis, "scores.csv"))
        assert {"clip_score", "laion_score", "clip_noise_baseline", "laion_noise_baseline"} <= set(scores.columns)
        assert (pd.read_csv(os.path.join(analysis, "step_pairs.csv"))["gap"] > 0).all()
        # No machine paths in the written tables: image paths are relative, grid folders are labels.
        assert scores["image"].str.startswith("images/").all() and scores["latent"].str.startswith("latents/").all()
        grid_scores = pd.read_csv(os.path.join(analysis, "grid_scores.csv"))
        assert set(grid_scores["source"]) == {"grid"} and not grid_scores["image"].str.startswith("/").any()
        for name in os.listdir(analysis):
            if name.endswith((".csv", ".json")):
                assert tmp not in open(os.path.join(analysis, name)).read(), name
        report = json.load(open(os.path.join(analysis, "grid_report.json")))
        assert report["rows"] == {"all steps (0 to 30)": 18, "steps 3 to 30": 9}
        g0 = report["headline_guidance_0"]
        assert g0["all steps (0 to 30)"]["saturation_pct_mean"] > 10 > g0["steps 3 to 30"]["saturation_pct_mean"]
        summary = pd.read_csv(os.path.join(analysis, "grid_report_summary.csv"))
        assert {"clip_score", "laion_score"} <= set(summary.metric)
        figs = sorted(os.listdir(os.path.join(analysis, "figures")))
        assert "calibrated_curves_to_50_steps.png" in figs and "score_vs_steps_laion.png" in figs
        assert len(figs) == 12, figs
        ok(f"analysis on synthetic images: two judges (P5 and P6 decided by LAION), calibration, "
           f"k of n and per-prompt medians, grid statistics with and without steps 0 to 2, "
           f"no machine paths in the tables, {len(figs)} figures ({secs:.0f}s)")

        out, secs = run("convergence_analysis.py", "--results", stopped, "--out", os.path.join(tmp, "a2"),
                        "--judges", "clip")
        assert "Prediction 7 (OpenAI CLIP ViT-L/14): not testable here." in out, out[-1500:]
        ok(f"analysis on the job's smoke output, OpenAI judge only ({secs:.0f}s)")
    print("All convergence tests passed.")


if __name__ == "__main__":
    main()
