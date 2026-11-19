# Author: Ryan Kamp
# Course: CS6078 Generative AI
# Assignment: Assignment 10 – GPT from Scratch
# test_rerun.py

"""Checks for the held-out rerun, on a CPU.

    python hw10_rerun/test_rerun.py                    # design, split, training, analysis
    python hw10_rerun/test_rerun.py --resume [--reference DIR] [--tokenizer-dir DIR]
                                                       # also: stop the smoke job and resume it

The analysis checks run on synthetic results with known answers: identical sensitivity orders
give tau = rho = W = 1; a reversed order gives tau = -1 and W = 1/9; the baseline counts as a
value of every sweep; regret, the named contrasts, and their t intervals match hand-computed
cases; a context sweep that is flat under the fixed-context score shows as flat there.

The split and training checks tokenize the committed texts with tiktoken's GPT-2 encoding.
tiktoken downloads its two BPE files on first use unless they are in its cache or
--tokenizer-dir names a folder that holds them.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hw10_scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch  # noqa: E402

import analyze as A  # noqa: E402
import design as D  # noqa: E402
import rerun as R  # noqa: E402

torch.set_num_threads(2)
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{(': ' + detail) if detail else ''}", flush=True)


# ── Design and training ─────────────────────────────────────────────────

def test_design():
    import pandas as pd
    ours = [(c["label"], c["config"]) for c in D.configurations()]
    same = True
    for key in A.TEXTS:
        march = pd.read_csv(os.path.join(A.MARCH_DIR, f"{key}.csv"))
        theirs = [(r.run_label, {p: type(D.BASELINE[p])(getattr(r, f"cfg_{p}")) for p in D.BASELINE})
                  for r in march.itertuples()]
        same &= ours == theirs
    check("25 configurations, the same as the March standard preset ran on each text", same)
    runs = D.training_runs()
    check("21 training runs per (text, seed)", len(runs) == 21)
    check("rows 1-5 read from the 10,000-step run at 500..10,000",
          [r["step"] for r in runs[0]["rows"]] == [500, 1000, 2000, 5000, 10000])
    check("baseline counted in every sweep",
          all(D.baseline_row() in D.sweep_rows(p) for p in D.PARAMS))
    check("sweep sizes with the baseline: 5,5,4,4,4,4,5",
          [len(D.sweep_rows(p)) for p in D.PARAMS] == [5, 5, 4, 4, 4, 4, 5])
    for smoke in (False, True):
        runs = D.training_runs(smoke)
        long = runs[0]
        per_step = long["config"]["batch_size"] * long["config"]["block_size"]
        ok = True
        for r in runs[1:]:
            if r["rows"][0]["param"] in ("batch_size", "block_size"):
                tokens = r["config"]["batch_size"] * r["config"]["block_size"] * r["config"]["max_iters"]
                ok &= tokens % per_step == 0 and tokens // per_step in long["checkpoints"]
        check(f"batch and context runs match a long-run scoring step in tokens (smoke={smoke})", ok)


def test_split(enc):
    expected = {"shakespeare": (304_222, 33_803), "bible": (921_822, 102_425),
                "war_of_the_worlds": (76_496, 8_500)}
    for key, (n_train, n_held) in expected.items():
        t = R.load_text(key, enc)
        check(f"{key}: {n_train:,} training and {n_held:,} held-out tokens",
              (len(t["train"]), len(t["heldout"])) == (n_train, n_held))
        sets = R.ScoringSets(t, "cpu")
        hx, hy, tx, ty = sets.windows(64)
        check(f"{key}: held-out windows tile the held-out part",
              torch.equal(hx[0], torch.from_numpy(t["heldout"][:64].astype(np.int64)))
              and hy.numel() == ((len(t["heldout"]) - 1) // 64) * 64)
        fx, fy = sets.fixed(D.FIXED_CONTEXT)
        h = t["heldout"].astype(np.int64)
        k = len(h) // 2
        check(f"{key}: fixed-context windows are the 32 tokens before each target",
              fx.shape == (len(h) - 32, 32) and fy.numel() == len(h) - 32
              and torch.equal(fx[k], torch.from_numpy(h[k:k + 32])) and int(fy[k]) == h[k + 32]
              and int(fy[-1]) == h[-1])
        last_chunk_end = sets.chunk_starts[-1] + sets.chunk_length + 1
        check(f"{key}: training-loss chunks lie inside the training part ({sets.chunk_length * 8:,} tokens)",
              last_chunk_end <= len(t["train"]) and sets.chunk_starts[0] == 0)
        starts = R.batch_starts(len(t["train"]), 32, 256, 0, 2000)
        check(f"{key}: training windows end before the held-out part",
              int(starts.max()) + 256 <= len(t["train"]) - 1)


def tiny_run(text, enc, steps, checkpoints, out, ckpt_seconds=-1.0, name="t"):
    args = R.parse_args(["--out", out, "--smoke", "--ckpt-seconds", str(ckpt_seconds)])
    cfg = dict(D.BASELINE, n_layer=1, n_embd=16, n_head=2, batch_size=4, block_size=16,
               max_iters=steps)
    run = {"name": name, "config": cfg, "checkpoints": tuple(checkpoints),
           "fixed_context_steps": tuple(checkpoints),
           "rows": [{"row": 0, "param": "max_iters", "value": steps, "label": name, "step": steps}]}
    sets = R.ScoringSets(text, "cpu", 256)
    paths = {"result": os.path.join(out, f"{name}.json"), "checkpoint": os.path.join(out, f"{name}.pt")}
    return R.run_unit(name, text, 0, run, sets, enc, "cpu", args, "test", paths)


def test_training(enc):
    text = R.load_text("war_of_the_worlds", enc)
    with tempfile.TemporaryDirectory() as d:
        a = tiny_run(text, enc, 30, (15, 30), d, name="a")
        b = tiny_run(text, enc, 60, (15, 30, 60), d, name="b")
        check("a 30-step run equals the first 30 steps of a 60-step run",
              a["checkpoints"][1]["heldout_loss"] == b["checkpoints"][1]["heldout_loss"]
              and a["loss_history"] == b["loss_history"][:30])
        c = tiny_run(text, enc, 60, (15, 30, 60), d, name="c")
        check("same seed, same results", c["loss_history"] == b["loss_history"])
        # The fixed-context score equals each window's last-position loss from a full forward pass.
        model = R.GPT(R.GPTConfig(**dict(D.BASELINE, n_layer=1, n_embd=16, n_head=2,
                                         block_size=32), device="cpu"))
        sets = R.ScoringSets(text, "cpu", 256)
        fx, fy = sets.fixed(32)
        fast = R.fixed_context_loss(model, fx, fy)
        with torch.no_grad():
            tgt = torch.cat([fx[:, 1:], fy[:, None]], 1)
            logits, _ = model(fx, tgt)
            slow = torch.nn.functional.cross_entropy(logits[:, -1, :], fy).item()
        check("fixed-context score equals a full forward pass's last-position loss",
              abs(fast - slow) < 1e-5, f"{fast:.6f} vs {slow:.6f}")
        rec = b["checkpoints"][-1]
        check("held-out and training loss recorded with passes",
              rec["passes"] == 60 * 4 * 16 / len(text["train"]) and rec["gap"] == rec["heldout_loss"] - rec["train_loss"])


# ── Stop and resume ─────────────────────────────────────────────────────

def comparable(u):
    return {"checkpoints": [{k: v for k, v in c.items() if k != "train_seconds"} for c in u["checkpoints"]],
            "loss_history": u["loss_history"], "samples": u["samples"],
            "param_count": u["param_count"], "config": u["config"]}


def smoke_cmd(out, tokenizer_dir, extra=()):
    cmd = [sys.executable, "-u", os.path.join(HERE, "rerun.py"), "--smoke", "--device", "cpu",
           "--out", out, *extra]
    if tokenizer_dir:
        cmd += ["--tokenizer-dir", tokenizer_dir]
    return cmd


def test_resume(reference, tokenizer_dir, work):
    env = dict(os.environ, OMP_NUM_THREADS="2")
    if not reference:
        reference = os.path.join(work, "reference")
        print("  running the uninterrupted smoke job for reference ...", flush=True)
        subprocess.run(smoke_cmd(reference, tokenizer_dir), env=env, check=True,
                       stdout=subprocess.DEVNULL)
    out = os.path.join(work, "stopped")
    # Stop the job with SIGKILL right after the second long run (bible, seed 0) saves a checkpoint.
    target = "checkpoint bible/seed0/" + D.LONG_RUN
    proc = subprocess.Popen(smoke_cmd(out, tokenizer_dir, ["--ckpt-seconds", "0.2"]), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    killed_at = None
    for line in proc.stdout:
        if target in line:
            proc.send_signal(signal.SIGKILL)
            killed_at = line.strip()
            break
    proc.wait()
    check("job stopped with SIGKILL during a long run", killed_at is not None, killed_at or "no checkpoint line")
    done_before = len([f for _, _, fs in os.walk(os.path.join(out, "units")) for f in fs if f.endswith(".json")])
    check("no DONE.json after the stop", not os.path.exists(os.path.join(out, "DONE.json")))
    res = subprocess.run(smoke_cmd(out, tokenizer_dir), env=env, capture_output=True, text=True)
    log = res.stdout
    check("restart exits cleanly", res.returncode == 0, res.stderr[-300:] if res.returncode else "")
    check(f"restart skips the {done_before} finished units", log.count("done earlier") == done_before)
    check("restart resumes the stopped run from its checkpoint", f"resumed bible/seed0/{D.LONG_RUN} from step" in log,
          next((l.strip() for l in log.splitlines() if "resumed" in l), "no resume line"))
    check("DONE.json written after the restart", os.path.exists(os.path.join(out, "DONE.json")))
    same, total = 0, 0
    for root, _, files in os.walk(os.path.join(reference, "units")):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), reference)
            with open(os.path.join(reference, rel)) as fa, open(os.path.join(out, rel)) as fb:
                same += comparable(json.load(fa)) == comparable(json.load(fb))
            total += 1
    check("stopped-and-resumed results equal the uninterrupted run's", same == total == 126, f"{same}/{total} units identical")
    with open(os.path.join(out, "units", "bible", "seed0", D.LONG_RUN + ".json")) as f:
        segs = json.load(f)["segments"]
    check("the resumed run records two training segments", len(segs) == 2, str([(s["from_step"], s["to_step"]) for s in segs]))
    check("no checkpoints left after completion", not any(
        f.endswith(".pt") for _, _, fs in os.walk(os.path.join(out, "checkpoints")) for f in fs))
    return log


# ── Analysis on synthetic results ───────────────────────────────────────

# Effect of each configuration (rows 1-25) relative to the baseline, chosen so that every range
# is distinct and the baseline is the best learning rate (as in the March data).
EFFECTS = {
    "max_iters=500": 0.8, "max_iters=1000": 0.0, "max_iters=2000": -0.5, "max_iters=5000": -1.0,
    "max_iters=10000": -1.2,
    "n_layer=1": 0.3, "n_layer=2": 0.1, "n_layer=6": -0.05, "n_layer=8": -0.15,
    "n_head=1": 0.05, "n_head=2": 0.02, "n_head=8": -0.10,
    "n_embd=64": 0.12, "n_embd=256": -0.22, "n_embd=512": 0.78,
    "batch_size=8": 0.5, "batch_size=16": 0.2, "batch_size=64": -0.2,
    "block_size=32": 0.19, "block_size=128": -0.06, "block_size=256": -0.11,
    "learning_rate=0.0001": 1.4, "learning_rate=0.0003": 0.52, "learning_rate=0.003": 0.048,
    "learning_rate=0.01": 0.31,
}
RANGES = {"max_iters": 2.0, "n_layer": 0.45, "n_head": 0.15, "n_embd": 1.0, "batch_size": 0.7,
          "block_size": 0.30, "learning_rate": 1.4}


def effect_vector():
    return np.array([EFFECTS[c["label"]] for c in D.configurations()])


def write_synthetic(out, means, noise_sd, seeds=(0, 1, 2), rng_seed=0, fixed_means=None):
    """Unit files in rerun.py's format whose configured-step native held-out losses are
    means[t, row] plus noise, and fixed-context losses fixed_means[t, row] (default: means + 0.2)
    plus the same seed's noise; other scoring steps are filled in around them. noise_sd is one
    value or one per design row."""
    gen = np.random.default_rng(rng_seed)
    fixed_means = means + 0.2 if fixed_means is None else fixed_means
    row_sd = np.broadcast_to(np.asarray(noise_sd, float), (25,))
    for ti, key in enumerate(A.TEXTS):
        n_train = D.split_point(D.TEXTS[key][1])
        for seed in seeds:
            for run in D.training_runs():
                cfg = run["config"]
                noise = {r["step"]: gen.normal(0, row_sd[r["row"] - 1]) for r in run["rows"]}
                by_step = {r["step"]: (means[ti, r["row"] - 1] + noise[r["step"]],
                                       fixed_means[ti, r["row"] - 1] + noise[r["step"]])
                           for r in run["rows"]}
                recs = []
                for step in run["checkpoints"]:
                    nearest = min(by_step, key=lambda s: abs(s - step))
                    held, fixed = by_step.get(step, tuple(v + 0.05 for v in by_step[nearest]))
                    tokens = step * cfg["batch_size"] * cfg["block_size"]
                    passes = tokens / n_train
                    train = held - (0.2 + 0.02 * passes)
                    rec = {"step": step, "tokens_seen": tokens, "passes": passes,
                           "heldout_loss": held, "train_loss": train, "gap": held - train,
                           "train_seconds": 1.0}
                    if step in run["fixed_context_steps"]:
                        rec["fixed_context_loss"] = fixed
                    recs.append(rec)
                unit = {"text": key, "seed": seed, "run": run["name"], "smoke": False, "config": cfg,
                        "rows": run["rows"], "param_count": 7_233_536, "checkpoints": recs}
                R.write_json(os.path.join(out, "units", key, f"seed{seed}", run["name"] + ".json"), unit)


def analyze(means, noise_sd, work, name, figures=False, fixed_means=None):
    res = os.path.join(work, name)
    write_synthetic(res, means, noise_sd, fixed_means=fixed_means)
    argv = ["--results", res, "--out", os.path.join(res, "analysis")]
    if not figures:
        argv.append("--no-figures")
    return A.main(argv)


def native(df):
    return df[df.metric == "heldout"].drop(columns="metric")


def test_statistics():
    from scipy.stats import kendalltau, spearmanr
    gen = np.random.default_rng(1)
    x = gen.integers(0, 4, size=(50, 7)).astype(float)   # many ties
    y = gen.integers(0, 4, size=(50, 7)).astype(float)
    ours = A.tau_b(x, y)
    ref = np.array([kendalltau(a, b).statistic for a, b in zip(x, y)])
    check("tau-b matches scipy (with ties)", np.allclose(ours, ref, equal_nan=True))
    ours = A.spearman(x, y)
    ref = np.array([spearmanr(a, b).statistic for a, b in zip(x, y)])
    check("Spearman rho matches scipy (with ties)", np.allclose(ours, ref, equal_nan=True))
    S = np.array([[1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1]], float)
    check("Kendall W of two agreeing raters and one reversed is 1/9", np.isclose(A.kendall_w(S), 1 / 9))
    check("Kendall W of identical raters is 1", np.isclose(A.kendall_w(S[[0, 0, 0]]), 1.0))


def test_analysis(work):
    e = effect_vector()
    base = np.array([5.3, 5.0, 6.3])
    scale = np.array([1.0, 0.8, 1.3])
    block_rows = [r - 1 for r in D.sweep_rows("block_size")]

    # A: the same order on every text, almost no noise. Under the fixed-context score the
    # context-length sweep is flat (its native gains are all "easier positions").
    means = base[:, None] + scale[:, None] * e
    fixed = means + 0.2
    fixed[:, block_rows] = (base + 0.2)[:, None]
    t, m = analyze(means, 1e-4, work, "agree", figures=True, fixed_means=fixed)
    ra = native(t["rank_agreement"])
    check("agree: every tau-b, rho, and W is 1", np.allclose(ra.value, 1.0))
    check("agree: seed ranges are [1, 1]", np.allclose(ra.seed_min, 1.0) and np.allclose(ra.seed_max, 1.0))
    s = native(t["sensitivity"])
    got = s[s.text == "shakespeare"].set_index("param")["range"]
    check("agree: ranges count the baseline", all(abs(got[p] - RANGES[p]) < 2e-3 for p in D.PARAMS),
          ", ".join(f"{p} {got[p]:.3f}" for p in D.PARAMS))
    lr = s[s.param == "learning_rate"]
    check("agree: best learning rate is the baseline's 0.001 on every text", (lr.best_value == "0.001").all())
    lr_wrong = max(e[r - 1] for r in D.sweep_rows("learning_rate") if r != D.baseline_row()) - \
        min(e[r - 1] for r in D.sweep_rows("learning_rate") if r != D.baseline_row())
    check("agree: the learning-rate range differs from the baseline-excluded one (1.40 vs 1.35)",
          abs(got["learning_rate"] - 1.4) < 2e-3 and abs(lr_wrong - 1.352) < 1e-9)
    drop = s[s.text == "shakespeare"].set_index("param")["drop_from_baseline"]
    check("agree: drop from baseline is 1.2 for iterations and 0 for learning rate",
          abs(drop["max_iters"] - 1.2) < 2e-3 and abs(drop["learning_rate"]) < 2e-3)
    check("agree: configuration transfer rho is 1", np.allclose(native(t["transfer"]).spearman_rho_25, 1.0))
    check("agree: regret is 0 everywhere", np.allclose(native(t["regret"]).regret, 0, atol=1e-3))
    po = native(t["pair_order"])
    check("agree: every parameter pair has the same order on all texts in every seed",
          (po.seeds_same_order_all_texts == po.seeds).all())
    mt = native(t["matched_tokens"])
    check("agree: matched-token rows find the long run's step",
          mt.baseline_shape_step.notna().all() and set(mt.baseline_shape_step) <= set(D.LONG_CHECKPOINTS),
          ", ".join(f"{l}->{int(s)}" for l, s in zip(mt.label[:6], mt.baseline_shape_step[:6])))
    check("agree: March numbers loaded for all 75 cells", np.isfinite(m["march"]).all())
    fs = t["sensitivity"][t["sensitivity"].metric == "fixed"].set_index(["text", "param"])
    check("agree: under the fixed-context score the flat context sweep has range near 0 and is marked near-flat",
          all(fs.loc[(k, "block_size"), "range"] < 1e-3 and fs.loc[(k, "block_size"), "near_flat"]
              for k in A.TEXTS))
    c = t["contrasts"].set_index(["metric", "text", "contrast"])
    nat = c.loc[("heldout", "shakespeare", "block_size=256 minus block_size=32"), "mean_difference"]
    fix = c.loc[("fixed", "shakespeare", "block_size=256 minus block_size=32"), "mean_difference"]
    check("agree: the context contrast is -0.30 natively and 0 with a fixed context",
          abs(nat + 0.30) < 1e-3 and abs(fix) < 1e-3, f"{nat:.4f}, {fix:.4f}")
    lr3 = c.loc[("heldout", "bible", "learning_rate=0.003 minus max_iters=1000"), "mean_difference"]
    check("agree: named contrast learning rate 0.003 minus baseline on the Bible is 0.8 x 0.048",
          abs(lr3 - 0.8 * 0.048) < 1e-3, f"{lr3:.4f}")
    figs = sorted(os.listdir(os.path.join(work, "agree", "analysis", "figures")))
    check("agree: ten figures written", len(figs) == 10, ", ".join(figs))

    # B: the third text's sensitivity order reversed.
    ascending = sorted(D.PARAMS, key=lambda p: RANGES[p])
    k = {p: RANGES[q] / RANGES[p] for p, q in zip(ascending, ascending[::-1])}   # swap ranges
    e3 = np.array([EFFECTS[c["label"]] * k[c["param"]] for c in D.configurations()])
    means = base[:, None] + scale[:, None] * e
    means[2] = base[2] + e3
    t, _ = analyze(means, 1e-4, work, "reverse")
    ra = native(t["rank_agreement"]).set_index(["parameters", "texts", "statistic"]).value
    check("reverse: tau-b is 1 for the agreeing pair and -1 against the reversed text",
          np.isclose(ra[(7, "shakespeare vs bible", "Kendall tau-b")], 1)
          and np.isclose(ra[(7, "shakespeare vs war_of_the_worlds", "Kendall tau-b")], -1)
          and np.isclose(ra[(6, "bible vs war_of_the_worlds", "Kendall tau-b")], -1))
    check("reverse: Kendall W is 1/9 with 7 and with 6 parameters",
          np.isclose(ra[(7, "all three", "Kendall W")], 1 / 9) and np.isclose(ra[(6, "all three", "Kendall W")], 1 / 9))

    # C: the Bible's best learning rate is 0.003; regret by hand.
    e2 = e.copy()
    lr3 = next(c["row"] for c in D.configurations() if c["label"] == "learning_rate=0.003") - 1
    e2[lr3] = -0.2
    means = base[:, None] + scale[:, None] * e
    means[1] = base[1] + scale[1] * e2
    t, _ = analyze(means, 1e-4, work, "regret")
    g = native(t["regret"]).set_index(["param", "best_on", "used_on"]).regret
    check("regret: Shakespeare's best rate used on the Bible costs 0.8 x 0.2 = 0.16",
          abs(g[("learning_rate", "shakespeare", "bible")] - 0.16) < 2e-3)
    check("regret: the Bible's best rate used on Shakespeare costs 0.048",
          abs(g[("learning_rate", "bible", "shakespeare")] - 0.048) < 2e-3)

    # D: noise comparable to the gaps; the noise floor, ranking text, and t intervals.
    t, m = analyze(base[:, None] + scale[:, None] * e, 0.05, work, "noisy")
    nz = native(t["noise"])
    check("noisy: pooled seed SD near the true 0.05", ((nz.pooled_sd > 0.03) & (nz.pooled_sd < 0.08)).all(),
          ", ".join(f"{v:.3f}" for v in nz.pooled_sd))
    with open(os.path.join(work, "noisy", "analysis", "summary.md")) as f:
        summary = f.read()
    check("noisy: close neighbors in the ranking are marked as not ranked (≈)", "≈" in summary)
    check("noisy: the summary calls seed ranges ranges, not confidence intervals",
          "not confidence intervals" in summary and "95% bootstrap" not in summary)
    c = native(t["contrasts"])
    row = c[(c.text == "war_of_the_worlds") & (c.contrast == "n_embd=512 minus max_iters=1000")].iloc[0]
    d = np.array([float(x) for x in row.seed_differences.split()])
    half = 4.302652729911275 * d.std(ddof=1) / np.sqrt(3)
    check("noisy: t interval is mean ± t(0.975, 2) × SD / √3 on the seed-paired differences",
          abs(row.t_hi - row.t_lo - 2 * half) < 1e-4 and abs(row.mean_difference - d.mean()) < 1e-5
          and row.df == 2)
    s = native(t["sensitivity"])
    check("noisy: the flat-sweep range is d2 × pooled SD / √3",
          np.allclose(s[(s.text == "bible") & (s.param == "n_head")].flat_sweep_range,
                      2.059 * nz[nz.text == "bible"].pooled_sd.iloc[0] / np.sqrt(3)))

    # E: one configuration far noisier than the others; the noise table names it.
    sd = np.full(25, 1e-3)
    sd[next(c["row"] for c in D.configurations() if c["label"] == "learning_rate=0.01") - 1] = 0.3
    t, _ = analyze(base[:, None] + scale[:, None] * e, sd, work, "one_noisy")
    nz = native(t["noise"])
    check("one noisy: the noise table names the noisiest configuration",
          (nz.max_sd_config == "learning_rate=0.01").all(), ", ".join(nz.max_sd_config))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true", help="also run the stop-and-resume smoke test")
    p.add_argument("--reference", default=None, help="an uninterrupted smoke-test results folder")
    p.add_argument("--tokenizer-dir", default=None)
    p.add_argument("--keep", default=None, help="keep the test outputs in this folder")
    args = p.parse_args()

    work = args.keep or tempfile.mkdtemp(prefix="rerun-test-")
    os.makedirs(work, exist_ok=True)
    with tempfile.TemporaryDirectory() as cache:
        enc = R.gpt2_encoding(args.tokenizer_dir, cache)
    from torch.nn.attention import sdpa_kernel, SDPBackend
    R.set_determinism()
    print("design", flush=True)
    test_design()
    print("split and scoring sets", flush=True)
    test_split(enc)
    print("training", flush=True)
    with sdpa_kernel(SDPBackend.MATH):
        test_training(enc)
    print("statistics", flush=True)
    test_statistics()
    print("analysis on synthetic results", flush=True)
    test_analysis(work)
    if args.resume:
        print("stop and resume (smoke job)", flush=True)
        test_resume(args.reference, args.tokenizer_dir, work)
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    failed = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
