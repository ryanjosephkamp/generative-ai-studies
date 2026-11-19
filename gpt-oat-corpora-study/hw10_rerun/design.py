# Author: Ryan Kamp
# Course: CS6078 Generative AI
# Assignment: Assignment 10 – GPT from Scratch
# design.py

"""The held-out rerun's design: texts, split, configurations, seeds, and scoring steps.

The 25 configurations are the standard preset's sweeps around the baseline, deduplicated the
way `build_run_configs("standard")` in `hw10_scripts/experiment_runner.py` does it. The baseline
counts as a value of every parameter in the analysis. Rows 1 to 5 (500 to 10,000 iterations)
come from one 10,000-step run per (text, seed), scored at their step counts: with a constant
learning rate and a fixed batch stream, a shorter run is exactly the start of the longer one.
"""

import os

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXTS_DIR = os.path.join(REPO_DIR, "hw10_training_texts")

# Text key -> (file in hw10_training_texts/, GPT-2 token count, name used by the March results).
TEXTS = {
    "shakespeare": ("tinyshakespeare.txt", 338_025, "shakespeare"),
    "bible": ("bible.txt", 1_024_247, "bible"),
    "war_of_the_worlds": ("gutenberg_36.txt", 84_996, "random"),
}
TEXT_TITLES = {
    "shakespeare": "Tiny Shakespeare",
    "bible": "King James Bible",
    "war_of_the_worlds": "The War of the Worlds",
}

HELDOUT_FRACTION = 0.10    # the last 10% of each text's tokens is held out
TRAIN_EVAL_CAP = 32_768    # training-loss tokens: the held-out size, capped here
TRAIN_EVAL_CHUNKS = 8      # spread as 8 contiguous chunks over the training part
VOCAB_SIZE = 50_304        # the original model's padded GPT-2 vocabulary

BASELINE = {
    "n_layer": 4,
    "n_head": 4,
    "n_embd": 128,
    "batch_size": 32,
    "block_size": 64,
    "max_iters": 1000,
    "learning_rate": 1e-3,
}

SWEEPS = {
    "max_iters": [500, 1000, 2000, 5000, 10000],
    "n_layer": [1, 2, 4, 6, 8],
    "n_head": [1, 2, 4, 8],
    "n_embd": [64, 128, 256, 512],
    "batch_size": [8, 16, 32, 64],
    "block_size": [32, 64, 128, 256],
    "learning_rate": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
}
PARAMS = list(SWEEPS)

PARAM_NAMES = {
    "max_iters": "Training iterations",
    "n_layer": "Layers",
    "n_head": "Attention heads",
    "n_embd": "Embedding size",
    "batch_size": "Batch size",
    "block_size": "Context length",
    "learning_rate": "Learning rate",
}

SEEDS = (0, 1, 2)
BATCH_SEED_OFFSET = 10_000    # batch-sampling generator seed = offset + seed
SAMPLE_SEED_OFFSET = 20_000   # text-sample generator seed = offset + seed

SHORT_CHECKPOINTS = (250, 500, 750, 1000)
LONG_CHECKPOINTS = (250, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 10000)

PROMPT = "enemy to the people"   # the original's generation prompt, used for every text
SAMPLE_TOKENS = 200

LONG_RUN = "max_iters_curve"     # name of the 10,000-step run that gives rows 1 to 5

# Fixed-context held-out score: every model predicts the same held-out tokens (each one with at
# least this many held-out tokens before it) from exactly the previous FIXED_CONTEXT tokens.
# The native score tiles the held-out part with windows of the model's own context length, so
# its average context per token is about T/2 and differs across the context-length sweep.
# 32 is the shortest context length in the sweeps, so every model can take it.
FIXED_CONTEXT = 32

# Smoke test: the same structure, scaled down to finish in about a minute on 2 CPU threads.
# The divisors keep every scoring step whole and every batch and context run's token count
# equal to a scoring step of the long run, as in the full design.
SMOKE = {
    "seeds": (0, 1),
    "step_divisor": 125,         # 1,000 steps -> 8, 10,000 -> 80; checkpoints scaled alike
    "embd_divisor": 8,           # embedding sizes 64..512 -> 8..64
    "batch_divisor": 8,          # batch sizes 8..64 -> 1..8
    "block_divisor": 8,          # context lengths 32..256 -> 4..32
    "eval_cap": 256,             # held-out and training-loss tokens per evaluation
    # The fixed context is scaled by block_divisor (32 -> 4), the smoke test's shortest context.
    "sample_tokens": 20,
}


def configurations():
    """The 25 configurations, in table order: rows 1 to 25 of the design.

    Each entry: row number, varied parameter, value, label ("param=value"), and the full config.
    """
    out, seen = [], set()
    for param, values in SWEEPS.items():
        for value in values:
            cfg = dict(BASELINE)
            cfg[param] = value
            if cfg["n_embd"] % cfg["n_head"] != 0:
                continue
            key = tuple(sorted(cfg.items()))
            if key in seen:
                continue
            seen.add(key)
            out.append({"row": len(out) + 1, "param": param, "value": value,
                        "label": f"{param}={value}", "config": cfg})
    assert len(out) == 25
    return out


def baseline_row():
    """Row number of the baseline configuration (row 2: max_iters=1000)."""
    return next(c["row"] for c in configurations() if c["config"] == BASELINE)


def sweep_rows(param):
    """Row numbers of a parameter's sweep with the baseline counted, ordered by value."""
    rows = [(c["value"], c["row"]) for c in configurations() if c["param"] == param]
    if BASELINE[param] not in [v for v, _ in rows]:
        rows.append((BASELINE[param], baseline_row()))
    return [r for _, r in sorted(rows)]


def row_value(row, param):
    """The value of `param` in configuration `row`."""
    return configurations()[row - 1]["config"][param]


def scale_config(cfg, smoke):
    """Return the config to train: unchanged for the real job, scaled down for the smoke test."""
    if not smoke:
        return dict(cfg)
    s = dict(cfg)
    s["n_embd"] = max(cfg["n_embd"] // SMOKE["embd_divisor"], 1)
    s["batch_size"] = max(cfg["batch_size"] // SMOKE["batch_divisor"], 1)
    s["block_size"] = max(cfg["block_size"] // SMOKE["block_divisor"], 2)
    s["max_iters"] = max(cfg["max_iters"] // SMOKE["step_divisor"], 1)
    assert s["n_embd"] % s["n_head"] == 0
    return s


def scale_steps(steps, smoke):
    """Scale a tuple of step counts for the smoke test."""
    if not smoke:
        return tuple(steps)
    return tuple(max(s // SMOKE["step_divisor"], 1) for s in steps)


def fixed_context(smoke=False):
    """Context length of the fixed-context held-out score."""
    return FIXED_CONTEXT // SMOKE["block_divisor"] if smoke else FIXED_CONTEXT


def training_runs(smoke=False):
    """The 21 training runs per (text, seed).

    Run 1 is the 10,000-step run that rows 1 to 5 are read from; runs 2 to 21 are rows 6 to 25,
    1,000 steps each. Each run lists the design rows it scores and the step each is read at.
    The fixed-context score is computed at every scoring step of run 1 (for its curve and the
    matched-token comparisons) and at the final step of runs 2 to 21.
    """
    configs = configurations()
    long_cfg = dict(BASELINE, max_iters=max(SWEEPS["max_iters"]))
    long_rows = [{"row": c["row"], "param": c["param"], "value": c["value"], "label": c["label"],
                  "step": scale_steps([c["config"]["max_iters"]], smoke)[0]}
                 for c in configs if c["param"] == "max_iters"]
    long_steps = scale_steps(LONG_CHECKPOINTS, smoke)
    runs = [{"name": LONG_RUN, "config": scale_config(long_cfg, smoke), "rows": long_rows,
             "checkpoints": long_steps, "fixed_context_steps": long_steps}]
    for c in configs:
        if c["param"] == "max_iters":
            continue
        cfg = scale_config(c["config"], smoke)
        runs.append({"name": c["label"], "config": cfg,
                     "rows": [{"row": c["row"], "param": c["param"], "value": c["value"],
                               "label": c["label"], "step": cfg["max_iters"]}],
                     "checkpoints": scale_steps(SHORT_CHECKPOINTS, smoke),
                     "fixed_context_steps": (cfg["max_iters"],)})
    for run in runs:
        assert run["checkpoints"][-1] == run["config"]["max_iters"]
        assert run["config"]["block_size"] >= fixed_context(smoke)
        assert set(run["fixed_context_steps"]) >= {r["step"] for r in run["rows"]}
        assert all(r["step"] in run["checkpoints"] for r in run["rows"])
    return runs


def split_point(n_tokens):
    """Index where the held-out part starts: training is ids[:cut], held-out is ids[cut:]."""
    return int(n_tokens * (1 - HELDOUT_FRACTION))
