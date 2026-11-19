# make_numbers.py
# Writes the numbers and tables used by main.tex from the committed result files, so that the
# numbers in the paper are not typed by hand. Exceptions are listed in the paper's
# "Reproducing the results" section: the values in TYPED below.
#
# Inputs (relative to the project folder):
#   hw8_experiments/hw8_results_20260210_202355/csv_output/   the original run's training logs and test results
#   hw8_experiments/unet_skip_study_20261111/                 summary.csv, units/*/result.json, DONE.json
#
# Outputs (in paper/): numbers.tex and table_models.tex, table_same.tex, table_copy.tex, table_study.tex
#
# Usage (from the project folder or from paper/):
#     python paper/make_numbers.py

import csv
import json
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
ORIG = ROOT / "hw8_experiments/hw8_results_20260210_202355/csv_output"
STUDY = ROOT / "hw8_experiments/unet_skip_study_20261111"

# Typed. These come from a re-evaluation of the saved models that is not stored in this
# repository, or from the model definitions.
TYPED = {
    "id_orig": "97.4",        # nearest-neighbor classifier accuracy on real test digits (%)
    "id_ae": "82.0",          # on the autoencoder's outputs
    "id_vae": "82.8",         # on the VAE's outputs, sampled latent (as originally scored)
    "id_vae_mean": "83.9",    # on the VAE's outputs, decoded from the mean latent
    "id_unet": "97.1",        # on the saved UNet's outputs, clean input
    "ae4_to_9": "64",         # share of the autoencoder's outputs for true 4s that the classifier reads as 9 (%)
    "probe_unet": "94",       # linear recovery of the input's pixel variance from the UNet's 4,096 middle values (%, at least)
    "probe_code": "4.5",      # and from the autoencoder's 2 code values (%, at least; R^2 0.0453)
    "knn_ae": "82.7", "knn_vae": "83.9",     # 10-nearest-neighbor accuracy of the 2-value codes (%)
    "sil_ae": "0.14", "sil_vae": "0.19",     # silhouette of the 2-value codes
    "rng_ae1": "$-$6.2 to 9.6", "rng_ae2": "$-$8.7 to 8.1",
    "rng_vae1": "$-$4.2 to 3.1", "rng_vae2": "$-$3.7 to 3.5",
    "dec_ae": "5,952,001",    # decoder parameters of the autoencoder (and the VAE)
    "dec_l2": "166,785",      # parameters after the 2-value layer in the 2-value UNet
    "mac_ae": "252.8", "mac_unet": "41.0",   # millions of multiply-adds per image
}

VARIANTS = [("unet_skip", "skip"), ("unet_noskip", "noskip"), ("unet_noskip_latent16", "l16"), ("unet_noskip_latent2", "l2")]
VLABEL = {"skip": "UNet with skips", "noskip": "Skip-free UNet", "l16": "16-value bottleneck", "l2": "2-value bottleneck"}
COPY = [("copy_digits (in distribution)", "digits"), ("copy_rotated 90 degrees", "rot"), ("copy_flipped left-right", "flip"),
        ("copy_shifted 6 px down-right", "shift"), ("copy_random rectangles", "rect"), ("copy_inverted (1 - x)", "inv")]
COPY_LABEL = {"digits": "Test digits", "rot": "Rotated 90$^\\circ$", "flip": "Flipped left--right",
              "shift": "Shifted 6 pixels", "rect": "Random rectangles", "inv": "Inverted ($1-x$)"}


def dec(x, places):
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(round(float(x), 10))).quantize(q, rounding=ROUND_HALF_UP))


def pct(x, places=1):
    return dec(100 * x, places)


def ceil_pct(x, places=1):
    """A percentage rounded up, for an upper bound ("within", "at most"); no decimal rounding before the ceiling."""
    q = Decimal(1).scaleb(-places)
    return str(Decimal(100 * float(x)).quantize(q, rounding=ROUND_CEILING))


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def compute():
    N = dict(TYPED)
    S = read(STUDY / "summary.csv")
    saved = {r["model"]: r for r in S if r["seed"] == "saved"}
    seeds = {}
    for r in S:
        if r["seed"] in ("42", "43", "44"):
            seeds.setdefault(r["model"], []).append(r)
    fl = lambda r, c: float(r[c])

    def put(prefix, r):
        for col, key, places in (("clean_mse_mean", "clean", 4), ("noisy30_mse_mean", "noisy", 4)):
            N[f"{prefix}_{key}"] = dec(fl(r, col), places)
            N[f"{prefix}_{key}_6"] = dec(fl(r, col), 6)
        N[f"{prefix}_psnr"] = dec(fl(r, "clean_psnr_of_mean_mse"), 2)
        N[f"{prefix}_ssim"] = dec(fl(r, "clean_ssim_standard_mean"), 4)
        N[f"{prefix}_ssim_nb"] = dec(fl(r, "clean_ssim_notebook_mean"), 4)
        N[f"{prefix}_params"] = f"{int(r['params']):,}"
        for c, k in COPY:
            N[f"{prefix}_copy_{k}"] = dec(fl(r, c), 4 if k == "inv" else 5)

    put("ae", saved["AutoEncoder"])
    put("vae", saved["VAE"])
    put("un", saved["UNet_NoSkip_saved"])
    N["ae_noisy_psnr"] = dec(fl(saved["AutoEncoder"], "noisy30_psnr_of_mean_mse"), 2)
    mean = {}
    for name, v in VARIANTS:
        rows = seeds[name]
        assert len(rows) == 3
        for col, key, places in (("clean_mse_mean", "clean", 4), ("noisy30_mse_mean", "noisy", 4)):
            vals = [fl(r, col) for r in rows]
            N[f"{v}_{key}"] = dec(np.mean(vals), 4)
            N[f"{v}_{key}_6"] = dec(np.mean(vals), 6)
            N[f"{v}_{key}_lo_6"], N[f"{v}_{key}_hi_6"] = dec(min(vals), 6), dec(max(vals), 6)
            N[f"{v}_{key}_lo"], N[f"{v}_{key}_hi"] = dec(min(vals), 4), dec(max(vals), 4)
            mean[(v, key)] = float(np.mean(vals))
        N[f"{v}_psnr"] = dec(np.mean([fl(r, "clean_psnr_of_mean_mse") for r in rows]), 2)
        ss = [fl(r, "clean_ssim_standard_mean") for r in rows]
        N[f"{v}_ssim"] = dec(np.mean(ss), 4)
        N[f"{v}_ssim_lo"], N[f"{v}_ssim_hi"] = dec(min(ss), 4), dec(max(ss), 4)
        N[f"{v}_params"] = f"{int(rows[0]['params']):,}"
        for c, k in COPY:
            vals = [fl(r, c) for r in rows]
            pl = 4 if k == "inv" else 5
            N[f"{v}_copy_{k}"] = dec(np.mean(vals), pl)
            N[f"{v}_copy_{k}_lo"], N[f"{v}_copy_{k}_hi"] = dec(min(vals), pl), dec(max(vals), pl)
        N[f"{v}_train"] = dec(np.mean([fl(r, "final_train_loss") for r in rows]), 6)
    # ratios
    sk = {r["seed"]: fl(r, "clean_mse_mean") for r in seeds["unet_skip"]}
    ns = {r["seed"]: fl(r, "clean_mse_mean") for r in seeds["unet_noskip"]}
    ratios = [ns[s] / sk[s] for s in ("42", "43", "44")]
    N["skip_ratio_lo"], N["skip_ratio_hi"] = dec(min(ratios), 2), dec(max(ratios), 2)
    N["skip_ratio_mean"] = dec(mean[("noskip", "clean")] / mean[("skip", "clean")], 2)
    N["skip_gap_ranges"] = dec(min(ns.values()) - max(sk.values()), 5)
    N["skip_noise_pct"] = pct(1 - mean[("skip", "noisy")] / mean[("noskip", "noisy")], 0)
    N["skip_noise_ratio_mean"] = dec(mean[("noskip", "noisy")] / mean[("skip", "noisy")], 2)
    N["bn16_ratio"] = dec(mean[("l16", "clean")] / mean[("noskip", "clean")], 2)
    N["bn2_ratio"] = dec(mean[("l2", "clean")] / mean[("l16", "clean")], 2)
    N["bn_total_ratio"] = dec(mean[("l2", "clean")] / mean[("noskip", "clean")], 1)
    ae = fl(saved["AutoEncoder"], "clean_mse_mean")
    vae_mean = fl(saved["VAE"], "clean_mse_mean")
    un = fl(saved["UNet_NoSkip_saved"], "clean_mse_mean")
    l2 = {r["seed"]: fl(r, "clean_mse_mean") for r in seeds["unet_noskip_latent2"]}
    N["l2_vs_ae_pct"] = pct(mean[("l2", "clean")] / ae - 1, 0)
    N["l2_vs_ae_lo"] = pct(min(l2.values()) / ae - 1, 1)
    N["l2_vs_ae_hi"] = pct(max(l2.values()) / ae - 1, 1)
    N["l2_vs_vae_pct"] = pct(mean[("l2", "clean")] / vae_mean - 1, 0)
    N["ae_over_noskip_mean"] = dec(ae / mean[("noskip", "clean")], 1)
    N["ae_over_skip_mean"] = dec(ae / mean[("skip", "clean")], 1)
    N["ae_over_un"] = dec(ae / un, 1)
    N["vae_over_un"] = dec(vae_mean / un, 1)
    N["ae_over_un_noisy"] = dec(fl(saved["AutoEncoder"], "noisy30_mse_mean") / fl(saved["UNet_NoSkip_saved"], "noisy30_mse_mean"), 1)
    N["ae_noisy_rise"] = pct(fl(saved["AutoEncoder"], "noisy30_mse_mean") / ae - 1, 0)
    N["vae_noisy_rise"] = pct(fl(saved["VAE"], "noisy30_mse_mean") / vae_mean - 1, 0)
    N["un_vs_noisy30_orig"] = dec(fl(saved["UNet_NoSkip_saved"], "noisy30_mse_mean"), 4)
    N["un_noisy_over_clean"] = dec(fl(saved["UNet_NoSkip_saved"], "noisy30_mse_mean") / un, 2)
    # saved UNet is inside the retrained skip-free ranges
    N["un_inside_clean"] = "yes" if min(ns.values()) <= un <= max(ns.values()) else "no"
    # copy tests: 2-value UNet against the autoencoder on the five transformed inputs (rotated, flipped,
    # shifted, rectangles, inverted), from the raw values; "within" bounds round up
    ae_cp = {k: fl(saved["AutoEncoder"], c) for c, k in COPY}
    l2_rows = seeds["unet_noskip_latent2"]
    diffs = [abs(np.mean([fl(r, c) for r in l2_rows]) / ae_cp[k] - 1) for c, k in COPY[1:]]
    N["copy_l2_ae_max_pct"] = pct(max(diffs), 0)
    N["copy_l2_ae_max_pct1"] = ceil_pct(max(diffs), 1)
    # the same, seed by seed
    sdiffs = [abs(fl(r, c) / ae_cp[k] - 1) for r in l2_rows for c, k in COPY[1:]]
    N["copy_l2_ae_seed_max_pct"] = ceil_pct(max(sdiffs), 1)
    assert float(N["copy_l2_ae_max_pct1"]) >= 100 * max(diffs) and float(N["copy_l2_ae_seed_max_pct"]) >= 100 * max(sdiffs)
    # standard SSIM: seeds at which the skip-free UNet scores higher than the UNet with skips
    ssk = {r["seed"]: fl(r, "clean_ssim_standard_mean") for r in seeds["unet_skip"]}
    ssn = {r["seed"]: fl(r, "clean_ssim_standard_mean") for r in seeds["unet_noskip"]}
    N["ssim_noskip_higher_n"] = str(sum(ssn[q] > ssk[q] for q in ssk))
    # original run
    perf = {r["model"]: r for r in read(ORIG / "performance_results.csv")}
    N["orig_ae_mse"] = dec(fl(perf["AutoEncoder"], "mse_mean"), 4)
    N["orig_vae_mse"] = dec(fl(perf["VAE"], "mse_mean"), 4)
    N["orig_un_mse"] = dec(fl(perf["UNet_NoSkip"], "mse_mean"), 4)
    N["orig_un_mse_6"] = dec(fl(perf["UNet_NoSkip"], "mse_mean"), 6)
    N["orig_ae_psnr"] = dec(fl(perf["AutoEncoder"], "psnr_mean"), 2)
    N["orig_vae_psnr"] = dec(fl(perf["VAE"], "psnr_mean"), 2)
    N["orig_un_psnr"] = dec(fl(perf["UNet_NoSkip"], "psnr_mean"), 2)
    N["orig_ratio"] = dec(fl(perf["AutoEncoder"], "mse_mean") / fl(perf["UNet_NoSkip"], "mse_mean"), 1)
    N["orig_vae_rise"] = pct(fl(perf["VAE"], "mse_mean") / fl(perf["AutoEncoder"], "mse_mean") - 1)
    N["vae_mean_rise"] = pct(vae_mean / ae - 1)
    N["vae_sampling_share"] = pct((fl(perf["VAE"], "mse_mean") - vae_mean) / (fl(perf["VAE"], "mse_mean") - ae), 0)
    N["param_ratio"] = dec(int(perf["AutoEncoder"]["parameters"]) / int(perf["UNet_NoSkip"]["parameters"]), 1)
    N["ae_params_orig"] = f"{int(perf['AutoEncoder']['parameters']):,}"
    N["vae_params_orig"] = f"{int(perf['VAE']['parameters']):,}"
    N["narrow_over_pixels"] = dec(4096 / (32 * 32), 1)
    N["narrow_over_orig"] = dec(4096 / (28 * 28), 1)
    N["compress_ae"] = f"{(32 * 32) // 2}"
    # training logs
    lg = {k: read(ORIG / f"{f}_training.csv") for k, f in (("ae", "autoencoder"), ("vae", "vae"), ("un", "unet_noskip"))}
    for k, rows in lg.items():
        L = [float(r["loss"]) for r in rows]
        N[f"{k}_ep1"], N[f"{k}_ep20"] = dec(L[0], 4), dec(L[-1], 4)
        N[f"{k}_ep19"] = dec(L[18], 4)
        N[f"{k}_last10"] = pct(1 - L[19] / L[9])
    N["vae_ep1_loss"], N["vae_ep20_loss"] = dec(float(lg["vae"][0]["loss"]), 2), dec(float(lg["vae"][-1]["loss"]), 2)
    N["vae_kl1"], N["vae_kl20"] = dec(float(lg["vae"][0]["kl_loss"]), 2), dec(float(lg["vae"][-1]["kl_loss"]), 2)
    N["vae_rec1"], N["vae_rec20"] = dec(float(lg["vae"][0]["recon_loss"]), 1), dec(float(lg["vae"][-1]["recon_loss"]), 1)
    N["epochs"] = str(len(lg["ae"]))
    # study run size
    done = json.load(open(STUDY / "DONE.json"))
    N["study_units"] = str(done["units_total"])
    N["study_seconds"] = f"{round(done['wall_seconds_this_start']):,}"
    N["study_minutes"] = dec(done["wall_seconds_this_start"] / 60, 0)
    # study training losses over the last ten epochs (mean over seeds)
    for name, v in VARIANTS:
        L = np.mean([json.load(open(STUDY / "units" / f"{name}_seed{s}" / "result.json"))["train"]["losses"] for s in (42, 43, 44)], axis=0)
        N[f"{v}_last10"] = pct(1 - L[19] / L[9])
    N["last10_lo"] = pct(min(float(N[f"{v}_last10"]) for _, v in VARIANTS) / 100)
    N["last10_hi"] = pct(max(float(N[f"{v}_last10"]) for _, v in VARIANTS) / 100)
    return (N,)


def tex_row(cells):
    return " & ".join(cells) + " \\\\"


def tables(N):
    T = {}
    rows = ["\\begin{tabular}{lrrl}", "\\toprule", "Model & Parameters & Narrowest layer & Output \\\\", "\\midrule"]
    rows += [tex_row(["Autoencoder", N["ae_params"], "2 values", "sigmoid"]),
             tex_row(["VAE", N["vae_params"], "2 values", "sigmoid"]),
             tex_row(["Skip-free UNet (saved)", N["un_params"], "4,096 values", "SiLU"]),
             tex_row(["UNet with skips", N["skip_params"], "4,096 values (main path)", "SiLU"]),
             tex_row(["16-value bottleneck UNet", N["l16_params"], "16 values", "SiLU"]),
             tex_row(["2-value bottleneck UNet", N["l2_params"], "2 values", "SiLU"])]
    T["table_models.tex"] = "\n".join(rows + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    rows = ["\\begin{tabular}{lrrrr}", "\\toprule", "Model & Clean MSE & 30\\% noise MSE & Clean PSNR$^{\\mathrm{a}}$ & Clean SSIM (standard) \\\\", "\\midrule"]
    rows += [tex_row(["Autoencoder", N["ae_clean"], N["ae_noisy"], N["ae_psnr"], N["ae_ssim"]]),
             tex_row(["VAE (mean latent)", N["vae_clean"], N["vae_noisy"], N["vae_psnr"], N["vae_ssim"]]),
             tex_row(["Skip-free UNet (saved)", N["un_clean_6"], N["un_noisy_6"], N["un_psnr"], N["un_ssim"]])]
    T["table_same.tex"] = "\n".join(rows + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    cols = [("ae", "Autoencoder"), ("vae", "VAE"), ("un", "Saved UNet"), ("skip", "With skips"), ("noskip", "Skip-free"), ("l16", "16-value"), ("l2", "2-value")]
    rows = ["\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule", "Input & " + " & ".join(c for _, c in cols) + " \\\\", "\\midrule"]
    for _, k in COPY:
        rows.append(tex_row([COPY_LABEL[k]] + [N[f"{p}_copy_{k}"] for p, _ in cols]))
    T["table_copy.tex"] = "\n".join(rows + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    rows = ["\\begin{tabular}{lrrrr}", "\\toprule", "Model & Clean MSE (range) & 30\\% noise MSE (range) & Clean PSNR$^{\\mathrm{a}}$ & Clean SSIM, standard (range) \\\\", "\\midrule"]
    rows.append(tex_row(["Autoencoder (reference)", N["ae_clean_6"], N["ae_noisy_6"], N["ae_psnr"], N["ae_ssim"]]))
    for _, v in VARIANTS:
        rows.append(tex_row([VLABEL[v], f"{N[v + '_clean_6']} ({N[v + '_clean_lo_6']}--{N[v + '_clean_hi_6']})", f"{N[v + '_noisy_6']} ({N[v + '_noisy_lo_6']}--{N[v + '_noisy_hi_6']})", N[v + "_psnr"],
                             f"{N[v + '_ssim']} ({N[v + '_ssim_lo']}--{N[v + '_ssim_hi']})"]))
    T["table_study.tex"] = "\n".join(rows + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    return T


def main():
    N = compute()[0]
    T = tables(N)
    lines = ["% Generated by make_numbers.py. Do not edit."]
    for k in sorted(N):
        name = "".join(c for c in k if c.isalnum() or c == "_")
        lines.append(f"\\expandafter\\def\\csname n@{name}\\endcsname{{{N[k]}}}")
    lines.append("\\newcommand{\\N}[1]{\\csname n@#1\\endcsname}")
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n")
    for fn, t in T.items():
        (PAPER / fn).write_text(t)


if __name__ == "__main__":
    main()
