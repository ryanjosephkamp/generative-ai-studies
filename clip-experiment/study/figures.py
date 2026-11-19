"""
figures.py - the study's figures, from the tables and scores the other stages write.

1. Explainer: one photo as CLIP sees it (the 224-pixel center crop), its four
   captions, and one fixed-distractor and one near-miss set with ViT-L/14
   (LAION-2B) probabilities.
2. Top-1 rate against level, one line per model, with 95% intervals, one panel
   per arm (fixed, far, far5, near).
3. Where the margin comes from: the true caption's logit and the best
   distractor's logit by level, per model and arm.
4. Paired level differences in logit margin and top-1 rate, by model, plain and
   padded, with the named-L3 sensitivity; fixed, far, and near arms.
5. Calibration where accuracy is below the ceiling (reliability diagrams), and
   null-set confidence and top-minus-second gap against the real sets' margin,
   at K = 5 (far5 and near).
6. Replication: original against rewritten captions on OpenAI's ViT-L/14 (wins and
   mean probability by position). The original positions were written to run
   from most to least accurate; the rewritten ones are L4, L2, and L1 (true)
   and three false captions.
7. Temperature: mean probability by position at logit scales 100, 50, 25, and 10,
   from the original run's logged probabilities.

Intervals are 95% bootstrap intervals over photos, conditional on this set of
photos and captions. Each figure is written as PNG and PDF to <out>/figures/.
"""

import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'
MODEL_COLORS = {'laion-b32': '#2a78d6', 'laion-l14': '#eb6834', 'openai-l14': '#1baf7a'}
LEVEL_NAMES = {'L1': 'L1 superordinate', 'L2': 'L2 basic', 'L3': 'L3 subordinate', 'L4': 'L4 attribute'}
ARM_TITLES = {'fixed': 'Fixed distractors (K = 10, same false captions at every level)',
              'far': 'Far, level-matched distractors (K = 10)',
              'far5': 'Far, level-matched distractors (K = 5)',
              'near': 'Near misses (K = 5, hand-written)'}

plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'axes.edgecolor': MUTED,
    'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'figure.dpi': 100, 'savefig.dpi': 200, 'lines.linewidth': 1.6, 'lines.markersize': 6,
    'font.family': 'DejaVu Sans',
})


def _save(fig, out_dir, name, log):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(out_dir, f'{name}.{ext}'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    log(f'figure: {name}')


def center_crop(path, size=224):
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert('RGB')
        w, h = im.size
        s = size / min(w, h)
        im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
        w, h = im.size
        left, top = (w - size) // 2, (h - size) // 2
        return im.crop((left, top, left + size, top + size))


def fig1_explainer(cfg, photos, photo_dir, out, fig_dir, log):
    import candidates
    import score
    strings, sets = candidates.load(os.path.join(out, 'candidates'))
    draws = score.load_draws(os.path.join(out, 'scores'), 'laion-l14')
    meta = sets['meta']
    pid, level = cfg['explainer_photo'], cfg['explainer_level']
    i = [p['photo_id'] for p in photos].index(pid)
    li = cfg['levels'].index(level)
    p = photos[i]
    fig = plt.figure(figsize=(12, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1, 1], hspace=0.35, wspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(center_crop(p['path']))
    ax.set_axis_off()
    ax.set_title(f'{pid}, as CLIP sees it\n(224 x 224 center crop)', loc='center')
    ax = fig.add_subplot(gs[0, 1])
    ax.set_axis_off()
    ax.text(-0.25, 1.0, 'Four true captions, one per specificity level', fontsize=10, transform=ax.transAxes)
    for k, L in enumerate(cfg['levels']):
        text = p[L] if p[L] else '(no honest subordinate caption)'
        ax.text(-0.25, 0.8 - k * 0.2, LEVEL_NAMES[L], fontsize=9, color=INK2, transform=ax.transAxes)
        ax.text(0.12, 0.8 - k * 0.2, text, fontsize=10, color=INK, transform=ax.transAxes)
    from candidates import ARMS
    for col, arm in enumerate(['fixed', 'near']):
        arm_i = ARMS.index(arm)
        ax = fig.add_subplot(gs[1, col])
        sel = np.flatnonzero((meta[:, 0] == i) & (meta[:, 1] == li) & (meta[:, 2] == arm_i) & (meta[:, 3] == 0))
        if not len(sel):
            ax.set_axis_off()
            continue
        r = sel[0]
        K = meta[r, 5]
        logits = draws['plain_logits'][r, :K]
        prob = np.exp(logits - logits.max())
        prob /= prob.sum()
        labels = [strings[c].replace('a photo of ', '').rstrip('.') for c in sets['cand'][r, :K]]
        order = np.argsort(prob)
        colors = [MODEL_COLORS['laion-l14'] if j == 0 else '#c9c8c2' for j in order]
        ax.barh(range(K), prob[order], color=colors, height=0.7)
        ax.set_yticks(range(K))
        ax.set_yticklabels([labels[j] + ('  (true)' if j == 0 else '') for j in order], fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_xlabel('probability, ViT-L/14 (LAION-2B)')
        ax.grid(axis='y', visible=False)
        title = (f'Fixed-distractor set, {level}, K = {K}:\nL2 captions from other categories, same at every level'
                 if arm == 'fixed' else f'Near-miss set, {level}, K = {K}:\nfour hand-written near misses')
        ax.set_title(title, loc='left', fontsize=9)
        for y, j in enumerate(order):
            label = f'{prob[j]:.0%}' if prob[j] >= 0.005 else '<1%'
            if prob[j] > 0.85:
                ax.text(prob[j] - 0.01, y, label, va='center', ha='right', fontsize=7, color='white')
            else:
                ax.text(prob[j] + 0.01, y, label, va='center', fontsize=7, color=INK2)
    _save(fig, fig_dir, 'fig1_explainer', log)


def _model_label(cfg, key):
    return cfg['model_by_key'][key]['label'] if key in cfg['model_by_key'] else key


def _level_means(out):
    lm = pd.read_csv(os.path.join(out, 'tables', 'level_means.csv'))
    return lm[lm.subset == 'all'] if 'subset' in lm else lm


def fig2_top1(cfg, out, fig_dir, models, log):
    lm = _level_means(out)
    pp = pd.read_csv(os.path.join(out, 'scores', 'per_photo.csv'))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey=True)
    for ax, arm in zip(axes.ravel(), ['fixed', 'far', 'far5', 'near']):
        levels = cfg['levels'] if arm != 'near' else cfg['near_levels']
        x = np.arange(len(levels))
        for k, m in enumerate(models):
            d = lm[(lm.model == m) & (lm.arm == arm) & (lm.variant == 'plain') & (lm.metric == 'top1')].set_index('level').reindex(levels)
            ax.errorbar(x + (k - 1) * 0.08, d['mean'], yerr=[d['mean'] - d['lo'], d.hi - d['mean']],
                        color=MODEL_COLORS[m], marker='o', capsize=3, label=_model_label(cfg, m))
        g = pp[(pp.model == models[0]) & (pp.arm == arm) & (pp.variant == 'plain')]
        ax.plot(x, [float((1 / g[g.level == L].K).mean()) for L in levels], ls='--', color=MUTED, lw=1, label='chance')
        ns = [int((g.level == L).sum()) for L in levels]
        ax.set_xticks(x)
        ax.set_xticklabels([f'{L}\nn = {n}' for L, n in zip(levels, ns)])
        ax.set_ylim(0, 1.02)
        ax.set_title(ARM_TITLES[arm], loc='left', fontsize=9)
    axes[0, 0].set_ylabel('top-1 rate')
    axes[1, 0].set_ylabel('top-1 rate')
    axes[1, 1].legend(loc='lower right', fontsize=8)
    fig.suptitle('Top-1 rate by caption level, plain captions, 95% bootstrap intervals', x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, fig_dir, 'fig2_top1_by_level', log)


def fig3_margin(cfg, out, fig_dir, models, log):
    """True-caption logit and best-distractor logit by level: the two parts of the margin."""
    lm = _level_means(out)
    styles = {'fixed': ('-', 'o'), 'far': ('--', 's'), 'near': (':', '^')}
    fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 4.4), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), models):
        levels = cfg['levels']
        x = np.arange(len(levels))
        d = lm[(lm.model == m) & (lm.arm == 'fixed') & (lm.variant == 'plain') & (lm.metric == 'true_logit')].set_index('level').reindex(levels)
        ax.errorbar(x, d['mean'], yerr=[d['mean'] - d['lo'], d.hi - d['mean']], color=MODEL_COLORS[m], marker='o',
                    capsize=3, lw=2, label='true caption (every arm)')
        for arm, (ls, mk) in styles.items():
            d = lm[(lm.model == m) & (lm.arm == arm) & (lm.variant == 'plain') & (lm.metric == 'best_distractor_logit')].set_index('level').reindex(levels)
            ax.errorbar(x, d['mean'], yerr=[d['mean'] - d['lo'], d.hi - d['mean']], color=INK2, ls=ls, marker=mk,
                        mfc='white', capsize=2, lw=1.2, label=f'best distractor, {arm} arm')
        ax.set_xticks(x)
        ax.set_xticklabels(levels)
        ax.set_title(_model_label(cfg, m), loc='left')
    np.atleast_1d(axes)[0].set_ylabel('mean logit, s x cosine')
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle('The margin is the gap between the true caption (colored) and the best distractor (gray); '
                 'plain captions', x=0.01, ha='left', fontsize=9.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    _save(fig, fig_dir, 'fig3_margin_decomposition', log)


def fig4_contrasts(cfg, out, fig_dir, models, log):
    con_all = pd.read_csv(os.path.join(out, 'tables', 'contrasts.csv'))
    con = con_all[con_all.subset == 'all']
    sens = con_all[(con_all.subset == 'without named L3') & (con_all.variant == 'plain')]
    small, large = cfg['size_contrast']['small'], cfg['size_contrast']['large']
    inter = f'{large} minus {small}'
    rows_models = models + [inter]
    arms = ['fixed', 'far', 'near']
    fig, axes = plt.subplots(len(arms), 2, figsize=(12, 4.6 * len(arms)))
    for r, arm in enumerate(arms):
        for c, metric in enumerate(['logit_margin', 'top1']):
            ax = axes[r, c]
            yt, yl = [], []
            y = 0
            for hi, lo in cfg['contrasts']:
                cname = f'{hi}-{lo}'
                found = False
                for m in rows_models:
                    sel = con[(con.model == m) & (con.arm == arm) & (con.contrast == cname) & (con.metric == metric)]
                    if sel.empty:
                        continue
                    found = True
                    color = MODEL_COLORS.get(m, INK)
                    for variant, mk, dy in [('plain', 'o', -0.22), ('padded', 's', 0.22)]:
                        d = sel[sel.variant == variant]
                        if d.empty:
                            continue
                        d = d.iloc[0]
                        ax.errorbar(d['mean'], y + dy, xerr=[[d['mean'] - d['lo']], [d['hi'] - d['mean']]], fmt=mk,
                                    color=color, mfc=color if variant == 'plain' else 'white', mec=color,
                                    capsize=2, ms=5, lw=1.2)
                        if d['primary'] and bool(d['holm_significant']):
                            ax.text(d['hi'], y + dy, ' *', va='center', fontsize=10, color=INK)
                    d = sens[(sens.model == m) & (sens.arm == arm) & (sens.contrast == cname) & (sens.metric == metric)]
                    if not d.empty:
                        d = d.iloc[0]
                        ax.errorbar(d['mean'], y, xerr=[[d['mean'] - d['lo']], [d['hi'] - d['mean']]], fmt='^',
                                    color=color, mfc='white', mec=color, capsize=2, ms=5, lw=0.9, alpha=0.8)
                    lab = 'L/14 - B/32, LAION-2B (size)' if m == inter else _model_label(cfg, m)
                    n_label = f'n = {int(sel.iloc[0]["n"])}'
                    if not d.empty:  # the without-named-L3s point on this row has its own n
                        n_label += f'; {int(d["n"])} without named L3s'
                    yt.append(y)
                    yl.append(f'{cname}  {lab}  ({n_label})')
                    y += 1
                if found:
                    y += 0.6
            ax.axvline(0, color=MUTED, lw=0.8)
            ax.set_yticks(yt)
            ax.set_yticklabels(yl, fontsize=7.5)
            ax.set_ylim(y - 0.4, -0.6)
            ax.grid(axis='y', visible=False)
            ax.set_xlabel('difference in mean logit margin' if metric == 'logit_margin' else 'difference in top-1 rate')
            ax.set_title(f'{ARM_TITLES[arm]}: {"logit margin" if metric == "logit_margin" else "top-1 rate"}',
                         loc='left', fontsize=9)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='o', color=INK, mfc=INK, ls='', label='plain captions'),
               Line2D([], [], marker='s', color=INK, mfc='white', ls='', label='padded to L4 length (the L4 true caption is never padded)'),
               Line2D([], [], marker='^', color=INK, mfc='white', ls='', label='plain, without named L3s'),
               Line2D([], [], marker='', ls='', label='* p < 0.05 after Holm (18 tests: fixed arm, logit margin)')]
    fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle('Paired level differences (higher level minus lower), 95% bootstrap intervals over photos, '
                 'conditional on these photos and captions', x=0.01, ha='left', fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    _save(fig, fig_dir, 'fig4_level_differences', log)


def fig5_calibration(cfg, out, fig_dir, models, log):
    rel = pd.read_csv(os.path.join(out, 'tables', 'reliability.csv'))
    cal = pd.read_csv(os.path.join(out, 'tables', 'calibration.csv'))
    lm = _level_means(out)
    levels = cfg['near_levels']
    fig, axes = plt.subplots(len(models), len(levels) + 1, figsize=(3.2 * (len(levels) + 1), 3.1 * len(models)))
    axes = np.atleast_2d(axes)
    for r, m in enumerate(models):
        for c, L in enumerate(levels):
            ax = axes[r, c]
            s = cal[(cal.model == m) & (cal.arm == 'near') & (cal.level == L)]
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            if r == 0:
                ax.set_title(f'Near misses, {LEVEL_NAMES[L]}', loc='left', fontsize=9)
            if c == 0:
                ax.set_ylabel(f'{_model_label(cfg, m)}\naccuracy (top-1)')
            if r == len(models) - 1:
                ax.set_xlabel('confidence (top probability)')
            if s.empty or not bool(s.iloc[0].measured):
                acc = float(s.iloc[0].accuracy) if not s.empty else float('nan')
                ax.text(0.5, 0.5, f'accuracy {acc:.2f}:\ntoo easy to measure', ha='center', va='center',
                        transform=ax.transAxes, fontsize=8, color=INK2)
                continue
            s = s.iloc[0]
            ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls='--')
            for scaling, mk, face in [('own scale', 'o', MODEL_COLORS[m]), ('temperature scaled', 's', 'white')]:
                d = rel[(rel.model == m) & (rel.arm == 'near') & (rel.level == L) & (rel.scaling == scaling)]
                ax.plot(d.confidence, d.accuracy, marker=mk, color=MODEL_COLORS[m], mfc=face, ms=4, lw=1.2, label=scaling)
            ax.text(0.03, 0.97, f"accuracy {s.accuracy:.2f}\nECE {s.ece:.2f} [{s.ece_lo:.2f}, {s.ece_hi:.2f}]\n"
                    f"scaled {s.ece_ts:.2f}; n = {int(s.photos)}", transform=ax.transAxes, va='top', fontsize=7.5, color=INK2)
            if r == 0 and c == 0:
                ax.legend(loc='lower right', fontsize=7)
        ax = axes[r, -1]
        for arm, ls in [('far5', '-'), ('near', '--')]:
            lv = cfg['levels'] if arm == 'far5' else levels
            x = [cfg['levels'].index(L) for L in lv]
            real = lm[(lm.model == m) & (lm.arm == arm) & (lm.variant == 'plain') & (lm.metric == 'logit_margin')].set_index('level').reindex(lv)
            null = lm[(lm.model == m) & (lm.arm == arm) & (lm.variant == 'plain') & (lm.metric == 'null_top_gap')].set_index('level').reindex(lv)
            ax.plot(x, real['mean'], ls=ls, color=MODEL_COLORS[m], marker='o', ms=4, label=f'{arm}: true margin')
            ax.errorbar(x, null['mean'], yerr=[null['mean'] - null['lo'], null.hi - null['mean']], ls=ls, color=INK2,
                        marker='x', ms=5, capsize=2, label=f'{arm}: null top-minus-second gap')
        ax.set_xticks(range(len(cfg['levels'])))
        ax.set_xticklabels(cfg['levels'])
        ax.set_ylim(bottom=0)
        if r == 0:
            ax.set_title('K = 5: true margin vs null gap (logits)', loc='left', fontsize=9)
            ax.legend(loc='upper left', fontsize=6.5)
    fig.suptitle(f"Calibration where accuracy is at most {cfg['calibration_max_accuracy']}, at the model's own scale "
                 "and after 5-fold temperature scaling; 10 equal-mass bins", x=0.01, ha='left', fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, fig_dir, 'fig5_calibration', log)


def fig6_replication(cfg, out, fig_dir, log):
    s = pd.read_csv(os.path.join(out, 'scores', 'ladder_summary.csv'))
    rep = json.load(open(os.path.join(out, 'tables', 'replication_summary.json')))
    orig = s[s.source == 'original captions, logged run'].set_index('position')
    new = s[(s.model == cfg['replication_model']) & (s.source != 'original captions, logged run')].set_index('position')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(1, 7)
    for ax, col, ylab in [(axes[0], 'wins', 'photos won'), (axes[1], 'mean_prob', 'mean probability')]:
        ax.bar(x - 0.19, orig[col], width=0.36, color='#c9c8c2',
               label=f'original captions ({int(orig.photos.iloc[0])} photos, logged run):\nwritten from most to least accurate')
        ax.bar(x + 0.19, new[col], width=0.36, color=MODEL_COLORS['openai-l14'],
               label=f'rewritten captions ({int(new.photos.iloc[0])} photos):\n1 to 3 true (L4, L2, L1), 4 to 6 false')
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in x])
        ax.set_xlabel('caption position')
        ax.set_ylabel(ylab)
        ax.grid(axis='x', visible=False)
    axes[0].legend(fontsize=7.5, loc='upper right')
    axes[0].set_title('Wins by position', loc='left')
    axes[1].set_title('Mean probability by position', loc='left')
    fig.suptitle(f"Six-position design, OpenAI ViT-L/14. Rerun of the original reproduces the log to "
                 f"{rep['max_abs_prob_diff']:.1e}; winners match {rep['winners_matching']}/{rep['photos']}.",
                 x=0.01, ha='left', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, fig_dir, 'fig6_replication', log)


def fig7_temperature(cfg, out, fig_dir, log):
    t = pd.read_csv(os.path.join(out, 'tables', 'temperature_original_log.csv'))
    scales = cfg['temperature_scales']
    shades = ['#0d3b78', '#2a78d6', '#7aaee8', '#bcd6f4'][:len(scales)]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for s, color in zip(scales, shades):
        d = t[t.scale == s].sort_values('position')
        same = int(d.winners_same_as_scale_100.iloc[0])
        ax.plot(d.position, d.mean_prob, marker='o', color=color, label=f'scale {s} (winners same as at 100: {same}/100)')
    ax.set_xticks(range(1, 7))
    ax.set_xlabel('original caption position (1 = written as most accurate)')
    ax.set_ylabel('mean probability')
    ax.legend(fontsize=7.5)
    ax.set_title('Original run: the same scores at lower logit scales', loc='left')
    _save(fig, fig_dir, 'fig7_temperature', log)


def run(cfg, photos, photo_dir, out, log=print):
    for p in photos:
        p.setdefault('path', os.path.join(photo_dir, p['file']))
    fig_dir = os.path.join(out, 'figures')
    pp = pd.read_csv(os.path.join(out, 'scores', 'per_photo.csv'))
    models = [m['key'] for m in cfg['models'] if m['key'] in set(pp.model)]
    fig1_explainer(cfg, photos, photo_dir, out, fig_dir, log)
    fig2_top1(cfg, out, fig_dir, models, log)
    fig3_margin(cfg, out, fig_dir, models, log)
    fig4_contrasts(cfg, out, fig_dir, models, log)
    fig5_calibration(cfg, out, fig_dir, models, log)
    if os.path.exists(os.path.join(out, 'tables', 'replication_summary.json')):
        fig6_replication(cfg, out, fig_dir, log)
    fig7_temperature(cfg, out, fig_dir, log)
