"""
stats.py - intervals, tests, and calibration.

- Bootstrap over photos, stratified by category (each resample keeps every
  category's photo count), `bootstrap` resamples. Every mean and every paired
  difference gets a 95% percentile interval. A two-sided bootstrap p-value for
  a difference is 2 * min(share of resamples <= 0, share >= 0), with the +1
  correction, (count + 1) / (B + 1), so the smallest possible value is
  2 / (B + 1); where that floor binds, the adjusted value is reported as a
  bound (p_report), not a point value.
- The intervals are conditional on this set of photos and captions: photos are
  resampled, but the caption pool the distractors come from is not, and the
  distractors of one photo are other study photos' captions.
- Primary contrasts: L2 - L1, L3 - L2, and L4 - L3 in mean logit margin in the
  fixed-distractor arm (the same false captions at every level, so the margin
  changes only through the true caption), for each primary model (the two
  LAION-2B models), plain and padded (12), plus the size interaction (ViT-L/14
  minus ViT-B/32, both LAION-2B) for each contrast and variant (6). Holm's
  correction runs over those 18. Everything else (top-1 rate and the other
  measures, the far, far5, and near arms, OpenAI's ViT-L/14) is reported with
  plain intervals and is not tested. A size interaction whose interval covers
  zero means a size difference was not detected, not that there is none.
- Named-L3 sensitivity: the contrasts that involve L3 are repeated on the
  photos whose L3 is not a named place, product, or object (subset
  'without named L3'); these are reported, not tested.
- Set size: the near arm (K = 5) is compared with the far arm at the same K
  (far5), paired by photo and level.
- Calibration (plain sets): confidence = top probability, correct = the true
  caption ranks first. Measured only in cells whose accuracy is at most
  calibration_max_accuracy; above that nearly every answer is right at a
  confidence near 1, and ECE and a fitted temperature say nothing. Where
  measured: ECE with 10 equal-mass bins (bin edges from all sets of the cell),
  top-label Brier score, and reliability bins, at the model's own logit scale
  and after temperature scaling fitted by 5-fold cross-validation over photos
  (stratified by category); the fitted temperature divides the logits, so it
  changes confidence but never the ranking. A fitted temperature on the
  optimizer's bound is not reported. ECE intervals resample photos with the
  bin edges held fixed.
"""

import zlib

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

TEMP_BOUND = 4.0  # the temperature is searched over exp(-4) to exp(4)


class Bootstrap:
    def __init__(self, B, seed):
        self.B, self.seed, self.cache = B, seed, {}

    def indices(self, photo_ids, categories):
        """B x n resample indices into the given photo list, stratified by category (cached per photo set)."""
        key = tuple(photo_ids)
        if key not in self.cache:
            rng = np.random.default_rng([self.seed, zlib.crc32('|'.join(photo_ids).encode())])
            cats = np.asarray(categories)
            idx = np.empty((self.B, len(photo_ids)), dtype=np.int32)
            col = 0
            for c in sorted(set(categories)):
                members = np.flatnonzero(cats == c)
                idx[:, col:col + len(members)] = members[rng.integers(0, len(members), size=(self.B, len(members)))]
                col += len(members)
            self.cache[key] = idx
        return self.cache[key]

    def mean(self, values, photo_ids, categories):
        v = np.asarray(values, dtype=float)
        bs = v[self.indices(photo_ids, categories)].mean(axis=1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        p = 2 * min((np.sum(bs <= 0) + 1) / (self.B + 1), (np.sum(bs >= 0) + 1) / (self.B + 1))
        return dict(n=len(v), mean=float(v.mean()), lo=float(lo), hi=float(hi), p=float(min(1.0, p)))


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def level_means(pp, boot, metrics, subset='all'):
    rows = []
    for (model, arm, variant, level), g in pp.groupby(['model', 'arm', 'variant', 'level']):
        g = g.sort_values(['category', 'photo_id'])
        for m in metrics:
            if g[m].isna().all():
                continue
            r = boot.mean(g[m].values, list(g.photo_id), list(g.category))
            rows.append(dict(subset=subset, model=model, arm=arm, variant=variant, level=level, metric=m, **r,
                             K_mean=float(g.K.mean()), K_min=int(g.K.min()), K_max=int(g.K.max())))
    return pd.DataFrame(rows)


def paired(pp, a, b, metric):
    """Per-photo values of metric at levels a and b (photos with both), aligned."""
    x = pp[pp.level == a].set_index('photo_id')
    y = pp[pp.level == b].set_index('photo_id')
    common = sorted(set(x.index) & set(y.index), key=lambda pid: (x.loc[pid, 'category'], pid))
    return x.loc[common, metric].values, y.loc[common, metric].values, common, list(x.loc[common, 'category']), x.loc[common, 'K'].values


def _contrast_rows(pp, cfg, boot, subset, contrast_list):
    rows = []
    metrics = ['logit_margin', 'true_logit', 'best_distractor_logit', 'top1', 'prob_margin', 'p_true', 'rank']
    in_family = subset == 'all'
    for (model, arm, variant), g in pp.groupby(['model', 'arm', 'variant']):
        for hi_level, lo_level in contrast_list:
            for m in metrics:
                a, b, ids, cats, K = paired(g, hi_level, lo_level, m)
                if not ids:
                    continue
                r = boot.mean(a - b, ids, cats)
                primary = (in_family and model in cfg['primary_models'] and arm == cfg['primary_arm']
                           and m in cfg['primary_metrics'])
                rows.append(dict(subset=subset, model=model, arm=arm, variant=variant, contrast=f'{hi_level}-{lo_level}',
                                 metric=m, kind='level', primary=primary, **r, K_min=int(K.min()), K_max=int(K.max()),
                                 K_mean=float(K.mean())))
    # size interaction: (large model's contrast) - (small model's contrast), per photo
    small, large = cfg['size_contrast']['small'], cfg['size_contrast']['large']
    for arm in sorted(set(pp.arm)):
        for variant in ['plain', 'padded']:
            gs = pp[(pp.model == small) & (pp.arm == arm) & (pp.variant == variant)]
            gl = pp[(pp.model == large) & (pp.arm == arm) & (pp.variant == variant)]
            if gs.empty or gl.empty:
                continue
            for hi_level, lo_level in contrast_list:
                for m in metrics:
                    a1, b1, ids1, cats1, K = paired(gl, hi_level, lo_level, m)
                    a0, b0, ids0, _, _ = paired(gs, hi_level, lo_level, m)
                    if not ids1:
                        continue
                    assert ids0 == ids1
                    r = boot.mean((a1 - b1) - (a0 - b0), ids1, cats1)
                    primary = in_family and arm == cfg['primary_arm'] and m in cfg['primary_metrics']
                    rows.append(dict(subset=subset, model=f'{large} minus {small}', arm=arm, variant=variant,
                                     contrast=f'{hi_level}-{lo_level}', metric=m, kind='size interaction',
                                     primary=primary, **r, K_min=int(K.min()), K_max=int(K.max()), K_mean=float(K.mean())))
    return rows


def contrasts(pp, cfg, boot, named_l3_ids=()):
    """Level contrasts and size interactions for all photos, and the L3 contrasts without named L3s."""
    rows = _contrast_rows(pp, cfg, boot, 'all', cfg['contrasts'])
    l3 = [c for c in cfg['contrasts'] if 'L3' in c]
    rows += _contrast_rows(pp[~pp.photo_id.isin(set(named_l3_ids))], cfg, boot, 'without named L3', l3)
    df = pd.DataFrame(rows)
    df['p_holm'] = np.nan
    fam = df.primary.values
    df.loc[fam, 'p_holm'] = holm(df.loc[fam, 'p'].values)
    df['holm_significant'] = df.p_holm < 0.05
    df['family_size'] = int(fam.sum())
    floor = 2 / (boot.B + 1)
    bound = holm_floor_bound(floor, int(fam.sum()))
    df['p_report'] = [
        ('' if not prim else (f'< {bound:g} after Holm' if p <= floor * (1 + 1e-9) else f'{ph:.3g} after Holm'))
        for prim, p, ph in zip(df.primary, df.p, df.p_holm)]
    return df


def holm_floor_bound(floor, m):
    """A round upper bound for a Holm-adjusted p-value whose raw value sits at the bootstrap floor."""
    worst = floor * m
    for b in [0.01, 0.05]:
        if worst < b:
            return b
    return 1.0


def arm_comparison(pp, boot, a='near', b='far5', metrics=('top1', 'logit_margin', 'true_logit', 'best_distractor_logit',
                                                             'top_prob', 'null_top_prob', 'null_top_gap')):
    """Arm a minus arm b, paired by photo, per model and level (plain sets)."""
    rows = []
    g = pp[pp.variant == 'plain']
    for (model, level), d in g.groupby(['model', 'level']):
        x = d[d.arm == a].set_index('photo_id')
        y = d[d.arm == b].set_index('photo_id')
        ids = sorted(set(x.index) & set(y.index), key=lambda pid: (x.loc[pid, 'category'], pid))
        if not ids:
            continue
        cats = list(x.loc[ids, 'category'])
        for m in metrics:
            r = boot.mean(x.loc[ids, m].values - y.loc[ids, m].values, ids, cats)
            rows.append(dict(model=model, level=level, comparison=f'{a} minus {b}', metric=m,
                             K_a=int(x.loc[ids, 'K'].max()), K_b=int(y.loc[ids, 'K'].max()),
                             null_K_a=float(x.loc[ids, 'null_K'].mean()), null_K_b=float(y.loc[ids, 'null_K'].mean()),
                             mean_a=float(x.loc[ids, m].mean()), mean_b=float(y.loc[ids, m].mean()), **r))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- calibration

def equal_mass_edges(conf, bins):
    q = np.quantile(conf, np.linspace(0, 1, bins + 1))
    q[0], q[-1] = -np.inf, np.inf
    return q


def bin_stats(conf, correct, edges):
    b = np.clip(np.searchsorted(edges, conf, side='right') - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    count = np.bincount(b, minlength=nb).astype(float)
    sconf = np.bincount(b, weights=conf, minlength=nb)
    scorr = np.bincount(b, weights=correct, minlength=nb)
    return count, sconf, scorr


def ece_from_bins(count, sconf, scorr):
    return float(np.abs(sconf - scorr).sum() / count.sum())


def fit_temperature(logits, true_col=0):
    """Temperature T > 0 minimizing the mean negative log-likelihood of the true caption."""
    def nll(logt):
        z = logits / np.exp(logt)
        z = z - np.nanmax(z, axis=1, keepdims=True)
        lse = np.log(np.nansum(np.exp(z), axis=1))
        return float(np.mean(lse - z[:, true_col]))
    res = minimize_scalar(nll, bounds=(-TEMP_BOUND, TEMP_BOUND), method='bounded')
    return float(np.exp(res.x))


def softmax_top(logits, T):
    z = logits / T
    z = z - np.nanmax(z, axis=1, keepdims=True)
    e = np.where(np.isnan(z), 0.0, np.exp(z))
    return (e / e.sum(axis=1, keepdims=True)).max(axis=1)


def calibration(model, draws, photos, levels, cfg, boot):
    """Calibration per arm and level (plain sets). Returns (summary rows, reliability rows, per-photo null rows)."""
    meta = draws['meta']
    photo_ids = np.array([p['photo_id'] for p in photos])
    cats = np.array([p['category'] for p in photos])
    real = meta[:, 3] == 0
    summary, rel = [], []
    from candidates import ARMS
    for ai, arm in enumerate(ARMS):
        for li, L in enumerate(levels):
            sel = real & (meta[:, 1] == li) & (meta[:, 2] == ai)
            if not sel.any():
                continue
            conf = draws['plain_top_prob'][sel]
            correct = draws['plain_top1'][sel]
            logits = draws['plain_logits'][sel]
            ph = meta[sel, 0]
            if correct.mean() > cfg['calibration_max_accuracy']:
                summary.append(dict(model=model, arm=arm, level=L, photos=len(np.unique(ph)), sets=int(sel.sum()),
                                    accuracy=float(correct.mean()), mean_confidence=float(conf.mean()),
                                    measured=False, note='accuracy at the ceiling; too easy to measure calibration'))
                continue
            # temperature scaling, 5-fold over photos stratified by category
            uniq = np.unique(ph)
            rng = np.random.default_rng([cfg['seed'], 5, ai, li])
            fold = {}
            for c in sorted(set(cats[uniq])):
                members = rng.permutation(uniq[cats[uniq] == c])
                for k, pidx in enumerate(members):
                    fold[pidx] = k % cfg['temperature_folds']
            f = np.array([fold[x] for x in ph])
            conf_ts = np.empty_like(conf)
            temps = []
            for k in range(cfg['temperature_folds']):
                tr, te = f != k, f == k
                if not te.any():
                    continue
                T_k = fit_temperature(logits[tr])
                temps.append(T_k)
                conf_ts[te] = softmax_top(logits[te], T_k)
            on_bound = [abs(np.log(T_k)) > TEMP_BOUND - 0.01 for T_k in temps]
            row = dict(model=model, arm=arm, level=L, photos=len(uniq), sets=int(sel.sum()),
                       accuracy=float(correct.mean()), mean_confidence=float(conf.mean()), measured=True,
                       note='fitted temperature on the optimizer bound in some folds' if any(on_bound) else '',
                       temperature_mean=float('nan') if any(on_bound) else float(np.mean(temps)),
                       temperature_min=float('nan') if any(on_bound) else float(np.min(temps)),
                       temperature_max=float('nan') if any(on_bound) else float(np.max(temps)))
            for tag, cvals in [('', conf), ('_ts', conf_ts)]:
                edges = equal_mass_edges(cvals, cfg['ece_bins'])
                count, sconf, scorr = bin_stats(cvals, correct, edges)
                row['ece' + tag] = ece_from_bins(count, sconf, scorr)
                row['brier' + tag] = float(np.mean((cvals - correct) ** 2))
                if tag == '':
                    row['mean_confidence_ts'] = float(conf_ts.mean())
                # interval: resample photos, bins fixed
                per = np.zeros((len(uniq), 3, cfg['ece_bins']))
                pos = {x: j for j, x in enumerate(uniq)}
                for j_ph in uniq:
                    m = ph == j_ph
                    per[pos[j_ph]] = bin_stats(cvals[m], correct[m], edges)
                order = sorted(range(len(uniq)), key=lambda j: (cats[uniq[j]], photo_ids[uniq[j]]))
                ids = [photo_ids[uniq[j]] for j in order]
                idx = boot.indices(ids, [cats[uniq[j]] for j in order])
                perm = per[order]
                tot = perm[idx].sum(axis=1)  # B x 3 x bins
                eces = np.abs(tot[:, 1] - tot[:, 2]).sum(axis=1) / tot[:, 0].sum(axis=1)
                row['ece' + tag + '_lo'], row['ece' + tag + '_hi'] = [float(x) for x in np.percentile(eces, [2.5, 97.5])]
                for b in range(cfg['ece_bins']):
                    if count[b] == 0:  # ties at a confidence of 1 can leave equal-mass bins empty
                        continue
                    rel.append(dict(model=model, arm=arm, level=L, scaling='own scale' if tag == '' else 'temperature scaled',
                                    bin=b, count=int(count[b]), confidence=float(sconf[b] / count[b]),
                                    accuracy=float(scorr[b] / count[b])))
            summary.append(row)
    return summary, rel
