"""
score.py - score every candidate set with each model and summarize per photo.

For a set of K captions and one photo, the model's logits are s * cos(image,
caption), where s is the model's own learned logit scale, and the
probabilities are their softmax over the K captions. Per set (draw):

- rank of the true caption (1 = best) and top1 (1 if it ranks first)
- p_true, and top_prob (the largest probability: the model's confidence)
- prob_margin = p(true) - max p(distractor)
- logit_margin = s * (cos(true) - max cos(distractor)), which does not depend on the softmax,
  split into its two parts: true_logit = s * cos(true) and best_distractor_logit =
  s * max cos(distractor), so a change in margin can be traced to the true caption or
  to the distractors
- top_gap = the largest logit minus the second largest
- for null sets (no true caption): top_prob and top_gap

Per photo, model, level, arm, and variant (plain or padded), these are averaged
over the draws, so the photo is the unit of analysis. Also per photo and level:
prior_corrected_cos, the true caption's cosine to its photo minus that
caption's mean cosine over all study photos, its own included (a stand-in
for the caption's text-only prior that depends on the photos).
"""

import os

import numpy as np
import pandas as pd

from candidates import ARMS

CHUNK = 8192  # candidate sets scored at a time


def score_sets(I, T, scale, meta, cand):
    """Return a dict of per-set arrays for the given candidate index matrix."""
    n, kmax = cand.shape
    mask = cand >= 0
    photo = meta[:, 0]
    cos = np.empty((n, kmax))
    for start in range(0, n, CHUNK):  # in chunks, so memory stays well under 1 GB
        rows = slice(start, start + CHUNK)
        cos[rows] = np.einsum('nd,nkd->nk', I[photo[rows]], T[np.maximum(cand[rows], 0)])
    cos = np.where(mask, cos, -np.inf)
    logits = scale * cos
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.where(mask, np.exp(z), 0.0)
    prob = e / e.sum(axis=1, keepdims=True)
    real = meta[:, 3] == 0
    out = dict(top_prob=prob.max(axis=1), logits=np.where(mask, logits, np.nan))
    # metrics that need the true caption (column 0 of real sets)
    others = np.where(mask[:, 1:], cos[:, 1:], -np.inf)
    max_other_cos = others.max(axis=1)
    max_other_p = np.where(mask[:, 1:], prob[:, 1:], -np.inf).max(axis=1)
    rank = 1 + (np.where(mask[:, 1:], cos[:, 1:], -np.inf) > cos[:, :1]).sum(axis=1)
    out['rank'] = np.where(real, rank, np.nan)
    out['top1'] = np.where(real, (rank == 1).astype(float), np.nan)
    out['p_true'] = np.where(real, prob[:, 0], np.nan)
    out['prob_margin'] = np.where(real, prob[:, 0] - max_other_p, np.nan)
    out['logit_margin'] = np.where(real, scale * (cos[:, 0] - max_other_cos), np.nan)
    out['true_logit'] = np.where(real, scale * cos[:, 0], np.nan)
    out['best_distractor_logit'] = np.where(real, scale * max_other_cos, np.nan)
    srt = np.sort(np.where(mask, logits, -np.inf), axis=1)
    out['top_gap'] = srt[:, -1] - srt[:, -2]
    return out


def per_photo(model_key, photos, levels, meta, plain, padded):
    """Average per-set metrics over draws: one row per photo, level, arm, and variant."""
    cols = ['top1', 'rank', 'p_true', 'top_prob', 'prob_margin', 'logit_margin', 'true_logit',
            'best_distractor_logit', 'top_gap']
    df = pd.DataFrame(dict(photo=meta[:, 0], level=meta[:, 1], arm=meta[:, 2], kind=meta[:, 3], K=meta[:, 5]))
    rows = []
    for variant, res in [('plain', plain), ('padded', padded)]:
        d = df.copy()
        for c in cols:
            d[c] = res[c]
        real = d[d.kind == 0]
        g = real.groupby(['photo', 'level', 'arm'])
        agg = g[cols].mean()
        agg['K'] = g['K'].first()
        agg['n_draws'] = g.size()
        if variant == 'plain':
            null = d[d.kind == 1].groupby(['photo', 'level', 'arm'])
            agg['null_top_prob'] = null['top_prob'].mean()
            agg['null_top_gap'] = null['top_gap'].mean()
            agg['null_K'] = null['K'].mean()
        agg = agg.reset_index()
        agg['variant'] = variant
        rows.append(agg)
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, 'model', model_key)
    out['photo_id'] = [photos[i]['photo_id'] for i in out.photo]
    out['category'] = [photos[i]['category'] for i in out.photo]
    out['level'] = [levels[i] for i in out.level]
    out['arm'] = [ARMS[i] for i in out.arm]
    return out.drop(columns=['photo'])


def prior_corrected(model_key, photos, levels, I, T, string_index):
    rows = []
    for i, p in enumerate(photos):
        for L in levels:
            s = p[L]
            if not s:
                continue
            col = I @ T[string_index[s]]
            rows.append(dict(model=model_key, photo_id=p['photo_id'], category=p['category'], level=L,
                             cos_true=float(col[i]), cos_mean_all_photos=float(col.mean()),
                             prior_corrected_cos=float(col[i] - col.mean())))
    return pd.DataFrame(rows)


def run(model_key, photos, cfg, strings, sets, I, T, scale, out_dir):
    meta = sets['meta']
    plain = score_sets(I, T, scale, meta, sets['cand'])
    padded = score_sets(I, T, scale, meta, sets['cand_padded'])
    pp = per_photo(model_key, photos, cfg['levels'], meta, plain, padded)
    string_index = {s: k for k, s in enumerate(strings)}
    pc = prior_corrected(model_key, photos, cfg['levels'], I, T, string_index)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, f'draws_{model_key}.npz'), meta=meta,
                        **{f'plain_{k}': v for k, v in plain.items()},
                        **{f'padded_{k}': v for k, v in padded.items() if k != 'logits'})
    return pp, pc


def load_draws(out_dir, model_key):
    z = np.load(os.path.join(out_dir, f'draws_{model_key}.npz'))
    return {k: z[k] for k in z.files}
