"""
candidates.py - build the seeded candidate sets the models score.

For photo p at level L, every set holds p's true caption at L and false
captions; true captions never compete with each other. Four arms:

- fixed (primary): the same false captions at every level. Per draw, one L2
  caption from a photo in each of the other categories where one fits within
  token_tolerance tokens of p's L2 caption (9 in all; a shortfall is filled
  from the remaining captions in the pool); the draw's nine captions are used
  at L1, L2, L3, and L4 alike, so only the true caption changes with level.
  K = 10, `draws` (50) draws per photo, each shared by the four levels.
- far: false captions of the same level as the true one: one same-level
  caption from a photo in each of the other categories where one fits within
  token_tolerance tokens of the true caption (at 8 photo-levels too few
  categories fit, and the rest come from the remaining captions in the pool). K = 10, 50 draws per photo and
  level, drawn independently per level. Going up a level here changes the
  true caption and the distractors together.
- far5: the far arm with K = 5 (four distractors from four other categories),
  to compare with the near arm at the same set size.
- near (L2 to L4): p's true caption plus its four hand-written near misses at
  that level (the near-misses file): captions in the same template that are
  false for p, made by naming a sibling kind or changing one attribute,
  phrase, or number. K = 5 (chance 20%). The set is fixed, so one draw.

Null sets (no true caption) have the size of the real sets they are compared
with: fixed and far, 10 false captions drawn the same way (fixed: an
independent draw of ten, not the real sets' nine plus one); far5, 5; near, the four near misses plus one same-level
caption of another photo in p's category (K = 4 if none qualifies).

Excluded distractors: any caption identical to one of p's own four captions,
and every caption listed for p in the conflicts file.

Padded variant: the same sets with candidates lengthened by fixed,
image-agnostic filler. In the far, far5, and near arms every candidate gets
d = tokens(p's L4) - tokens(p's caption at L) tokens, so the true caption has
its L4 length at every level and the distractors keep their length relation.
In the fixed arm every candidate is padded to tokens(p's L4) (a distractor
already that long is left alone), so all ten candidates have the same length
at every level and the distractors stay identical across levels. At L4 the
true caption gets no filler, so a padded L4 - L3 contrast compares an
unpadded L4 caption with a padded L3 one. In the far, far5, and near arms the
padded L4 set is the plain L4 set; in the fixed arm its distractors are padded.

The six-position ladder for the replication section is built here too:
positions 1 to 3 are p's L4, L2, and L1 captions (true, falling specificity);
position 4 is the L2 caption of another photo in p's category; positions 5 and
6 are L2 captions of photos from two other categories (all three false, no
length control, as in the original design).
"""

import os
import json
import csv

import numpy as np

from common import pad_caption, write_json, save_npz

ARMS = ['far', 'near', 'fixed', 'far5']
KINDS = ['real', 'null']


class Builder:
    def __init__(self, photos, conflicts, near_misses, tokens, cfg):
        self.photos = photos
        self.near_misses = near_misses
        self.cfg = cfg
        self.tokens = tokens
        self.levels = cfg['levels']
        self.tol = cfg['token_tolerance']
        self.by_cat = {}
        for i, p in enumerate(photos):
            self.by_cat.setdefault(p['category'], []).append(i)
        self.excluded = []
        for p in photos:
            own = {p[L] for L in self.levels if p[L]}
            self.excluded.append(own | conflicts[p['photo_id']])

    def _ok(self, i, s, true_len):
        return s is not None and s not in self.excluded[i] and abs(self.tokens(s) - true_len) <= self.tol

    def far_pool(self, i, level):
        """{category: [(photo index, caption), ...]} of usable far distractors."""
        p = self.photos[i]
        true_len = self.tokens(p[level])
        pool = {}
        for cat, members in self.by_cat.items():
            if cat == p['category']:
                continue
            entries = [(j, self.photos[j][level]) for j in members if self._ok(i, self.photos[j][level], true_len)]
            if entries:
                pool[cat] = entries
        return pool

    def near_pool(self, i, level):
        """Distinct usable near distractors, in a fixed order."""
        p = self.photos[i]
        true_len = self.tokens(p[level])
        seen = []
        for j in self.by_cat[p['category']]:
            s = self.photos[j][level]
            if j != i and self._ok(i, s, true_len) and s not in seen:
                seen.append(s)
        return seen

    @staticmethod
    def draw_far(pool, n, rng):
        chosen = []
        for cat in rng.permutation(sorted(pool)):
            if len(chosen) == n:
                break
            options = [s for _, s in pool[cat] if s not in chosen]
            if options:
                chosen.append(options[rng.integers(len(options))])
        if len(chosen) < n:
            rest = sorted({s for entries in pool.values() for _, s in entries} - set(chosen))
            take = min(n - len(chosen), len(rest))
            if take:
                chosen.extend(str(s) for s in rng.choice(rest, size=take, replace=False))
        return chosen

    @staticmethod
    def draw_near(pool, n, rng):
        if len(pool) <= n:
            return [str(s) for s in rng.permutation(pool)] if pool else []
        return [str(s) for s in rng.choice(pool, size=n, replace=False)]

    def k_values(self):
        """Per photo: K for each arm and the pool sizes per level."""
        k, rows = self.cfg['k'], []
        for i, p in enumerate(self.photos):
            levels = [L for L in self.levels if p[L]]
            far_sizes = {L: len({s for e in self.far_pool(i, L).values() for _, s in e}) for L in levels}
            k_far = min(k, 1 + min(far_sizes.values()))
            k_fixed = min(k, 1 + far_sizes[self.cfg['fixed_level']])
            nm = self.near_misses[p['photo_id']]
            k_near = {len(nm[L]) + 1 for L in self.cfg['near_levels'] if p[L]}
            if k_near != {self.cfg['near_k']}:
                raise ValueError(f"{p['photo_id']}: near-arm set sizes {k_near}, expected {self.cfg['near_k']}")
            row = dict(photo_id=p['photo_id'], category=p['category'], k_fixed=k_fixed, k_far=k_far,
                       k_far5=min(self.cfg['far5_k'], k_far), k_near=self.cfg['near_k'])
            for L in self.levels:
                row[f'far_pool_{L}'] = far_sizes.get(L, '')
                row[f'near_null_pool_{L}'] = len(self.near_pool(i, L)) if (L in self.cfg['near_levels'] and p[L]) else ''
            rows.append(row)
        return rows

    def build(self):
        cfg, seed, draws = self.cfg, self.cfg['seed'], self.cfg['draws']
        kmax = cfg['k']
        strings, index = [], {}

        def sid(s):
            if s not in index:
                index[s] = len(strings)
                strings.append(s)
            return index[s]

        k_rows = self.k_values()
        recs = []  # (photo, level, arm, kind, draw, K, cand ids, padded cand ids)
        ai_of = {a: k for k, a in enumerate(ARMS)}
        for i, p in enumerate(self.photos):
            kr = k_rows[i]
            t4 = self.tokens(p['L4'])
            levels = [(li, L) for li, L in enumerate(self.levels) if p[L]]

            def add(li, L, arm, ki, t, cands, padded_cands):
                K = len(cands)
                if ki == 0 and K != kr[f'k_{arm}']:
                    raise AssertionError(f"{p['photo_id']} {L} {arm}: set of {K}, expected {kr[f'k_{arm}']}")
                recs.append((i, li, ai_of[arm], ki, t, K, [sid(x) for x in cands], [sid(x) for x in padded_cands]))

            # fixed arm: one set of distractors per draw, shared by every level
            fixed_pool = self.far_pool(i, cfg['fixed_level'])
            for ki, kind in enumerate(KINDS):
                rng = np.random.default_rng([seed, i, ai_of['fixed'], ki])
                for t in range(draws):
                    n = kr['k_fixed'] - 1 if kind == 'real' else kr['k_fixed']
                    dis = self.draw_far(fixed_pool, n, rng)
                    dis_padded = [pad_caption(x, max(0, t4 - self.tokens(x)), cfg, self.tokens) for x in dis]
                    for li, L in levels:
                        if kind == 'real':
                            true_padded = pad_caption(p[L], t4 - self.tokens(p[L]), cfg, self.tokens)
                            add(li, L, 'fixed', ki, t, [p[L]] + dis, [true_padded] + dis_padded)
                        else:
                            add(li, L, 'fixed', ki, t, dis, dis)
            for li, L in levels:
                d = t4 - self.tokens(p[L])
                pad = lambda xs: [pad_caption(x, d, cfg, self.tokens) for x in xs]
                # far and far5 arms: same-level distractors, drawn per level
                pool = self.far_pool(i, L)
                for arm in ['far', 'far5']:
                    for ki, kind in enumerate(KINDS):
                        rng = np.random.default_rng([seed, i, li, ai_of[arm], ki])
                        for t in range(draws):
                            n = kr[f'k_{arm}'] - 1 if kind == 'real' else kr[f'k_{arm}']
                            picked = self.draw_far(pool, n, rng)
                            if kind == 'real':
                                add(li, L, arm, ki, t, [p[L]] + picked, pad([p[L]] + picked))
                            else:
                                add(li, L, arm, ki, t, picked, picked)
                # near arm: the four near misses
                if L in cfg['near_levels']:
                    misses = list(self.near_misses[p['photo_id']][L])
                    add(li, L, 'near', 0, 0, [p[L]] + misses, pad([p[L]] + misses))
                    extra_pool = [x for x in self.near_pool(i, L) if x not in misses]
                    rng = np.random.default_rng([seed, i, li, ai_of['near'], 1])
                    for t in range(draws):
                        picked = misses + self.draw_near(extra_pool, cfg['near_k'] - len(misses), rng)
                        add(li, L, 'near', 1, t, picked, picked)
        n = len(recs)
        cand = -np.ones((n, kmax), dtype=np.int32)
        cand_padded = -np.ones((n, kmax), dtype=np.int32)
        meta = np.zeros((n, 6), dtype=np.int32)
        for r, (i, li, ai, ki, t, K, ids, padded) in enumerate(recs):
            meta[r] = (i, li, ai, ki, t, K)
            cand[r, :K] = ids
            cand_padded[r, :K] = padded

        ladder = np.zeros((len(self.photos), 6), dtype=np.int32)
        for i, p in enumerate(self.photos):
            rng = np.random.default_rng([seed, i, 99])
            excl = self.excluded[i]
            same = sorted({self.photos[j]['L2'] for j in self.by_cat[p['category']] if j != i} - excl)
            other_cats = [c for c in sorted(self.by_cat) if c != p['category']]
            near = same[rng.integers(len(same))] if same else None
            far = []
            for c in rng.permutation(other_cats):
                opts = sorted({self.photos[j]['L2'] for j in self.by_cat[c]} - excl - set(far) - {near})
                if opts:
                    far.append(opts[rng.integers(len(opts))])
                if len(far) == (2 if near else 3):
                    break
            false = ([near] if near else []) + far
            ladder[i] = [sid(s) for s in [p['L4'], p['L2'], p['L1']] + false]
        return dict(strings=strings, meta=meta, cand=cand, cand_padded=cand_padded, ladder=ladder, k_rows=k_rows)

    def token_table(self, built):
        """Mean token counts of true captions and distractors per level, arm, and variant."""
        strings, meta = built['strings'], built['meta']
        tok = np.array([self.tokens(s) for s in strings])
        rows = []
        for li, L in enumerate(self.levels):
            for ai, arm in enumerate(ARMS):
                sel = (meta[:, 1] == li) & (meta[:, 2] == ai) & (meta[:, 3] == 0)
                if not sel.any():
                    continue
                for variant, arr in [('plain', built['cand']), ('padded', built['cand_padded'])]:
                    c = arr[sel]
                    true_t = tok[c[:, 0]]
                    dis = c[:, 1:]
                    mask = dis >= 0
                    dis_t = np.where(mask, tok[np.maximum(dis, 0)], 0)
                    gap = np.abs(dis_t - true_t[:, None])[mask]
                    rows.append(dict(level=L, arm=arm, variant=variant, sets=int(sel.sum()),
                                     true_tokens_mean=round(float(true_t.mean()), 3),
                                     distractor_tokens_mean=round(float(dis_t[mask].mean()), 3),
                                     max_abs_gap=int(gap.max()), mean_abs_gap=round(float(gap.mean()), 3)))
        return rows


def run(photos, conflicts, near_misses, tokens, cfg, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    b = Builder(photos, conflicts, near_misses, tokens, cfg)
    built = b.build()
    with open(os.path.join(out_dir, 'strings.json'), 'w', encoding='utf-8') as fh:
        json.dump(built['strings'], fh, indent=0)
    save_npz(os.path.join(out_dir, 'sets.npz'), meta=built['meta'], cand=built['cand'],
             cand_padded=built['cand_padded'], ladder=built['ladder'])
    with open(os.path.join(out_dir, 'k_per_photo.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(built['k_rows'][0]))
        w.writeheader()
        w.writerows(built['k_rows'])
    tok_rows = b.token_table(built)
    with open(os.path.join(out_dir, 'tokens.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(tok_rows[0]))
        w.writeheader()
        w.writerows(tok_rows)
    meta = built['meta']
    summary = dict(sets=int(len(meta)), strings=len(built['strings']), photos=len(photos),
                   photos_with_L3=int(sum(p['L3'] is not None for p in photos)))
    for ai, arm in enumerate(ARMS):
        for ki, kind in enumerate(KINDS):
            sel = (meta[:, 2] == ai) & (meta[:, 3] == ki)
            sizes, counts = np.unique(meta[sel, 5], return_counts=True)
            summary[f'{arm}_{kind}_set_sizes'] = {str(int(a)): int(b) for a, b in zip(sizes, counts)}
    write_json(os.path.join(out_dir, 'candidates_summary.json'), summary)
    return summary


def load(out_dir):
    with open(os.path.join(out_dir, 'strings.json'), encoding='utf-8') as fh:
        strings = json.load(fh)
    z = np.load(os.path.join(out_dir, 'sets.npz'))
    return strings, {k: z[k] for k in z.files}
