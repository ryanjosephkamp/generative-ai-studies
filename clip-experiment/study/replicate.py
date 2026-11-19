"""
replicate.py - the replication arm and the six-position tables.

1. exact(): reruns the original experiment, OpenAI's ViT-L/14 on the original
   100 photo files and their 600 captions (img_prompts.json), the way
   kamp_hw6.py does it (one photo at a time, the photo's six captions padded
   together, the PIL-based image processor), and compares the probabilities
   with results/results.csv: the largest absolute difference and whether
   every photo's winning position matches.
2. temperature_table(): from results/results.csv alone. Since
   ln p_i - ln p_j = s (cos_i - cos_j), the logged probabilities fix the
   logits up to a constant per photo, so the six-way softmax can be recomputed
   at other logit scales: mean probability and wins by position at each scale.
3. ladder(): the same six-position analysis with the rewritten captions on the
   95 study photos (positions 1 to 3 true: L4, L2, L1; position 4 a
   same-category false caption; 5 and 6 false captions from other categories;
   see candidates.py), for each model.
"""

import os
import ast
import csv
import json

import numpy as np
import pandas as pd

from common import PROJECT_DIR, Timer


def original_log():
    path = os.path.join(PROJECT_DIR, 'results', 'results.csv')
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    for r in rows:
        r['probs'] = np.array(ast.literal_eval(r['Probabilities']), dtype=float)
    return rows


def exact(model_cfg, photo_dir, log=print):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    timer = Timer()
    model = CLIPModel.from_pretrained(model_cfg['repo'], revision=model_cfg['revision'], local_files_only=True).eval()
    processor = CLIPProcessor.from_pretrained(model_cfg['repo'], revision=model_cfg['revision'],
                                              local_files_only=True, use_fast=False)
    prompts = json.load(open(os.path.join(PROJECT_DIR, 'img_prompts.json'), encoding='utf-8'))
    rows = []
    for r in original_log():
        fn, cat = r['Img Filename'], r['Img Category']
        captions = prompts[fn]
        assert captions == [r[f'Prompt {k}'] for k in range(1, 7)], fn
        with Image.open(os.path.join(photo_dir, f'{cat}_images', fn)) as im:
            image = im.convert('RGB')
        with torch.no_grad():
            inputs = processor(text=captions, images=image, return_tensors='pt', padding=True)
            p = model(**inputs).logits_per_image.softmax(dim=1)[0].double().numpy()
        diff = np.abs(p - r['probs'])
        rows.append(dict(file=fn, category=cat, max_abs_diff=float(diff.max()),
                         logged_winner=int(np.argmax(r['probs'])) + 1, rerun_winner=int(np.argmax(p)) + 1,
                         **{f'p{k + 1}_rerun': float(p[k]) for k in range(6)},
                         **{f'p{k + 1}_logged': float(r['probs'][k]) for k in range(6)}))
    df = pd.DataFrame(rows)
    worst = df.loc[df.max_abs_diff.idxmax()]
    summary = dict(model=model_cfg['repo'], revision=model_cfg['revision'], photos=len(df),
                   max_abs_prob_diff=float(df.max_abs_diff.max()), worst_file=worst.file,
                   mean_abs_prob_diff=float(np.mean([np.abs(np.array([r[f'p{k}_rerun'] for k in range(1, 7)]) -
                                                            np.array([r[f'p{k}_logged'] for k in range(1, 7)])).mean()
                                                     for _, r in df.iterrows()])),
                   winners_matching=int((df.logged_winner == df.rerun_winner).sum()),
                   logit_scale=float(model.logit_scale.exp().item()),
                   image_processor=type(processor.image_processor).__name__, seconds=timer())
    log(f"replication: largest |difference| {summary['max_abs_prob_diff']:.2e} ({summary['worst_file']}), "
        f"winners matching {summary['winners_matching']}/{len(df)}")
    return df, summary


def position_table(P, label, scale=None):
    """Mean probability, wins, and cumulative wins by position for an n x 6 probability matrix."""
    wins = np.bincount(P.argmax(axis=1), minlength=6)
    rows = []
    for k in range(6):
        rows.append(dict(source=label, scale=scale, position=k + 1, photos=len(P), mean_prob=float(P[:, k].mean()),
                         sd_prob=float(P[:, k].std(ddof=1)), wins=int(wins[k]), cumulative_wins=int(wins[:k + 1].sum()),
                         mean_rank=float((1 + (P > P[:, [k]]).sum(axis=1)).mean())))
    return rows


def temperature_table(scales, logged_scale=100.0):
    P = np.stack([r['probs'] for r in original_log()])
    L = np.log(np.clip(P, 1e-300, None))  # logits up to a per-photo constant, at the logged scale
    rows, winners = [], None
    for s in scales:
        z = L * (s / logged_scale)
        z = z - z.max(axis=1, keepdims=True)
        Q = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        w = Q.argmax(axis=1)
        same = None if winners is None else int((w == winners).sum())
        winners = w if winners is None else winners
        for r in position_table(Q, 'original captions, logged run', s):
            r['winners_same_as_scale_100'] = same if same is not None else len(P)
            rows.append(r)
    return pd.DataFrame(rows)


def ladder(model_key, photos, I, T, scale, strings, ladder_idx):
    cos = np.einsum('nd,nkd->nk', I, T[ladder_idx])
    z = scale * cos
    z = z - z.max(axis=1, keepdims=True)
    P = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    per = []
    for i, p in enumerate(photos):
        row = dict(model=model_key, photo_id=p['photo_id'], category=p['category'])
        for k in range(6):
            row[f'caption_{k + 1}'] = strings[ladder_idx[i, k]]
            row[f'p{k + 1}'] = float(P[i, k])
        row['winner'] = int(P[i].argmax()) + 1
        per.append(row)
    summary = pd.DataFrame(position_table(P, f'rewritten captions, {model_key}'))
    summary.insert(0, 'model', model_key)
    return pd.DataFrame(per), summary


def logged_summary():
    P = np.stack([r['probs'] for r in original_log()])
    df = pd.DataFrame(position_table(P, 'original captions, logged run'))
    df.insert(0, 'model', 'openai-l14 (logged run)')
    return df
