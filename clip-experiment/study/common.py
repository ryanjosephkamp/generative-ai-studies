"""
common.py - configuration, inputs, tokenization, and logging shared by the study's stages.

Inputs (the study's own are in this folder: photos.csv, captions.csv,
conflicts.csv, near-misses.csv):
- photos.csv: the photo manifest; see build_manifest.py.
- a captions file with columns photo_id, category, file, L1, L2, L3, L4,
  named_l3, notes. Each caption is a full string in the template
  "a photo of {noun phrase}."; an L3 cell that is empty or reads MISSING means
  the photo has no honest subordinate-level caption. The category column is
  the category the study files the photo under. named_l3 = yes marks an L3
  that names a specific place, product, or object (the Toronto skyline, an
  iPhone, the Sun), so L3 results can be checked without them.
- a conflicts file with columns photo_id, caption, reason: captions of other
  photos that are also true of photo_id, so they are never used as its
  distractors. Every row must name a study photo and an existing caption.
- a near-misses file with columns photo_id, level, k, caption, kind_of_change,
  notes: four captions per photo at each of L2, L3 (where the photo has one),
  and L4, in the same template, false for the photo, each within
  token_tolerance tokens of the photo's true caption at that level.
"""

import os
import csv
import json
import time
import platform
import hashlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(HERE)
CONFIG = os.path.join(HERE, 'config.json')
MANIFEST = os.path.join(HERE, 'photos.csv')
TEMPLATE_PREFIX = 'a photo of '


def load_config(path=CONFIG):
    with open(path, encoding='utf-8') as fh:
        cfg = json.load(fh)
    cfg['model_by_key'] = {m['key']: m for m in cfg['models']}
    return cfg


def limit_threads(n):
    """Cap BLAS and torch threads (the study runs on a shared CPU)."""
    for var in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
        os.environ[var] = str(n)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    import torch
    torch.set_num_threads(n)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_manifest():
    with open(MANIFEST, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def read_captions(path, cfg):
    """Return the study photos in file order as a list of dicts with L1..L4 (None when missing)."""
    rows = []
    with open(path, newline='', encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            row = {k: (r.get(k) or '').strip() for k in ['photo_id', 'category', 'file', 'L1', 'L2', 'L3', 'L4', 'notes']}
            row['named_l3'] = (r.get('named_l3') or '').strip().lower() in ('yes', 'true', '1')
            for level in cfg['levels']:
                if row[level].upper() in ('', 'MISSING'):
                    row[level] = None
                elif not (row[level].startswith(TEMPLATE_PREFIX) and row[level].endswith('.')):
                    raise ValueError(f"{row['photo_id']} {level}: not in the template: {row[level]!r}")
            for level in ['L1', 'L2', 'L4']:
                if row[level] is None:
                    raise ValueError(f"{row['photo_id']}: {level} is required")
            if row['category'] not in cfg['categories']:
                raise ValueError(f"{row['photo_id']}: unknown category {row['category']!r}")
            rows.append(row)
    ids = [r['photo_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate photo_id in captions')
    return rows


def read_conflicts(path, photos, levels):
    """Return {photo_id: set of caption strings that are also true of the photo}.

    Every row must name a study photo and a caption that some study photo has, so a
    typo cannot silently void a conflict.
    """
    out = {p['photo_id']: set() for p in photos}
    known = {p[L] for p in photos for L in levels if p[L]}
    problems = []
    with open(path, newline='', encoding='utf-8') as fh:
        for n, r in enumerate(csv.DictReader(fh), start=2):
            pid, text = r['photo_id'].strip(), r['caption'].strip()
            if pid not in out:
                problems.append(f'line {n}: {pid} is not a study photo')
            elif text not in known:
                problems.append(f'line {n}: {text!r} is not any study photo\'s caption')
            else:
                out[pid].add(text)
    if problems:
        raise ValueError('conflicts file: ' + '; '.join(problems))
    return out


def read_near_misses(path, photos, conflicts, tokens, cfg):
    """Return {photo_id: {level: [near-miss captions]}}, checked against the captions and the rules."""
    by_id = {p['photo_id']: p for p in photos}
    out = {pid: {L: [] for L in cfg['near_levels']} for pid in by_id}
    with open(path, newline='', encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            pid, level, text = r['photo_id'].strip(), r['level'].strip(), r['caption'].strip()
            if pid not in by_id:
                continue
            p = by_id[pid]
            if level not in cfg['near_levels'] or p[level] is None:
                raise ValueError(f'{pid}: near miss at level {level}, which the photo does not have')
            if not (text.startswith(TEMPLATE_PREFIX) and text.endswith('.')):
                raise ValueError(f'{pid} {level}: not in the template: {text!r}')
            own = {p[L] for L in cfg['levels'] if p[L]}
            if text in own or text in conflicts[pid]:
                raise ValueError(f'{pid} {level}: near miss is one of the photo\'s own captions or a listed conflict: {text!r}')
            gap = tokens(text) - tokens(p[level])
            if abs(gap) > cfg['token_tolerance']:
                raise ValueError(f'{pid} {level}: near miss is {gap:+d} tokens from the true caption: {text!r}')
            if text in out[pid][level]:
                raise ValueError(f'{pid} {level}: duplicate near miss {text!r}')
            out[pid][level].append(text)
    for pid, levels in out.items():
        for L, items in levels.items():
            expected = cfg['near_k'] - 1 if by_id[pid][L] else 0
            if len(items) != expected:
                raise ValueError(f'{pid} {L}: {len(items)} near misses, expected {expected}')
    return out


def check_photos(photos, photo_dir, allow_changed=False):
    """Check that every study photo is in the manifest, included, and unchanged on disk.

    Returns (problems, changed). A photo whose SHA-256 differs from the manifest is a
    problem unless allow_changed is set; then it is listed in changed and used as found.
    Each photo gets 'sha256' (of the file on disk) and 'path'.
    """
    manifest = {r['photo_id']: r for r in read_manifest() if r['status'] == 'included'}
    problems, changed = [], []
    for p in photos:
        m = manifest.get(p['photo_id'])
        if m is None:
            problems.append(f"{p['photo_id']}: not an included photo in the manifest")
            continue
        if m['file'] != p['file']:
            problems.append(f"{p['photo_id']}: file {p['file']} differs from the manifest's {m['file']}")
        path = os.path.join(photo_dir, m['file'])
        digest = m['sha256']
        if not os.path.exists(path):
            problems.append(f"{p['photo_id']}: missing {path}")
        else:
            digest = sha256_of(path)
            if digest != m['sha256']:
                if allow_changed:
                    changed.append(p['photo_id'])
                else:
                    problems.append(f"{p['photo_id']}: checksum differs from the manifest")
        p['sha256'] = digest
        p['path'] = path
    missing = set(manifest) - {p['photo_id'] for p in photos}
    for pid in sorted(missing):
        problems.append(f'{pid}: in the manifest but not in the captions')
    return problems, changed


class Tokens:
    """CLIP BPE token counts (without the start and end tokens), checked to agree across the models."""

    def __init__(self, cfg):
        from transformers import AutoTokenizer
        self.tokenizers = [AutoTokenizer.from_pretrained(m['repo'], revision=m['revision'], local_files_only=True)
                           for m in cfg['models']]
        self.cache = {}

    def __call__(self, text):
        if text not in self.cache:
            counts = {len(t(text)['input_ids']) - 2 for t in self.tokenizers}
            if len(counts) != 1:
                raise ValueError(f'tokenizers disagree on {text!r}: {counts}')
            self.cache[text] = counts.pop()
        return self.cache[text]


def pad_caption(caption, d, cfg, tokens=None):
    """Lengthen a caption by d tokens with fixed filler: 'a clear, sharp color photo of ...'.

    d odd adds (d + 1) / 2 adjectives separated by commas; d even adds d / 2 adjectives
    and the word 'color'. Each adjective, comma, and 'color' is one token.
    """
    if d == 0:
        return caption
    if d < 0:
        raise ValueError('negative padding')
    adjectives = cfg['filler_adjectives']
    m = (d + 1) // 2 if d % 2 else d // 2
    if m > len(adjectives):
        raise ValueError(f'padding of {d} tokens needs more filler adjectives')
    filler = ', '.join(adjectives[:m]) + ('' if d % 2 else ' ' + cfg['filler_last'])
    if not caption.startswith('a photo of '):
        raise ValueError(caption)
    padded = 'a ' + filler.strip() + ' photo of ' + caption[len('a photo of '):]
    if tokens is not None and tokens(padded) != tokens(caption) + d:
        raise AssertionError(f'padding by {d} tokens gave {tokens(padded) - tokens(caption)}: {padded!r}')
    return padded


def environment():
    import torch
    import transformers
    import PIL
    import scipy
    import pandas
    import matplotlib
    return {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'machine': platform.machine(),
        'torch': torch.__version__,
        'transformers': transformers.__version__,
        'Pillow': PIL.__version__,
        'numpy': np.__version__,
        'scipy': scipy.__version__,
        'pandas': pandas.__version__,
        'matplotlib': matplotlib.__version__,
        'torch_threads': torch.get_num_threads(),
    }


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, indent=2, sort_keys=False, default=float)
    os.replace(tmp, path)


def save_npz(path, **arrays):
    """Write an .npz atomically, so a stopped job never leaves a half-written file."""
    tmp = path + '.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def __call__(self):
        return round(time.perf_counter() - self.t0, 2)
