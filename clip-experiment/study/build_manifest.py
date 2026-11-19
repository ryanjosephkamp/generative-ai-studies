#!/usr/bin/env python3
"""
build_manifest.py - write study/photos.csv, the manifest of the 100 photo files.

The original experiment downloaded 100 photos (10 per category) from the URLs in
hw6_scripts/kamp_hw6.py. Two URLs appear twice, so there are 98 distinct photos.
The study uses 95 of them: the man at a machine (vehicles_img_1, the same file as
technology_img_8) fits no category and is dropped, the cyclists (vehicles_img_9,
the same file as sports_img_4) are used once, as sports_img_4, and two photos
without a clear namable subject (food_img_8 and technology_img_5) are dropped.

For every file the manifest records its path under the photo folder, the
category and index it was downloaded under, its Unsplash URL and the label the
URL was requested under, its size, its SHA-256, the file it duplicates (if any),
and whether the study uses it. The photos themselves are not part of the
repository; study/download_photos.py (or kamp_hw6.py) downloads them to
HW6_images/ and checks them against this manifest.

Usage (from the repository root):

    python study/build_manifest.py --photos /path/to/HW6_images
    python study/build_manifest.py --photos /path/to/HW6_images --check

--check compares the photos with the existing manifest instead of rewriting it.
"""

import os
import re
import csv
import sys
import argparse
import hashlib

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(HERE)
KAMP_HW6 = os.path.join(PROJECT_DIR, 'hw6_scripts', 'kamp_hw6.py')
MANIFEST = os.path.join(HERE, 'photos.csv')

CATEGORIES = ['animals', 'vehicles', 'food', 'architecture', 'nature',
              'sports', 'technology', 'instruments', 'clothing', 'space']

# Files the study leaves out, with the reason.
DROPPED = {
    'vehicles_img_1': 'a man at a machine; no category fits (same file as technology_img_8)',
    'technology_img_8': 'a man at a machine; no category fits (same file as vehicles_img_1)',
    'vehicles_img_9': 'same file as sports_img_4; the study uses it once, as sports_img_4',
    'food_img_8': 'subject unclear (grilled squid, halloumi, or chicken), so no honest caption ladder',
    'technology_img_5': 'Matrix-style code on a screen; no object to name',
}

FIELDS = ['file', 'original_category', 'original_index', 'url', 'requested_as',
          'width', 'height', 'sha256', 'duplicate_of', 'photo_id', 'status', 'note',
          'photographer', 'photo_page']
# Credits looked up from each photo's Unsplash page; kept from the existing manifest when it is rewritten.
CREDIT_FIELDS = ['photographer', 'photo_page']


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_urls():
    """Return {category: [(url, label), ...]} from the IMAGE_URLS table in kamp_hw6.py."""
    text = open(KAMP_HW6, encoding='utf-8').read()
    block = text[text.index('IMAGE_URLS = {'):]
    block = block[:block.index('\n}\n')]
    urls, category = {}, None
    for line in block.splitlines():
        m = re.match(r'\s*"(\w+)": \[', line)
        if m:
            category = m.group(1)
            urls[category] = []
            continue
        m = re.match(r'\s*"(https://[^"]+)",\s*#\s*(.*)$', line)
        if m:
            urls[category].append((m.group(1), m.group(2).strip()))
    assert [len(urls[c]) for c in CATEGORIES] == [10] * 10, 'expected 10 URLs per category'
    return urls


def build_rows(photo_dir):
    urls = read_urls()
    rows, first_by_hash = [], {}
    for category in CATEGORIES:
        for index in range(10):
            stem = f'{category}_img_{index}'
            rel = f'{category}_images/{stem}.png'
            path = os.path.join(photo_dir, rel)
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            with Image.open(path) as im:
                width, height = im.size
            digest = sha256_of(path)
            duplicate_of = first_by_hash.get(digest, '')
            first_by_hash.setdefault(digest, rel)
            url, label = urls[category][index]
            if stem in DROPPED:
                status = 'duplicate' if stem == 'vehicles_img_9' else 'dropped'
                photo_id, note = '', DROPPED[stem]
            else:
                status, photo_id, note = 'included', stem, ''
            rows.append(dict(file=rel, original_category=category, original_index=index, url=url,
                             requested_as=label, width=width, height=height, sha256=digest,
                             duplicate_of=duplicate_of, photo_id=photo_id, status=status, note=note))
    # every duplicate pair must involve a file the study leaves out
    for r in rows:
        if r['duplicate_of']:
            stems = {os.path.basename(r['file'])[:-4], os.path.basename(r['duplicate_of'])[:-4]}
            assert stems & set(DROPPED), f'unhandled duplicate: {stems}'
    return rows


def check(photo_dir):
    """Compare photo files with the manifest; return the number of problems."""
    problems = 0
    with open(MANIFEST, newline='', encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            path = os.path.join(photo_dir, row['file'])
            if not os.path.exists(path):
                print('missing:', row['file'])
                problems += 1
            elif sha256_of(path) != row['sha256']:
                print('differs:', row['file'])
                problems += 1
    return problems


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--photos', required=True, help='Folder with the <category>_images/ subfolders')
    p.add_argument('--check', action='store_true', help='Check the photos against the manifest')
    args = p.parse_args()
    if args.check:
        problems = check(args.photos)
        print('manifest check:', 'ok' if problems == 0 else f'{problems} problems')
        sys.exit(1 if problems else 0)
    rows = build_rows(args.photos)
    credits = {}
    if os.path.exists(MANIFEST):
        with open(MANIFEST, newline='', encoding='utf-8') as fh:
            credits = {r['url']: r for r in csv.DictReader(fh)}
    for r in rows:
        for f in CREDIT_FIELDS:
            r[f] = credits.get(r['url'], {}).get(f, '')
    with open(MANIFEST, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    n_distinct = len({r['sha256'] for r in rows})
    n_study = sum(r['status'] == 'included' for r in rows)
    print(f'wrote {MANIFEST}: {len(rows)} files, {n_distinct} distinct, {n_study} used by the study')


if __name__ == '__main__':
    main()
