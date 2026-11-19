#!/usr/bin/env python3
"""
download_photos.py - fetch the study's photos from Unsplash and check them against study/photos.csv.

The course repository keeps the photos in HW6_images/ (credits in
HW6_images/README.md); this script fetches them again. They are Unsplash photos,
under the Unsplash License (https://unsplash.com/license), fetched 400 pixels
wide from Unsplash's image CDN. study/photos.csv lists all 100 files of the original
experiment: the URL each came from, its size, and its SHA-256. This script
downloads each URL, saves the photo as PNG the way hw6_scripts/kamp_hw6.py
does (RGBA and palette images converted to RGB), and compares the file's
SHA-256 with the manifest. Files that already match are left alone, so a
stopped download resumes.

The replication of the original run needs all 100 files; the caption study
uses the 95 marked 'included'. Two URLs appear twice in the original list, so
98 downloads fill the 100 files.

Usage (from the repository root):

    python study/download_photos.py --out HW6_images --dry-run
    python study/download_photos.py --out HW6_images
    python study/download_photos.py --out HW6_images --only animals_img_7

--out is the folder that run_study.py --photos and kamp_hw6.py (HW6_images/)
read; files go to <out>/<category>_images/<file>.png. --only limits the run to
the named photos (file stems). The exit status is 0 only if every requested
file matches the manifest.

A checksum can differ even when the picture is the same if the CDN re-encodes
the image or a different Pillow or zlib version writes the PNG; the script
then also reports whether the size matches. The study was run with Pillow
10.0.1 (requirements.txt).
"""

import os
import csv
import sys
import time
import hashlib
import argparse
from io import BytesIO

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, 'photos.csv')


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_manifest():
    with open(MANIFEST, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def fetch_png(url, path, timeout):
    """Download url and save it at path as PNG; return the image size."""
    import requests
    from PIL import Image
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    img = Image.open(BytesIO(response.content))
    if img.mode in ('RGBA', 'P'):
        img = img.convert('RGB')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.part'
    img.save(tmp, 'PNG')
    os.replace(tmp, path)
    return img.size


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--out', required=True, help='folder to hold the <category>_images/ subfolders')
    p.add_argument('--only', nargs='+', default=None, help='photo file stems to fetch, such as animals_img_7')
    p.add_argument('--dry-run', action='store_true', help='list what would be downloaded; no network')
    p.add_argument('--timeout', type=float, default=30)
    p.add_argument('--pause', type=float, default=0.5, help='seconds between downloads')
    args = p.parse_args()

    rows = read_manifest()
    if args.only:
        wanted = set(args.only)
        unknown = wanted - {os.path.basename(r['file'])[:-4] for r in rows}
        if unknown:
            sys.exit(f'not in the manifest: {", ".join(sorted(unknown))}')
        rows = [r for r in rows if os.path.basename(r['file'])[:-4] in wanted]

    todo, ok = [], 0
    for r in rows:
        path = os.path.join(args.out, r['file'])
        if os.path.exists(path) and sha256_of(path) == r['sha256']:
            ok += 1
        else:
            todo.append(r)
    urls = {r['url'] for r in todo}
    print(f'{len(rows)} files requested: {ok} already match the manifest; '
          f'{len(todo)} to fetch from {len(urls)} URLs into {os.path.abspath(args.out)}')
    if args.dry_run:
        for r in todo:
            print(f"  {r['file']}  <-  {r['url']}  (expect {r['width']} x {r['height']}, sha256 {r['sha256'][:12]}...)")
        return

    fetched = {}  # url -> path of a file already written from it
    matched, differs, failed = ok, [], []
    for n, r in enumerate(todo, 1):
        path = os.path.join(args.out, r['file'])
        try:
            if r['url'] in fetched:
                with open(fetched[r['url']], 'rb') as src, open(path, 'wb') as dst:
                    dst.write(src.read())
            else:
                if fetched:
                    time.sleep(args.pause)
                fetch_png(r['url'], path, args.timeout)
                fetched[r['url']] = path
        except Exception as exc:  # report and go on to the next photo
            failed.append(r['file'])
            print(f'  [{n}/{len(todo)}] {r["file"]}: failed ({exc})')
            continue
        from PIL import Image
        with Image.open(path) as im:
            size = im.size
        same_size = size == (int(r['width']), int(r['height']))
        if sha256_of(path) == r['sha256']:
            matched += 1
            print(f'  [{n}/{len(todo)}] {r["file"]}: matches')
        else:
            differs.append(r['file'])
            print(f'  [{n}/{len(todo)}] {r["file"]}: checksum differs from the manifest '
                  f'(size {size[0]} x {size[1]}, {"same as" if same_size else "differs from"} the manifest)')
    print(f'{matched} of {len(rows)} files match the manifest; {len(differs)} differ; {len(failed)} failed')
    if differs or failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
