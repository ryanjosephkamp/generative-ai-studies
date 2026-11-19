#!/usr/bin/env python3
"""
fetch_inputs.py - get the four input images kamp_hw12.py reads, and check them.

The images are sample images from the course textbook (Sanseviero, Cuenca, Passos, and Whitaker,
Hands-On Generative AI with Transformers and Diffusion Models, O'Reilly, 2024), loaded with its
genaibook package exactly as the March 2026 runs loaded them: load_image(SampleURL.<name>), converted
to RGB, and saved as PNG in hw12_experiments/cached_inputs/. Each image is checked against the SHA-256
of its RGB pixels, recorded from the March copies; the PNG file's own bytes depend on the encoder, so
they are not compared.

  file                  SampleURL       host and file                                              license
  toy_astronauts.png    ToyAstronauts   huggingface/documentation-images,                          CC BY-NC-SA 4.0
                                        diffusers/img2img-sdxl-init.png
  dog_bench_image.png   DogBenchImage   CompVis/latent-diffusion,                                  MIT
                                        data/inpainting_examples/overture-creations-5sI6fQgYIuo.png
  dog_bench_mask.png    DogBenchMask    CompVis/latent-diffusion, the same file with _mask        MIT
  man_in_glasses.png    ManInGlasses    multimodalart/genai-book-images, man_with_glasses.png     MIT

Usage:
  python hw12_scripts/fetch_inputs.py                # download what is missing, then check all four
  python hw12_scripts/fetch_inputs.py --check-only   # check the files already there; no network
  python hw12_scripts/fetch_inputs.py --from DIR     # load from DIR/<file> instead of downloading

An image whose pixels differ from the March copy is not saved unless --allow-changed is given. The
script exits with status 1 if any image is missing or differs.
"""

import argparse
import hashlib
import sys
from pathlib import Path

from PIL import Image

CACHE_DIR = Path(__file__).resolve().parent.parent / "hw12_experiments" / "cached_inputs"

# name: (genaibook SampleURL attribute, (width, height), SHA-256 of the RGB pixels)
INPUTS = {
    "toy_astronauts": ("ToyAstronauts", (1024, 1024),
                       "ac7c3a69e584264ffd7d37c17e24861267fc553356eef412b3c694724255bc00"),
    "dog_bench_image": ("DogBenchImage", (512, 512),
                        "cf438c0433f3a0ca6ff0ab8f4228a2627107d606de852e998578f6c43fc052b3"),
    "dog_bench_mask": ("DogBenchMask", (512, 512),
                       "d206ef9dffcfd6bae2a8933846d7c4b1366b8d2c0b238c242c8fb0ef20984694"),
    "man_in_glasses": ("ManInGlasses", (512, 512),
                       "cf2837aa2808266d73968f9270c16f28c67c194b71f82edf2b5a1d48d1f977c5"),
}


def pixel_sha256(image):
    """SHA-256 of an image's RGB pixel bytes."""
    return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def check(name, image):
    """Return None if the image matches the March copy, else a description of the difference."""
    _, size, digest = INPUTS[name]
    if image.size != size:
        return f"size {image.size[0]} x {image.size[1]}, expected {size[0]} x {size[1]}"
    if pixel_sha256(image) != digest:
        return "pixels differ from the March copy"
    return None


def load(name, source_dir):
    """Load one input the way the March runs did: genaibook's load_image, converted to RGB."""
    from genaibook.core import SampleURL, load_image  # imported here so --check-only needs no genaibook
    attribute = INPUTS[name][0]
    location = str(Path(source_dir) / f"{name}.png") if source_dir else getattr(SampleURL, attribute)
    return load_image(location).convert("RGB")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("--dir", type=Path, default=CACHE_DIR, help="folder for the images (default: %(default)s)")
    ap.add_argument("--check-only", action="store_true", help="check the files already in --dir; no network")
    ap.add_argument("--from", dest="source_dir", type=Path, default=None,
                    help="load the images from this folder instead of downloading them")
    ap.add_argument("--allow-changed", action="store_true",
                    help="save an image even if its pixels differ from the March copy")
    args = ap.parse_args()

    args.dir.mkdir(parents=True, exist_ok=True)
    problems = []
    for name in INPUTS:
        path = args.dir / f"{name}.png"
        if path.exists():
            issue = check(name, Image.open(path))
            if issue is None:
                print(f"ok        {path.name}")
                continue
            if args.check_only:
                problems.append(f"{path.name}: {issue}")
                print(f"DIFFERS   {path.name}: {issue}")
                continue
            print(f"replacing {path.name}: {issue}")
        elif args.check_only:
            problems.append(f"{path.name}: missing")
            print(f"MISSING   {path.name}")
            continue
        image = load(name, args.source_dir)
        issue = check(name, image)
        if issue is not None and not args.allow_changed:
            problems.append(f"{path.name}: {issue} (not saved)")
            print(f"DIFFERS   {path.name}: {issue}; not saved (use --allow-changed to keep it)")
            continue
        image.save(path)
        print(f"{'saved' if issue is None else 'saved*':9} {path.name}" + (f" ({issue})" if issue else ""))
    if problems:
        print(f"{len(problems)} of {len(INPUTS)} images missing or changed", file=sys.stderr)
        return 1
    print(f"all {len(INPUTS)} images match the March copies")
    return 0


if __name__ == "__main__":
    sys.exit(main())
