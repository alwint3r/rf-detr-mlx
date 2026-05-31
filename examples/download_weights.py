#!/usr/bin/env python3
# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Download official RF-DETR pretrained weights.

Self-contained script — no rfdetr or MLX imports needed.
Downloads from Google Cloud Storage with MD5 integrity verification.

Usage::

    python examples/download_weights.py                    # list available variants
    python examples/download_weights.py rf-detr-nano       # download a single variant
    python examples/download_weights.py --all              # download all detection variants
    python examples/download_weights.py rf-detr-nano --dir ./models  # custom directory
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import NamedTuple

import requests


class WeightAsset(NamedTuple):
    filename: str
    url: str
    md5: str
    description: str


# Detection variants (COCO-pretrained)
_DETECTION_VARIANTS: dict[str, WeightAsset] = {
    "rf-detr-nano": WeightAsset(
        filename="rf-detr-nano.pth",
        url="https://storage.googleapis.com/rfdetr/nano_coco/checkpoint_best_regular.pth",
        md5="fb6504cce7fbdc783f7a46991f07639f",
        description="Nano  (384px,  ViT-S/16,  2 decoder layers,  ~366 MB)",
    ),
    "rf-detr-small": WeightAsset(
        filename="rf-detr-small.pth",
        url="https://storage.googleapis.com/rfdetr/small_coco/checkpoint_best_regular.pth",
        md5="fb37061c1af7bace359c91b723a8d5c1",
        description="Small (512px,  ViT-S/16,  3 decoder layers,  ~366 MB)",
    ),
    "rf-detr-medium": WeightAsset(
        filename="rf-detr-medium.pth",
        url="https://storage.googleapis.com/rfdetr/medium_coco/checkpoint_best_regular.pth",
        md5="7223f764a87b863f02eb8d52bf0ce2ee",
        description="Medium (576px, ViT-S/16,  4 decoder layers, ~366 MB)",
    ),
    "rf-detr-large": WeightAsset(
        filename="rf-detr-large-2026.pth",
        url="https://storage.googleapis.com/rfdetr/rf-detr-large-2026.pth",
        md5="5cb72153541cbcb9aa6efa26222acc75",
        description="Large (704px,  ViT-S/16,  4 decoder layers,  ~367 MB)",
    ),
    "rf-detr-base": WeightAsset(
        filename="rf-detr-base.pth",
        url="https://storage.googleapis.com/rfdetr/rf-detr-base-coco.pth",
        md5="b4d3ce46099eaed50626ede388caf979",
        description="Base  (560px,  ViT-S/14,  3 decoder layers,  ~473 MB)",
    ),
}


def _default_cache_dir() -> Path:
    """Return the default weight cache directory."""
    return Path(os.environ.get("RF_HOME", os.path.expanduser("~/.roboflow/models")))


def list_variants() -> None:
    """Print all available variants."""
    print("Available detection variants:\n")
    for name in _DETECTION_VARIANTS:
        asset = _DETECTION_VARIANTS[name]
        print(f"  {name:20s}  {asset.description}")
    print(f"\nUse:  python {sys.argv[0]} <variant>  to download one")
    print(f"      python {sys.argv[0]} --all         to download all")


def download_weights(
    name: str,
    output_dir: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> Path:
    """Download pretrained weights for a variant.

    Args:
        name: Variant name (e.g. ``"rf-detr-nano"``).
        output_dir: Directory to save weights.  Defaults to
            ``~/roboflow/models`` (or ``$RF_HOME`` if set).
        force: Re-download even if the file already exists.

    Returns:
        Path to the downloaded file.

    Raises:
        KeyError: If the variant is not found.
    """
    if name not in _DETECTION_VARIANTS:
        available = ", ".join(sorted(_DETECTION_VARIANTS))
        raise KeyError(f"Unknown variant {name!r}.  Available: {available}")

    asset = _DETECTION_VARIANTS[name]
    dest_dir = Path(output_dir) if output_dir else _default_cache_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / asset.filename

    if dest_path.exists() and not force:
        print(f"Already downloaded: {dest_path}  (use --force to re-download)")
        _verify_md5(dest_path, asset.md5)
        return dest_path

    print(f"Downloading {name} → {dest_path}")
    print(f"  URL:  {asset.url}")
    print(f"  Size: downloading...", end="", flush=True)

    # Stream download with progress
    response = requests.get(asset.url, stream=True, timeout=300)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))

    with open(dest_path, "wb") as f:
        downloaded = 0
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded / total * 100
                mb = downloaded / 1e6
                total_mb = total / 1e6
                print(f"\r  Progress: {mb:.0f} / {total_mb:.0f} MB ({pct:.0f}%)", end="", flush=True)

    print()  # newline after progress

    # Verify
    size_mb = dest_path.stat().st_size / 1e6
    print(f"  Saved:  {size_mb:.1f} MB")
    _verify_md5(dest_path, asset.md5)

    return dest_path


def _verify_md5(path: Path, expected: str) -> None:
    """Verify MD5 hash of a file.  Raises RuntimeError on mismatch."""
    print("  MD5:    verifying...", end="", flush=True)
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    actual = hasher.hexdigest()
    if actual != expected:
        raise RuntimeError(
            f"MD5 mismatch!\n  Expected: {expected}\n  Got:      {actual}\n"
            f"  The file may be corrupted.  Delete it and try again."
        )
    print(" OK ✓")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download official RF-DETR pretrained weights"
    )
    parser.add_argument(
        "variant",
        nargs="?",
        default=None,
        help="Variant name (e.g. rf-detr-nano).  Omit to list available variants.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all detection variants",
    )
    parser.add_argument(
        "--dir",
        default=None,
        help=f"Output directory (default: {_default_cache_dir()})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the file already exists",
    )
    args = parser.parse_args()

    if args.all:
        for name in _DETECTION_VARIANTS:
            try:
                download_weights(name, output_dir=args.dir, force=args.force)
                print()
            except Exception as exc:
                print(f"  ✗ {name}: {exc}\n", file=sys.stderr)
        return

    if args.variant is None:
        list_variants()
        return

    try:
        download_weights(args.variant, output_dir=args.dir, force=args.force)
    except KeyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except requests.RequestException as exc:
        print(f"\nDownload failed: {exc}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as exc:
        print(f"\n{exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
