"""Menambahkan variasi augmentasi fotometrik & buram secara deterministik pada split `train`.

Dirancang untuk membantu model YOLOv11 tahan terhadap kondisi kamera nyata yang
redup, kontras rendah, agak buram, atau pencahayaan restoran yang hangat, tanpa
mengubah koordinat bounding box ataupun menyentuh split `val` dan `test`.

Contoh di Colab (setelah `prepare_data.py`):
    python scripts/augment_dataset.py --dataset-dir datasets/yolo --fraction 0.3
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
AUG_PREFIX = "aug_"
RECIPES = ("dim_contrast", "mild_blur", "warm_low_light")


def _seed_for_stem(seed: int, stem: str) -> int:
    digest = hashlib.sha1(f"{seed}:{stem}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def apply_photometric_recipe(img: Image.Image, recipe: str, rng: random.Random) -> Image.Image:
    """Terapkan augmentasi fotometrik/buram tanpa mengubah geometri kotak."""
    rgb = img.convert("RGB")

    if recipe == "dim_contrast":
        brightness = rng.uniform(0.55, 0.78)
        contrast = rng.uniform(0.65, 0.85)
        rgb = ImageEnhance.Brightness(rgb).enhance(brightness)
        rgb = ImageEnhance.Contrast(rgb).enhance(contrast)
        jpeg_quality = rng.randint(48, 72)
    elif recipe == "mild_blur":
        brightness = rng.uniform(0.75, 1.05)
        radius = rng.uniform(0.9, 1.6)
        rgb = ImageEnhance.Brightness(rgb).enhance(brightness)
        rgb = rgb.filter(ImageFilter.GaussianBlur(radius=radius))
        jpeg_quality = rng.randint(50, 75)
    elif recipe == "warm_low_light":
        arr = np.asarray(rgb, dtype=np.float32)
        arr[..., 0] = np.clip(arr[..., 0] * rng.uniform(1.02, 1.14), 0, 255)
        arr[..., 1] = np.clip(arr[..., 1] * rng.uniform(0.92, 1.02), 0, 255)
        arr[..., 2] = np.clip(arr[..., 2] * rng.uniform(0.72, 0.88), 0, 255)
        noise_std = rng.uniform(2.0, 5.5)
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        noise = np_rng.normal(0.0, noise_std, size=arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        rgb = ImageEnhance.Brightness(Image.fromarray(arr)).enhance(rng.uniform(0.62, 0.85))
        jpeg_quality = rng.randint(55, 78)
    else:
        raise ValueError(f"Resep augmentasi tidak dikenal: {recipe}")

    # Simulasikan kompresi kamera web/ponsel melalui buffer JPEG di memori.
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=jpeg_quality)
    buf.seek(0)
    with Image.open(buf) as compressed:
        return compressed.convert("RGB")


def _clean_previous_augmented(images_train: Path, labels_train: Path) -> None:
    for path in images_train.glob(f"{AUG_PREFIX}*"):
        if path.is_file():
            path.unlink()
    for path in labels_train.glob(f"{AUG_PREFIX}*"):
        if path.is_file():
            path.unlink()


def _update_train_listing(splits_dir: Path, images_train: Path) -> None:
    listing_path = splits_dir / "train.txt"
    if not listing_path.is_file():
        return
    base_lines = [
        line.strip()
        for line in listing_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not Path(line.strip()).name.startswith(AUG_PREFIX)
    ]
    aug_lines = [
        f"images/train/{path.name}"
        for path in sorted(images_train.glob(f"{AUG_PREFIX}*.jpg"))
    ]
    listing_path.write_text("\n".join([*base_lines, *aug_lines]) + "\n", encoding="utf-8")


def augment_train_split(
    *,
    dataset_dir: Path,
    fraction: float = 0.3,
    seed: int = 42,
    stats_out: Path | None = None,
) -> dict[str, Any]:
    """Tambahkan salinan teraugmentasi dari gambar positif di `images/train`."""
    if not (0.0 <= fraction <= 1.0):
        raise ValueError(f"fraction harus di antara 0.0 dan 1.0, dapat {fraction}")

    images_train = dataset_dir / "images" / "train"
    labels_train = dataset_dir / "labels" / "train"
    if not images_train.is_dir() or not labels_train.is_dir():
        raise SystemExit(f"Folder train tidak ditemukan di {dataset_dir}")

    _clean_previous_augmented(images_train, labels_train)

    for cache in (dataset_dir / "labels").glob("*.cache"):
        cache.unlink()

    positives: list[tuple[Path, Path]] = []
    for img_path in sorted(images_train.iterdir()):
        if img_path.suffix.lower() not in IMAGE_SUFFIXES or img_path.name.startswith(AUG_PREFIX):
            continue
        lbl_path = labels_train / f"{img_path.stem}.txt"
        if lbl_path.is_file() and lbl_path.read_text(encoding="utf-8").strip():
            positives.append((img_path, lbl_path))

    rng = random.Random(f"{seed}:offline_aug")
    pool = list(positives)
    rng.shuffle(pool)
    target_count = min(len(pool), max(0, round(len(pool) * fraction)))
    selected = sorted(pool[:target_count], key=lambda item: item[0].name)

    recipe_counts: dict[str, int] = {name: 0 for name in RECIPES}
    augmented_files: list[str] = []

    for idx, (img_path, lbl_path) in enumerate(selected):
        recipe = RECIPES[idx % len(RECIPES)]
        img_rng = random.Random(_seed_for_stem(seed, img_path.stem))
        out_stem = f"{AUG_PREFIX}{recipe}_{img_path.stem}"
        out_img = images_train / f"{out_stem}.jpg"
        out_lbl = labels_train / f"{out_stem}.txt"

        with Image.open(img_path) as raw:
            augmented = apply_photometric_recipe(raw, recipe, img_rng)
            augmented.save(out_img, format="JPEG", quality=92)
        shutil.copy2(lbl_path, out_lbl)

        recipe_counts[recipe] += 1
        augmented_files.append(out_img.name)

    splits_dir = dataset_dir.parent / "splits"
    if splits_dir.is_dir():
        _update_train_listing(splits_dir, images_train)

    summary = {
        "seed": seed,
        "fraction": fraction,
        "original_positives": len(positives),
        "augmented_added": len(augmented_files),
        "recipes": recipe_counts,
        "augmented_files": augmented_files,
    }

    if stats_out is not None:
        stats_out.parent.mkdir(parents=True, exist_ok=True)
        stats_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "ml" / "datasets" / "yolo")
    parser.add_argument(
        "--fraction",
        type=float,
        default=0.3,
        help="Proporsi gambar positif train yang dibuat versi augmentasinya (0.0-1.0).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stats-out",
        type=Path,
        default=REPO_ROOT / "ml" / "reports" / "aug_stats.json",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = augment_train_split(
        dataset_dir=args.dataset_dir,
        fraction=args.fraction,
        seed=args.seed,
        stats_out=args.stats_out,
    )
    print(
        f"Augmentasi offline selesai: +{summary['augmented_added']} gambar "
        f"dari {summary['original_positives']} gambar positif train ({summary['recipes']})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
