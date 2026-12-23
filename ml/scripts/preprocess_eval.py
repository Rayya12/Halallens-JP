"""Pra-pemrosesan gambar untuk evaluasi offline (mode `standard` vs `low_quality`)
serta pembangkit split uji kondisi buruk (`test_low_quality`) yang deterministik.

Mode `low_quality` menyamai alur `web/lib/inference/preprocess.ts`:
1. Resize bilinear ke ukuran letterbox `(new_w, new_h)`.
2. Hitung skor ketajaman Laplacian variance SEBELUM peningkatan kontras.
3. Peregangan kontras persentil 1%–99% (`normalize`) + CLAHE lokal pada kanal
   luminansi (jendela ~64x64 px, `maxSlope=2.0`).
4. Padding abu-abu 114 ke kanvas `640x640` lalu tensor float32 CHW `[0, 1]`.
"""

from __future__ import annotations

import hashlib
import io
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

BLUR_LAPLACIAN_THRESHOLD = 14.0
CLAHE_TILE_SIZE = 64
CLAHE_MAX_SLOPE = 2.0
MIN_CLAHE_SIZE = 8
PAD_BYTE = 114
PAD_VALUE = PAD_BYTE / 255.0
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def compute_letterbox(orig_width: int, orig_height: int, target_size: int = 640) -> dict[str, Any]:
    """Hitung skala dan padding letterbox identik dengan `computeLetterbox` di TypeScript."""
    scale = min(target_size / orig_width, target_size / orig_height)
    new_width = round(orig_width * scale)
    new_height = round(orig_height * scale)
    pad_left = (target_size - new_width) // 2
    pad_top = (target_size - new_height) // 2
    return {
        "orig_width": orig_width,
        "orig_height": orig_height,
        "target_size": target_size,
        "scale": scale,
        "new_width": new_width,
        "new_height": new_height,
        "pad_left": pad_left,
        "pad_top": pad_top,
    }


def compute_blur_score(rgb: np.ndarray) -> float:
    """Variansi Laplacian 4-tetangga pada luminansi RGB, identik dengan TypeScript."""
    h, w = rgb.shape[:2]
    if w < 3 or h < 3:
        return 0.0
    rgb_f = rgb.astype(np.float32)
    luma = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    lap = (
        luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
        - 4.0 * luma[1:-1, 1:-1]
    )
    return float(max(0.0, np.var(lap)))


def normalize_contrast_rgb(rgb: np.ndarray) -> np.ndarray:
    """Peregangan kontras persentil 1%–99% pada luminansi (setara `sharp.normalize()`)."""
    rgb_f = rgb.astype(np.float32)
    luma = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    lo, hi = np.percentile(luma, [1.0, 99.0])
    if hi <= lo + 1e-3:
        return rgb
    stretched = (rgb_f - float(lo)) * (255.0 / float(hi - lo))
    return np.clip(np.rint(stretched), 0, 255).astype(np.uint8)


def _clahe_luma_numpy(luma: np.ndarray, grid_x: int, grid_y: int, clip_slope: float) -> np.ndarray:
    """Implementasi CLAHE tile-terinterpolasi murni NumPy sebagai fallback bila cv2 tidak ada."""
    h, w = luma.shape
    grid_x = max(1, min(grid_x, w))
    grid_y = max(1, min(grid_y, h))

    luts = np.zeros((grid_y, grid_x, 256), dtype=np.float32)
    y_edges = np.linspace(0, h, grid_y + 1, dtype=int)
    x_edges = np.linspace(0, w, grid_x + 1, dtype=int)

    for ty in range(grid_y):
        for tx in range(grid_x):
            tile = luma[y_edges[ty] : y_edges[ty + 1], x_edges[tx] : x_edges[tx + 1]]
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.float32)
            n_pix = float(tile.size)
            clip_limit = max(1.0, clip_slope * (n_pix / 256.0))
            excess = np.maximum(0.0, hist - clip_limit).sum()
            hist = np.minimum(hist, clip_limit) + (excess / 256.0)
            cdf = np.cumsum(hist)
            cdf_min = cdf[cdf > 0].min() if np.any(cdf > 0) else 0.0
            denom = max(1.0, cdf[-1] - cdf_min)
            luts[ty, tx] = np.clip((cdf - cdf_min) * 255.0 / denom, 0.0, 255.0)

    if grid_x == 1 and grid_y == 1:
        return np.rint(luts[0, 0, luma]).astype(np.uint8)

    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:] - 1)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:] - 1)

    yy = np.arange(h, dtype=np.float32)
    xx = np.arange(w, dtype=np.float32)

    gy = np.interp(yy, y_centers, np.arange(grid_y, dtype=np.float32))
    gx = np.interp(xx, x_centers, np.arange(grid_x, dtype=np.float32))

    y0 = np.clip(np.floor(gy).astype(int), 0, grid_y - 1)
    y1 = np.clip(y0 + 1, 0, grid_y - 1)
    wy = (gy - y0)[:, None]

    x0 = np.clip(np.floor(gx).astype(int), 0, grid_x - 1)
    x1 = np.clip(x0 + 1, 0, grid_x - 1)
    wx = (gx - x0)[None, :]

    v00 = luts[y0[:, None], x0[None, :], luma]
    v10 = luts[y0[:, None], x1[None, :], luma]
    v01 = luts[y1[:, None], x0[None, :], luma]
    v11 = luts[y1[:, None], x1[None, :], luma]

    top = v00 * (1.0 - wx) + v10 * wx
    bot = v01 * (1.0 - wx) + v11 * wx
    return np.clip(np.rint(top * (1.0 - wy) + bot * wy), 0, 255).astype(np.uint8)


def apply_clahe_rgb(rgb: np.ndarray) -> np.ndarray:
    """Terapkan CLAHE pada luminansi dengan ukuran jendela ~64x64 px dan maxSlope=2."""
    h, w = rgb.shape[:2]
    if w < MIN_CLAHE_SIZE or h < MIN_CLAHE_SIZE:
        return rgb

    tile_w = min(CLAHE_TILE_SIZE, w)
    tile_h = min(CLAHE_TILE_SIZE, h)
    grid_x = max(1, round(w / tile_w))
    grid_y = max(1, round(h / tile_h))

    try:
        import cv2

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=CLAHE_MAX_SLOPE, tileGridSize=(grid_x, grid_y))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    except ImportError:
        ycbcr = np.asarray(Image.fromarray(rgb).convert("YCbCr"), dtype=np.uint8).copy()
        ycbcr[:, :, 0] = _clahe_luma_numpy(ycbcr[:, :, 0], grid_x, grid_y, CLAHE_MAX_SLOPE)
        return np.asarray(Image.fromarray(ycbcr, mode="YCbCr").convert("RGB"), dtype=np.uint8)


def enhance_rgb_low_quality(rgb: np.ndarray) -> np.ndarray:
    """Normalisasi kontras + CLAHE ringan untuk foto redup/buram."""
    return apply_clahe_rgb(normalize_contrast_rgb(rgb))


def preprocess_image_pil(
    raw_img: Image.Image,
    target_size: int = 640,
    mode: str = "standard",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Preprocess PIL image menjadi tensor CHW float32 `(1, 3, target, target)` + metadata."""
    if mode not in ("standard", "low_quality"):
        raise ValueError(f"Mode pra-pemrosesan tidak dikenal: {mode}")

    img = ImageOps.exif_transpose(raw_img).convert("RGB")
    orig_w, orig_h = img.size
    lb = compute_letterbox(orig_w, orig_h, target_size)
    new_w, new_h = lb["new_width"], lb["new_height"]

    resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.uint8)
    blur_score = compute_blur_score(rgb)

    if mode == "low_quality":
        rgb = enhance_rgb_low_quality(rgb)

    canvas = np.full((target_size, target_size, 3), PAD_BYTE, dtype=np.uint8)
    pad_top, pad_left = lb["pad_top"], lb["pad_left"]
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = rgb
    tensor = canvas.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0

    meta = {
        **lb,
        "mode": mode,
        "blur_score": round(blur_score, 4),
        "is_blurry": blur_score < BLUR_LAPLACIAN_THRESHOLD,
        "enhanced_rgb": rgb,
    }
    return tensor, meta


def degrade_image_deterministic(raw_img: Image.Image, seed: int) -> Image.Image:
    """Buat versi redup, kontras rendah, agak buram, dan terkompresi secara deterministik."""
    rng = random.Random(seed)
    rgb = ImageOps.exif_transpose(raw_img).convert("RGB")
    rgb = ImageEnhance.Brightness(rgb).enhance(rng.uniform(0.56, 0.74))
    rgb = ImageEnhance.Contrast(rgb).enhance(rng.uniform(0.68, 0.84))
    rgb = rgb.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 1.6)))

    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=rng.randint(45, 65))
    buf.seek(0)
    with Image.open(buf) as degraded:
        return degraded.convert("RGB")


def _image_seed(base_seed: int, file_name: str) -> int:
    digest = hashlib.sha1(f"{base_seed}:{file_name}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def build_degraded_split(
    dataset_dir: Path,
    *,
    source_split: str = "test",
    target_split: str = "test_low_quality",
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Bangun split uji kondisi buruk dari `source_split` tanpa mengubah ground truth."""
    src_images = dataset_dir / "images" / source_split
    src_labels = dataset_dir / "labels" / source_split
    if not src_images.is_dir():
        raise SystemExit(f"Folder gambar sumber tidak ditemukan: {src_images}")

    dst_images = dataset_dir / "images" / target_split
    dst_labels = dataset_dir / "labels" / target_split
    src_list = sorted(p for p in src_images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)

    if not overwrite and dst_images.is_dir() and dst_labels.is_dir():
        existing = [p for p in dst_images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
        if len(existing) == len(src_list):
            return {
                "source_split": source_split,
                "target_split": target_split,
                "images": len(existing),
                "reused": True,
            }

    if dst_images.exists():
        shutil.rmtree(dst_images)
    if dst_labels.exists():
        shutil.rmtree(dst_labels)
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    for img_path in src_list:
        with Image.open(img_path) as raw:
            degraded = degrade_image_deterministic(raw, _image_seed(seed, img_path.name))
            degraded.save(dst_images / img_path.name, format="JPEG", quality=88)

        lbl_src = src_labels / f"{img_path.stem}.txt"
        lbl_dst = dst_labels / f"{img_path.stem}.txt"
        if lbl_src.is_file():
            shutil.copy2(lbl_src, lbl_dst)
        else:
            lbl_dst.write_text("", encoding="utf-8")

    return {
        "source_split": source_split,
        "target_split": target_split,
        "images": len(src_list),
        "reused": False,
    }
