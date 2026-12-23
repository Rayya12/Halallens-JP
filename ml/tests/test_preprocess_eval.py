"""Tes unit untuk preprocess_eval.py (mode standard, low_quality, blur score, dan split terdegradasi)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml" / "scripts"))

import preprocess_eval  # noqa: E402


def test_preprocess_standard_bentuk_tensor_dan_padding() -> None:
    img = Image.new("RGB", (400, 200), (200, 100, 50))
    tensor, meta = preprocess_eval.preprocess_image_pil(img, target_size=640, mode="standard")

    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert meta["orig_width"] == 400
    assert meta["orig_height"] == 200
    assert meta["pad_top"] == 160
    assert meta["pad_left"] == 0
    # Area padding atas harus bernilai 114/255
    assert tensor[0, 0, 0, 0] == pytest.approx(114.0 / 255.0, abs=1e-4)
    # Area tengah harus mendekati warna gambar (200/255, 100/255, 50/255)
    assert tensor[0, 0, 320, 320] == pytest.approx(200.0 / 255.0, abs=1e-2)
    assert tensor[0, 1, 320, 320] == pytest.approx(100.0 / 255.0, abs=1e-2)


def test_preprocess_low_quality_memperluas_kontras_dan_deteksi_blur() -> None:
    rng = np.random.default_rng(7)
    # Gambar berpola tajam lalu diredupkan & diburamkan
    base = rng.integers(60, 190, size=(128, 128, 3), dtype=np.uint8)
    sharp_img = Image.fromarray(base)

    dim_arr = np.clip(base.astype(np.float32) * 0.45 + 35.0, 0, 255).astype(np.uint8)
    dim_blur_img = Image.fromarray(dim_arr).filter(ImageFilter.GaussianBlur(radius=1.8))

    t_std, meta_std = preprocess_eval.preprocess_image_pil(dim_blur_img, target_size=640, mode="standard")
    t_low, meta_low = preprocess_eval.preprocess_image_pil(dim_blur_img, target_size=640, mode="low_quality")
    _, meta_sharp = preprocess_eval.preprocess_image_pil(sharp_img, target_size=640, mode="standard")

    assert t_low.shape == (1, 3, 640, 640)
    assert meta_sharp["is_blurry"] is False
    assert meta_std["is_blurry"] is True
    assert meta_low["is_blurry"] is True
    assert meta_low["blur_score"] == pytest.approx(meta_std["blur_score"], rel=0.05)

    # Rentang nilai di area gambar harus melebar setelah normalize + CLAHE
    std_crop = t_std[0, :, :640, :640]
    low_crop = t_low[0, :, :640, :640]
    assert float(low_crop.max() - low_crop.min()) > float(std_crop.max() - std_crop.min())


def test_build_degraded_split_deterministik_dan_menjaga_label(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "yolo"
    (dataset_dir / "images" / "test").mkdir(parents=True)
    (dataset_dir / "labels" / "test").mkdir(parents=True)

    for idx in range(3):
        arr = np.full((128, 128, 3), 120 + idx * 20, dtype=np.uint8)
        Image.fromarray(arr).save(dataset_dir / "images" / "test" / f"img_{idx}.jpg")
        (dataset_dir / "labels" / "test" / f"img_{idx}.txt").write_text(
            f"{idx} 0.500000 0.500000 0.400000 0.400000\n", encoding="utf-8"
        )

    info = preprocess_eval.build_degraded_split(
        dataset_dir, source_split="test", target_split="test_low_quality", seed=42
    )
    assert info["images"] == 3
    for idx in range(3):
        out_img = dataset_dir / "images" / "test_low_quality" / f"img_{idx}.jpg"
        out_lbl = dataset_dir / "labels" / "test_low_quality" / f"img_{idx}.txt"
        assert out_img.is_file()
        assert out_lbl.read_text(encoding="utf-8") == f"{idx} 0.500000 0.500000 0.400000 0.400000\n"
