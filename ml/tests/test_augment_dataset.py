"""Tes unit untuk augment_dataset.py (augmentasi offline khusus split train)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml" / "scripts"))

import augment_dataset  # noqa: E402


def _make_mini_yolo_dataset(root: Path, n_pos: int = 6, n_neg: int = 2) -> Path:
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    splits_dir = root.parent / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_entries: list[str] = []
    for idx in range(n_pos):
        name = f"pos_{idx:03d}.jpg"
        Image.new("RGB", (64, 64), (100 + idx * 10, 140, 120)).save(
            root / "images" / "train" / name
        )
        (root / "labels" / "train" / f"pos_{idx:03d}.txt").write_text(
            "0 0.500000 0.500000 0.400000 0.400000\n", encoding="utf-8"
        )
        train_entries.append(f"images/train/{name}")

    for idx in range(n_neg):
        name = f"neg_{idx:03d}.jpg"
        Image.new("RGB", (64, 64), (80, 90, 100)).save(root / "images" / "train" / name)
        (root / "labels" / "train" / f"neg_{idx:03d}.txt").write_text("", encoding="utf-8")
        train_entries.append(f"images/train/{name}")

    (splits_dir / "train.txt").write_text("\n".join(train_entries) + "\n", encoding="utf-8")

    # Val dan test tidak boleh tersentuh
    for split in ("val", "test"):
        Image.new("RGB", (64, 64), (120, 120, 120)).save(root / "images" / split / f"{split}.jpg")
        (root / "labels" / split / f"{split}.txt").write_text(
            "1 0.500000 0.500000 0.300000 0.300000\n", encoding="utf-8"
        )

    return root


def test_augment_train_hanya_menyentuh_train_dan_menjaga_label(tmp_path: Path) -> None:
    dataset_dir = _make_mini_yolo_dataset(tmp_path / "datasets" / "yolo")
    cache_file = dataset_dir / "labels" / "train.cache"
    cache_file.write_bytes(b"stale")
    stats_out = tmp_path / "reports" / "aug_stats.json"

    summary = augment_dataset.augment_train_split(
        dataset_dir=dataset_dir,
        fraction=0.5,
        seed=42,
        stats_out=stats_out,
    )

    assert summary["augmented_added"] == 3
    assert summary["original_positives"] == 6
    assert not cache_file.exists()

    aug_images = sorted((dataset_dir / "images" / "train").glob("aug_*.jpg"))
    assert len(aug_images) == 3

    for img_path in aug_images:
        lbl_path = dataset_dir / "labels" / "train" / f"{img_path.stem}.txt"
        assert lbl_path.is_file()
        assert lbl_path.read_text(encoding="utf-8") == "0 0.500000 0.500000 0.400000 0.400000\n"

    # Val dan test harus tetap 1 gambar saja
    assert len(list((dataset_dir / "images" / "val").iterdir())) == 1
    assert len(list((dataset_dir / "images" / "test").iterdir())) == 1

    # train.txt ikut diperbarui tanpa duplikasi jika dijalankan ulang
    train_lines = (tmp_path / "datasets" / "splits" / "train.txt").read_text(encoding="utf-8").splitlines()
    assert len(train_lines) == 6 + 2 + 3

    assert stats_out.is_file()
    saved = json.loads(stats_out.read_text(encoding="utf-8"))
    assert saved["augmented_added"] == 3


def test_augment_deterministik_dan_clean_saat_ulang(tmp_path: Path) -> None:
    dataset_dir = _make_mini_yolo_dataset(tmp_path / "datasets" / "yolo")
    first = augment_dataset.augment_train_split(dataset_dir=dataset_dir, fraction=0.5, seed=42)
    second = augment_dataset.augment_train_split(dataset_dir=dataset_dir, fraction=0.5, seed=42)

    assert first["augmented_files"] == second["augmented_files"]
    assert len(list((dataset_dir / "images" / "train").glob("aug_*.jpg"))) == 3
    train_lines = (tmp_path / "datasets" / "splits" / "train.txt").read_text(encoding="utf-8").splitlines()
    assert len(train_lines) == 11


def test_augment_nol_fraction_tidak_menambah_file(tmp_path: Path) -> None:
    dataset_dir = _make_mini_yolo_dataset(tmp_path / "datasets" / "yolo")
    summary = augment_dataset.augment_train_split(dataset_dir=dataset_dir, fraction=0.0, seed=42)
    assert summary["augmented_added"] == 0
    assert list((dataset_dir / "images" / "train").glob("aug_*.jpg")) == []
