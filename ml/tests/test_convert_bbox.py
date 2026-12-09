"""Tes konversi bbox COCO -> YOLO di prepare_data.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from prepare_data import convert_bbox  # noqa: E402


def test_bbox_ternormalisasi_dari_dataset_hf() -> None:
    # bbox pertama di uec256_train.json (nasi, gambar 384x384)
    class_id, (cx, cy, w, h) = convert_bbox([0.0, 0.30375, 0.4625, 0.42875], 384, 384, 18)
    assert class_id == 18
    assert cx == pytest.approx(0.23125, abs=1e-5)
    assert cy == pytest.approx(0.518125, abs=1e-5)
    assert w == pytest.approx(0.4625, abs=1e-5)
    assert h == pytest.approx(0.42875, abs=1e-5)


def test_bbox_piksel_tetap_didukung() -> None:
    _, (cx, cy, w, h) = convert_bbox([96, 96, 192, 96], 384, 384, 0)
    assert (cx, cy, w, h) == pytest.approx((0.5, 0.375, 0.5, 0.25))


def test_bbox_menempel_tepi_kanan() -> None:
    # 0.45375 + 0.54625 = 1.0 tepat di tepi kanan
    _, (cx, _, w, _) = convert_bbox([0.45375, 0.23875, 0.54625, 0.58625], 384, 384, 2)
    assert cx + w / 2 == pytest.approx(1.0, abs=1e-5)


def test_bbox_melewati_tepi_dipotong() -> None:
    _, (cx, cy, w, h) = convert_bbox([300, 300, 200, 200], 384, 384, 0)
    assert w == pytest.approx(84 / 384, abs=1e-5)
    assert h == pytest.approx(84 / 384, abs=1e-5)
    assert cx + w / 2 == pytest.approx(1.0, abs=1e-5)
    assert cy + h / 2 == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize(
    "bbox",
    [
        [0.1, 0.1, 0.0, 0.2],      # lebar nol
        [0.1, 0.1, 0.002, 0.2],    # < 2 px setelah diubah ke piksel
        [10, 10, -5, 20],          # lebar negatif
        [0.1, 0.2, 0.3],           # bukan 4 angka
    ],
)
def test_bbox_tidak_valid_dibuang(bbox: list[float]) -> None:
    assert convert_bbox(bbox, 384, 384, 0) is None
