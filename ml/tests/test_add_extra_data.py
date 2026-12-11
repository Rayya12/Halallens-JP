from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import add_extra_data as aed  # noqa: E402

CLASSES = Path(__file__).resolve().parents[2] / "data" / "classes.json"


def test_nama_dipetakan_lewat_key_atau_display_name() -> None:
    lookup = aed.class_lookup(CLASSES)
    assert lookup["katsudon"] == 0
    assert lookup[aed.normalize("Mapo tofu")] == 8
    assert lookup[aed.normalize("Sup miso")] == 11


def test_nama_tak_dikenal_menghentikan_skrip() -> None:
    with pytest.raises(SystemExit):
        aed.build_id_map(["katsudon", "pizza"], aed.class_lookup(CLASSES))


def test_convert_label_memetakan_id() -> None:
    assert aed.convert_label("2 0.5 0.5 0.2 0.3\n", {2: 7}) == ["7 0.500000 0.500000 0.200000 0.300000"]


@pytest.mark.parametrize("bad", ["0 0.5 0.5 0.2", "0 1.5 0.5 0.2 0.3", "0 0.5 0.5 0 0.3", "9 0.5 0.5 0.2 0.3"])
def test_label_tidak_valid_ditolak(bad: str) -> None:
    with pytest.raises(ValueError):
        aed.convert_label(bad, {0: 0})


def test_alur_penuh_train(tmp_path: Path) -> None:
    import cv2

    src = tmp_path / "ekspor"
    (src / "train" / "images").mkdir(parents=True)
    (src / "train" / "labels").mkdir(parents=True)
    (src / "data.yaml").write_text("names: ['Katsudon', 'Ramen']\n", encoding="utf-8")
    cv2.imwrite(str(src / "train" / "images" / "a b.jpg"), np.full((2000, 1000, 3), 120, np.uint8))
    (src / "train" / "labels" / "a b.txt").write_text("1 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    cv2.imwrite(str(src / "train" / "images" / "kosong.jpg"), np.zeros((50, 50, 3), np.uint8))

    dataset = tmp_path / "datasets" / "yolo"
    splits = tmp_path / "datasets" / "splits"
    splits.mkdir(parents=True)
    (splits / "train.txt").write_text("images/train/x.jpg\n", encoding="utf-8")

    assert aed.main(["--src", str(src), "--split", "train", "--dataset-dir", str(dataset), "--classes", str(CLASSES)]) == 0

    label = (dataset / "labels" / "train" / "web_a_b.txt").read_text()
    assert label.startswith("7 ")  # Ramen = id 7
    image = cv2.imread(str(dataset / "images" / "train" / "web_a_b.jpg"))
    assert max(image.shape[:2]) == aed.MAX_SIDE
    assert not (dataset / "images" / "train" / "web_kosong.jpg").exists()
    assert "images/train/web_a_b.jpg" in (splits / "train.txt").read_text()
