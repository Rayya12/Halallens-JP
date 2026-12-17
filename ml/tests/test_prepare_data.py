"""Tes prepare_data.py memakai fixture COCO mini (tanpa dataset asli)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml" / "scripts"))

import prepare_data  # noqa: E402

DATA_DIR = REPO_ROOT / "data"


def uec_catalog() -> dict[int, str]:
    with (DATA_DIR / "uec256_categories.csv").open(encoding="utf-8", newline="") as handle:
        return {int(row["uec_id"]): row["uec_name"] for row in csv.DictReader(handle)}


def load_classes() -> list[dict[str, Any]]:
    return json.loads((DATA_DIR / "classes.json").read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def image_entry(image_id: int, name: str, width: int = 100, height: int = 100) -> dict[str, Any]:
    return {"id": image_id, "file_name": name, "width": width, "height": height}


def annotation(annotation_id: int, image_id: int, category_id: int, bbox: list[int]) -> dict[str, Any]:
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": bbox,
        "area": bbox[2] * bbox[3],
        "iscrowd": 0,
    }


def build_fixture(root: Path, omit_uec_ids: set[int] | None = None) -> None:
    catalog = uec_catalog()
    omit = omit_uec_ids or set()
    used = [uec_id for entry in load_classes() for uec_id in entry["uec_ids"] if uec_id not in omit]
    categories = [{"id": uec_id, "name": catalog[uec_id]} for uec_id in sorted(set(used) | {17, 169})]

    train_images = [
        image_entry(1, "a.jpg"),
        image_entry(2, "a.jpg"),  # foto yang sama, entri kategori berbeda
        image_entry(3, "b.jpg"),
        image_entry(4, "c.jpg"),
        image_entry(5, "d.jpg"),
        image_entry(6, "e.jpg"),
        image_entry(7, "f.jpg"),
    ]
    train_annotations = [
        annotation(1, 1, 5, [10, 10, 50, 50]),  # katsudon
        annotation(2, 2, 63, [20, 20, 20, 20]),  # shogayaki, duplikat foto
        annotation(3, 3, 17, [0, 0, 10, 10]),  # hamburger: di luar 36 kelas
        annotation(4, 4, 174, [10, 10, 50, 50]),  # pork cutlet -> tonkatsu
        annotation(5, 5, 169, [0, 0, 10, 10]),  # pork belly: di luar kelas + pantau babi
        annotation(6, 6, 5, [10, 10, 50, 50]),
        annotation(7, 7, 5, [10, 10, 50, 50]),
    ]
    val_images = [image_entry(8, "v.jpg")]
    val_annotations = [annotation(8, 8, 48, [10, 10, 50, 50])]  # sashimi

    for split, images, annotations in (
        ("train", train_images, train_annotations),
        ("val", val_images, val_annotations),
    ):
        write_json(
            root / "raw" / split / "_annotations.coco.json",
            {"images": images, "annotations": annotations, "categories": categories},
        )
        for image in images:
            (root / "raw" / split / image["file_name"]).write_bytes(
                f"{split}-{image['file_name']}-{image['id']}".encode()
            )


def run_prepare(root: Path) -> dict[str, Path]:
    out_dir = root / "out"
    config = root / "configs" / "halallens.yaml"
    reports = root / "reports"
    splits = root / "splits"
    code = prepare_data.main(
        [
            "--raw-dir",
            str(root / "raw"),
            "--out-dir",
            str(out_dir),
            "--config",
            str(config),
            "--reports",
            str(reports),
            "--splits-dir",
            str(splits),
            "--negative-fraction",
            "1.0",
            "--min-boxes",
            "0",
        ]
    )
    assert code == 0
    return {"out": out_dir, "config": config, "reports": reports, "splits": splits}


def read_listing(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


def read_labels(out_dir: Path) -> dict[str, list[list[str]]]:
    return {
        path.name: [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line]
        for path in (out_dir / "labels").rglob("*.txt")
    }


@pytest.fixture()
def prepared(tmp_path: Path) -> dict[str, Path]:
    build_fixture(tmp_path)
    return run_prepare(tmp_path)


def test_kotak_dinormalisasi(prepared: dict[str, Path]) -> None:
    labels = read_labels(prepared["out"])
    merged = [lines for lines in labels.values() if len(lines) == 2]
    assert len(merged) == 1, "foto duplikat harus jadi satu label dengan dua kotak"
    by_class = {line[0]: [float(value) for value in line[1:]] for line in merged[0]}
    assert by_class["0"] == pytest.approx([0.35, 0.35, 0.5, 0.5])
    assert by_class["3"] == pytest.approx([0.3, 0.3, 0.2, 0.2])


def test_foto_duplikat_digabung(prepared: dict[str, Path]) -> None:
    out_dir = prepared["out"]
    assert len(read_listing(prepared["splits"] / "train.txt")) == 4
    assert len(read_listing(prepared["splits"] / "val.txt")) == 1
    assert len(read_listing(prepared["splits"] / "test.txt")) == 1
    assert len(read_labels(out_dir)) == 6


def test_gambar_pantau_babi_bukan_latar(prepared: dict[str, Path]) -> None:
    stats = json.loads((prepared["reports"] / "data_stats.json").read_text(encoding="utf-8"))
    assert stats["counters"]["negatives.excluded_watchlist"] == 1
    assert stats["splits"]["train"]["images"] == 4
    assert stats["splits"]["train"]["negatives"] == 1


def test_val_hf_menjadi_test(prepared: dict[str, Path]) -> None:
    listing = read_listing(prepared["splits"] / "test.txt")
    stem = Path(listing[0]).stem
    labels = read_labels(prepared["out"])
    assert labels[f"{stem}.txt"][0][0] == "19"


def test_split_deterministik(tmp_path: Path) -> None:
    build_fixture(tmp_path)
    first = run_prepare(tmp_path)
    before = {
        split: read_listing(first["splits"] / f"{split}.txt")
        for split in ("train", "val", "test")
    }
    second = run_prepare(tmp_path)
    after = {
        split: read_listing(second["splits"] / f"{split}.txt")
        for split in ("train", "val", "test")
    }
    assert before == after


def test_yaml_names_mengikuti_urutan_classes(prepared: dict[str, Path]) -> None:
    lines = prepared["config"].read_text(encoding="utf-8").splitlines()
    start = lines.index("names:") + 1
    names = [line.split(":", 1)[1].strip() for line in lines[start:]]
    assert names == [entry["key"] for entry in load_classes()]


def test_kategori_wajib_hilang_gagal(tmp_path: Path) -> None:
    build_fixture(tmp_path, omit_uec_ids={49})
    with pytest.raises(SystemExit):
        prepare_data.main(
            [
                "--raw-dir",
                str(tmp_path / "raw"),
                "--out-dir",
                str(tmp_path / "out"),
                "--config",
                str(tmp_path / "configs" / "halallens.yaml"),
                "--reports",
                str(tmp_path / "reports"),
            ]
        )
