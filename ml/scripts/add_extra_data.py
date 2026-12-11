"""Gabungkan foto tambahan berlabel (ekspor YOLO dari Roboflow/CVAT) ke dataset.

Dua tujuan:
    --split train        tambahkan ke data latih (menutup celah domain)
    --split realworld    set uji terpisah berisi foto dunia nyata; JANGAN dicampur ke train

Id kelas dipetakan lewat NAMA (bukan angka) memakai `data/classes.json`, jadi
urutan kelas di alat pelabelan tidak perlu sama. Nama yang tidak dikenal
menghentikan skrip supaya label tidak diam-diam salah.

    python scripts/add_extra_data.py --src /content/drive/MyDrive/halallens/extra/v1 \
        --split train --dataset-dir datasets/yolo
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
SPLITS = ("train", "realworld")
MAX_SIDE = 960  # cukup untuk imgsz 640; mengecilkan foto web 4000 px supaya training tidak lambat


def normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def class_lookup(classes_path: Path) -> dict[str, int]:
    """Nama (key atau display_name, dinormalkan) -> id kelas."""
    lookup: dict[str, int] = {}
    for entry in json.loads(classes_path.read_text(encoding="utf-8")):
        for alias in (entry["key"], entry["display_name"]):
            lookup[normalize(alias)] = entry["id"]
    return lookup


def read_source_names(src: Path) -> list[str]:
    """Baca daftar nama kelas dari `data.yaml` ekspor (format names: [..] atau names: {0: ..})."""
    yaml_path = src / "data.yaml"
    if not yaml_path.is_file():
        raise SystemExit(f"data.yaml tidak ditemukan di {src}")
    import yaml

    names = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names)]
    return list(names)


def build_id_map(source_names: list[str], lookup: dict[str, int]) -> dict[int, int]:
    id_map: dict[int, int] = {}
    unknown = []
    for source_id, name in enumerate(source_names):
        target = lookup.get(normalize(name))
        if target is None:
            unknown.append(name)
        else:
            id_map[source_id] = target
    if unknown:
        raise SystemExit(
            "Nama kelas tidak dikenal (ubah di alat pelabelan atau tambahkan alias): "
            + ", ".join(unknown)
        )
    return id_map


def convert_label(text: str, id_map: dict[int, int]) -> list[str]:
    """Petakan id kelas dan validasi tiap baris label YOLO."""
    lines = []
    for number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        parts = raw.split()
        if len(parts) != 5:
            raise ValueError(f"baris {number}: harus 5 kolom (kelas x y w h), dapat {len(parts)}")
        source_id = int(parts[0])
        if source_id not in id_map:
            raise ValueError(f"baris {number}: id kelas {source_id} tidak ada di data.yaml")
        x, y, w, h = (float(v) for v in parts[1:])
        if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError(f"baris {number}: koordinat harus ternormalisasi 0-1 dan w,h > 0")
        lines.append(f"{id_map[source_id]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return lines


def find_pairs(src: Path) -> list[tuple[Path, Path]]:
    """Pasangan (gambar, file label) dari semua folder `images` yang punya saudara `labels`."""
    pairs = []
    for images_dir in sorted(src.rglob("images")):
        labels_dir = images_dir.parent / "labels"
        if not (images_dir.is_dir() and labels_dir.is_dir()):
            continue
        for image in sorted(images_dir.iterdir()):
            if image.suffix.lower() in IMAGE_SUFFIXES:
                pairs.append((image, labels_dir / f"{image.stem}.txt"))
    return pairs


def save_image(src: Path, dest: Path) -> None:
    import cv2

    img = cv2.imread(str(src))
    if img is None:
        raise ValueError("gambar tidak bisa dibaca")
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def write_realworld_yaml(dataset_dir: Path, config: Path, classes_path: Path) -> None:
    names = {c["id"]: c["key"] for c in json.loads(classes_path.read_text(encoding="utf-8"))}
    lines = [
        f"path: {dataset_dir.resolve()}",
        "train: images/realworld",
        "val: images/realworld",
        "names:",
        *[f"  {i}: {n}" for i, n in sorted(names.items())],
    ]
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, required=True, help="Folder ekspor YOLO (ada data.yaml)")
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "ml" / "datasets" / "yolo")
    parser.add_argument("--classes", type=Path, default=REPO_ROOT / "data" / "classes.json")
    parser.add_argument("--prefix", default="web", help="Awalan nama berkas agar tidak bentrok")
    parser.add_argument(
        "--keep-empty", action="store_true", help="Sertakan gambar tanpa kotak sebagai latar"
    )
    args = parser.parse_args(argv)

    id_map = build_id_map(read_source_names(args.src), class_lookup(args.classes))
    pairs = find_pairs(args.src)
    if not pairs:
        raise SystemExit(f"Tidak ada pasangan images/labels di {args.src}")

    images_out = args.dataset_dir / "images" / args.split
    labels_out = args.dataset_dir / "labels" / args.split
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    added = skipped = boxes = 0
    per_class: dict[int, int] = {}
    for image, label in pairs:
        text = label.read_text(encoding="utf-8") if label.is_file() else ""
        try:
            lines = convert_label(text, id_map)
        except ValueError as error:
            raise SystemExit(f"{label}: {error}") from error
        if not lines and not args.keep_empty:
            skipped += 1
            continue
        stem = f"{args.prefix}_{normalize(image.stem)}"
        save_image(image, images_out / f"{stem}.jpg")
        (labels_out / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        added += 1
        boxes += len(lines)
        for line in lines:
            class_id = int(line.split()[0])
            per_class[class_id] = per_class.get(class_id, 0) + 1

    # Cache label lama harus dibuang supaya Ultralytics membaca ulang.
    for cache in (args.dataset_dir / "labels").glob("*.cache"):
        cache.unlink()

    if args.split == "train":
        listing = args.dataset_dir.parent / "splits" / "train.txt"
        if listing.is_file():
            with listing.open("a", encoding="utf-8") as handle:
                for path in sorted(images_out.glob(f"{args.prefix}_*.jpg")):
                    entry = f"images/train/{path.name}"
                    handle.write(entry + "\n")
    else:
        write_realworld_yaml(args.dataset_dir, args.dataset_dir.parent.parent / "configs" / "realworld.yaml", args.classes)

    names = {c["id"]: c["display_name"] for c in json.loads(args.classes.read_text(encoding="utf-8"))}
    print(f"Ditambahkan: {added} gambar, {boxes} kotak ke split '{args.split}' (dilewati tanpa kotak: {skipped})")
    for class_id in sorted(per_class):
        print(f"  {names[class_id]}: {per_class[class_id]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
