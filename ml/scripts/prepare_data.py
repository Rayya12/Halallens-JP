"""Menyiapkan dataset UECFOOD-256 (COCO) menjadi format YOLO untuk 24 kelas.

Alur kerja:

1. Menemukan anotasi COCO hasil ekstrak `hieupth/uec256_384` di folder mentah
   (split train dan val dikenali dari nama file atau folder).
2. Memetakan kategori COCO ke 24 kelas lewat `data/classes.json` (`uec_ids`).
   Gagal keras jika ada `uec_id` yang tidak ditemukan pada anotasi.
3. Menggabungkan foto yang muncul lebih dari sekali (hash isi file) dan
   menyatukan semua kotaknya.
4. Membuang kotak di luar 24 kelas. Gambar tanpa kotak tersisa dipakai sebagai
   latar (negatif) maksimal `negative_fraction`, kecuali kategorinya masuk
   daftar pantau babi di `data/data_policy.json`.
5. Mengubah kotak COCO `[x, y, w, h]` piksel menjadi YOLO `class cx cy w h`.
6. Split: anotasi val HF menjadi test; anotasi train dibagi 90/10 menjadi
   train/val secara stratifikasi per kelas dominan dengan seed tetap.
7. Menulis dataset YOLO, `splits/*.txt`, `configs/halallens.yaml`, dan
   `reports/data_stats.json`.

Contoh di Colab:

    python scripts/prepare_data.py --raw-dir datasets/raw --stats-only
    python scripts/prepare_data.py --raw-dir datasets/raw --out-dir datasets/yolo
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_RAW_DIR = REPO_ROOT / "ml" / "datasets" / "raw"
DEFAULT_OUT_DIR = REPO_ROOT / "ml" / "datasets" / "yolo"
DEFAULT_CONFIG = REPO_ROOT / "ml" / "configs" / "halallens.yaml"
DEFAULT_REPORTS_DIR = REPO_ROOT / "ml" / "reports"
DEFAULT_SPLITS_DIR = REPO_ROOT / "ml" / "datasets" / "splits"
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
SPLITS = ("train", "val", "test")
BOX_FORMAT = "{:.6f}"

Box = tuple[int, tuple[float, float, float, float]]


@dataclass
class ImageRecord:
    """Satu foto unik beserta kotak kelas yang sudah ternormalisasi."""

    source: Path
    digest: str
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)
    original_uec_ids: set[int] = field(default_factory=set)
    _seen_boxes: set[Box] = field(default_factory=set, repr=False)

    def add_box(self, box: Box) -> None:
        if box in self._seen_boxes:
            return
        self._seen_boxes.add(box)
        self.boxes.append(box)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    classes = load_classes(args.data_dir)
    uec_names = load_uec_names(args.data_dir)
    policy = load_policy(args.data_dir)

    seed = args.seed if args.seed is not None else int(policy["seed"])
    negative_fraction = (
        args.negative_fraction
        if args.negative_fraction is not None
        else float(policy["negative_fraction"])
    )
    min_boxes = (
        args.min_boxes if args.min_boxes is not None else int(policy["min_boxes_per_class"])
    )
    watchlist = frozenset(int(value) for value in policy["negative_exclude_uec_ids"])

    uec_to_class = {
        int(uec_id): int(entry["id"])
        for entry in classes
        for uec_id in entry["uec_ids"]
    }
    annotation_payloads = load_annotations(args.raw_dir, args.annotations)
    category_maps = resolve_all_categories(annotation_payloads, uec_names, classes)
    image_index = build_image_index(args.raw_dir)

    print(f"Kelas: {len(classes)} | kategori UEC dipakai: {len(uec_to_class)}")
    for split in ("train", "val"):
        print(f"Anotasi {split}: {annotation_payloads[split][0]}")

    collected: dict[str, list[ImageRecord]] = {}
    counters: dict[str, int] = defaultdict(int)
    for split in ("train", "val"):
        records, split_counters = collect_split(
            annotation_payloads[split][1],
            image_index,
            category_maps[split],
            uec_to_class,
            use_hash=not args.no_hash,
        )
        collected[split] = records
        for key, value in split_counters.items():
            counters[f"{split}.{key}"] += value

    train_records = collected["train"]
    positives = [record for record in train_records if record.boxes]
    negatives = [record for record in train_records if not record.boxes]
    kept_negatives, blocked_negatives = sample_negatives(
        negatives, negative_fraction, seed, watchlist
    )
    counters["negatives.excluded_watchlist"] += blocked_negatives
    counters["negatives.discarded"] += len(negatives) - blocked_negatives - len(kept_negatives)

    train, val = stratified_split(positives, fraction=float(policy["train_val_fraction"]), seed=seed)
    train = sorted(train + kept_negatives, key=lambda record: record.digest)
    test = sorted(collected["val"], key=lambda record: record.digest)

    stats = build_stats(
        {"train": train, "val": val, "test": test},
        classes,
        seed=seed,
        counters=counters,
        watchlist=watchlist,
        negative_fraction=negative_fraction,
    )
    print_summary(stats, min_boxes=min_boxes)
    check_box_sizes(train)

    write_json(args.reports / "data_stats.json", stats)
    print(f"Statistik: {args.reports / 'data_stats.json'}")
    if args.stats_only:
        print("Mode --stats-only: dataset YOLO tidak ditulis.")
        return 0

    if not args.no_clean:
        clean_output(args.out_dir)
    listings = {
        "train": write_split(args.out_dir, "train", train),
        "val": write_split(args.out_dir, "val", val),
        "test": write_split(args.out_dir, "test", test),
    }
    write_listings(args.splits_dir, listings)
    write_dataset_yaml(args.config, args.out_dir, classes)
    print(f"Dataset YOLO: {args.out_dir}")
    print(f"Config: {args.config}")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--negative-fraction", type=float, default=None)
    parser.add_argument("--min-boxes", type=int, default=None)
    parser.add_argument(
        "--annotations",
        nargs="*",
        default=None,
        metavar="SPLIT=PATH",
        help="Tentukan manual file anotasi, mis. train=.../a.json val=.../b.json",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Hanya hitung dan cetak statistik, tidak menulis dataset YOLO.",
    )
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="Gabungkan foto berdasarkan nama file, bukan hash isi (lebih cepat).",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Jangan hapus isi images/, labels/, splits/ lama sebelum menulis.",
    )
    return parser.parse_args(argv)


def load_classes(data_dir: Path) -> list[dict[str, Any]]:
    payload = json.loads((data_dir / "classes.json").read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise SystemExit(f"classes.json tidak valid: {data_dir / 'classes.json'}")
    return payload


def load_uec_names(data_dir: Path) -> dict[int, str]:
    path = data_dir / "uec256_categories.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return {int(row["uec_id"]): row["uec_name"] for row in reader}


def load_policy(data_dir: Path) -> dict[str, Any]:
    return json.loads((data_dir / "data_policy.json").read_text(encoding="utf-8"))


def normalize_name(value: str) -> str:
    return " ".join(value.replace("_", " ").lower().split())


def resolve_categories(
    categories: Iterable[dict[str, Any]], uec_names: dict[int, str]
) -> dict[int, int | None]:
    """Petakan id kategori COCO ke id UEC (None jika tidak dikenal)."""
    by_name = {normalize_name(name): uec_id for uec_id, name in uec_names.items()}
    mapping: dict[int, int | None] = {}
    for category in categories:
        category_id = category.get("id")
        if category_id is None:
            continue
        name = normalize_name(str(category.get("name", "")))
        uec_id = by_name.get(name)
        if uec_id is None and isinstance(category_id, int) and category_id in uec_names:
            uec_id = category_id
        mapping[int(category_id)] = uec_id
    return mapping


def resolve_all_categories(
    annotation_payloads: dict[str, tuple[Path, dict[str, Any]]],
    uec_names: dict[int, str],
    classes: list[dict[str, Any]],
) -> dict[str, dict[int, int | None]]:
    category_maps = {
        split: resolve_categories(payload["categories"], uec_names)
        for split, (_, payload) in annotation_payloads.items()
    }
    needed = {int(uec_id) for entry in classes for uec_id in entry["uec_ids"]}
    available = {
        uec_id
        for mapping in category_maps.values()
        for uec_id in mapping.values()
        if uec_id is not None
    }
    missing = sorted(needed - available)
    if missing:
        daftar = ", ".join(f"{uec_id} ({uec_names.get(uec_id, '?')})" for uec_id in missing)
        raise SystemExit(
            "Kategori UEC berikut tidak ditemukan di anotasi COCO: "
            f"{daftar}. Periksa nama kategori atau jalankan --annotations manual."
        )
    return category_maps


def load_annotations(
    raw_dir: Path, overrides: list[str] | None
) -> dict[str, tuple[Path, dict[str, Any]]]:
    if overrides:
        return load_annotation_overrides(overrides)
    if not raw_dir.is_dir():
        raise SystemExit(
            f"Folder dataset tidak ditemukan: {raw_dir}. Unduh dan ekstrak zip UECFOOD-256 dulu."
        )
    found: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in sorted(raw_dir.rglob("*.json")):
        split = detect_split(path)
        if split is None or split in found:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not {"images", "annotations", "categories"} <= set(payload):
            continue
        found[split] = (path, payload)
    missing = {"train", "val"} - set(found)
    if missing:
        raise SystemExit(
            f"Anotasi COCO untuk split {sorted(missing)} tidak ditemukan di {raw_dir}. "
            "Pakai --annotations train=PATH val=PATH jika strukturnya berbeda."
        )
    return found


def load_annotation_overrides(
    overrides: list[str],
) -> dict[str, tuple[Path, dict[str, Any]]]:
    found: dict[str, tuple[Path, dict[str, Any]]] = {}
    for item in overrides:
        if "=" not in item:
            raise SystemExit(f"Format --annotations salah: {item!r} (pakai train=PATH)")
        split, raw_path = item.split("=", 1)
        split = split.strip().lower()
        if split not in {"train", "val"}:
            raise SystemExit(f"Split tidak dikenal pada --annotations: {split!r}")
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise SystemExit(f"File anotasi tidak ditemukan: {path}")
        found[split] = (path, json.loads(path.read_text(encoding="utf-8")))
    missing = {"train", "val"} - set(found)
    if missing:
        raise SystemExit(f"--annotations belum lengkap, kurang: {sorted(missing)}")
    return found


def detect_split(path: Path) -> str | None:
    parts = [part.lower() for part in path.parts]
    name = path.name.lower()
    if "train" in parts or "train" in name:
        return "train"
    if "val" in parts or "val" in name or "valid" in name:
        return "val"
    return None


def build_image_index(raw_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in sorted(raw_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            index.setdefault(path.name, path)
    return index


def digest_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_split(
    payload: dict[str, Any],
    image_index: dict[str, Path],
    category_map: dict[int, int | None],
    uec_to_class: dict[int, int],
    use_hash: bool,
) -> tuple[list[ImageRecord], dict[str, int]]:
    counters: dict[str, int] = defaultdict(int)
    records: dict[str, ImageRecord] = {}
    annotations_by_image: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for annotation in payload.get("annotations", []):
        annotations_by_image[annotation.get("image_id")].append(annotation)

    for image in payload.get("images", []):
        file_name = str(image.get("file_name", ""))
        width = int(image.get("width") or 0)
        height = int(image.get("height") or 0)
        source = image_index.get(Path(file_name).name)
        if source is None:
            counters["missing_images"] += 1
            continue
        if width <= 0 or height <= 0:
            counters["missing_size"] += 1
            continue

        key = digest_file(source) if use_hash else Path(file_name).as_posix().lower()
        record = records.get(key)
        if record is None:
            record = ImageRecord(source=source, digest=key, width=width, height=height)
            records[key] = record
        else:
            counters["duplicate_images"] += 1

        for annotation in annotations_by_image.get(image.get("id"), []):
            uec_id = category_map.get(annotation.get("category_id"))
            if uec_id is None:
                counters["unknown_category_boxes"] += 1
                continue
            record.original_uec_ids.add(uec_id)
            class_id = uec_to_class.get(uec_id)
            if class_id is None:
                counters["unmapped_boxes"] += 1
                continue
            box = convert_bbox(annotation.get("bbox", []), width, height, class_id)
            if box is None:
                counters["invalid_boxes"] += 1
                continue
            record.add_box(box)

    return list(records.values()), dict(counters)


MIN_BOX_PIXELS = 2.0


def convert_bbox(
    bbox: Iterable[float], width: int, height: int, class_id: int
) -> Box | None:
    """Ubah bbox COCO [x, y, w, h] menjadi YOLO (cx, cy, w, h) ternormalisasi.

    Dataset `hieupth/uec256_384` menyimpan bbox sudah ternormalisasi 0-1
    (bukan piksel), jadi nilai <= 1 diubah ke piksel dulu sebelum diproses.
    Kotak dipotong ke dalam gambar dan kotak < 2 px dibuang.
    """
    values = [float(value) for value in bbox]
    if len(values) != 4 or width <= 0 or height <= 0:
        return None
    x, y, box_width, box_height = values
    if box_width <= 0 or box_height <= 0:
        return None
    if max(values) <= 1.0:
        x, y = x * width, y * height
        box_width, box_height = box_width * width, box_height * height
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + box_width), min(float(height), y + box_height)
    clipped_width, clipped_height = x2 - x1, y2 - y1
    if clipped_width < MIN_BOX_PIXELS or clipped_height < MIN_BOX_PIXELS:
        return None
    return (
        int(class_id),
        (
            round((x1 + clipped_width / 2) / width, 6),
            round((y1 + clipped_height / 2) / height, 6),
            round(clipped_width / width, 6),
            round(clipped_height / height, 6),
        ),
    )


def dominant_class(record: ImageRecord) -> int:
    counts: dict[int, int] = defaultdict(int)
    for class_id, _ in record.boxes:
        counts[class_id] += 1
    return max(sorted(counts), key=lambda class_id: counts[class_id])


def sample_negatives(
    records: list[ImageRecord],
    fraction: float,
    seed: int,
    watchlist: frozenset[int],
) -> tuple[list[ImageRecord], int]:
    """Ambil sebagian gambar tanpa kotak sebagai latar, kecuali yang berpantau babi."""
    allowed: list[ImageRecord] = []
    blocked = 0
    for record in records:
        if record.original_uec_ids & watchlist:
            blocked += 1
        else:
            allowed.append(record)
    allowed.sort(key=lambda record: record.digest)
    rng = random.Random(f"{seed}:negative")
    rng.shuffle(allowed)
    keep = min(len(allowed), max(0, round(len(allowed) * fraction)))
    return sorted(allowed[:keep], key=lambda record: record.digest), blocked


def stratified_split(
    records: list[ImageRecord], fraction: float, seed: int
) -> tuple[list[ImageRecord], list[ImageRecord]]:
    buckets: dict[int, list[ImageRecord]] = defaultdict(list)
    for record in records:
        buckets[dominant_class(record)].append(record)

    train: list[ImageRecord] = []
    val: list[ImageRecord] = []
    for class_id in sorted(buckets):
        items = sorted(buckets[class_id], key=lambda record: record.digest)
        random.Random(f"{seed}:{class_id}").shuffle(items)
        count = len(items)
        if count >= 2:
            n_val = min(max(1, round(count * fraction)), count - 1)
        else:
            n_val = 0
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    return (
        sorted(train, key=lambda record: record.digest),
        sorted(val, key=lambda record: record.digest),
    )


def summarize(records: list[ImageRecord], classes: list[dict[str, Any]]) -> dict[str, Any]:
    per_class = {
        entry["key"]: {"display_name": entry["display_name"], "boxes": 0, "images": 0}
        for entry in classes
    }
    boxes = 0
    negatives = 0
    for record in records:
        if not record.boxes:
            negatives += 1
        seen: set[str] = set()
        for class_id, _ in record.boxes:
            entry = classes[class_id]
            per_class[entry["key"]]["boxes"] += 1
            seen.add(entry["key"])
            boxes += 1
        for key in seen:
            per_class[key]["images"] += 1
    return {
        "images": len(records),
        "negatives": negatives,
        "boxes": boxes,
        "per_class": per_class,
    }


def build_stats(
    splits: dict[str, list[ImageRecord]],
    classes: list[dict[str, Any]],
    seed: int,
    counters: dict[str, int],
    watchlist: frozenset[int],
    negative_fraction: float,
) -> dict[str, Any]:
    return {
        "seed": seed,
        "negative_fraction": negative_fraction,
        "negative_watchlist": sorted(watchlist),
        "class_count": len(classes),
        "uec_id_count": sum(len(entry["uec_ids"]) for entry in classes),
        "counters": dict(sorted(counters.items())),
        "splits": {split: summarize(records, classes) for split, records in splits.items()},
        "classes": [
            {
                "id": entry["id"],
                "key": entry["key"],
                "display_name": entry["display_name"],
                "uec_ids": list(entry["uec_ids"]),
            }
            for entry in classes
        ],
    }


def print_summary(stats: dict[str, Any], min_boxes: int) -> None:
    print("\nringkasan split:")
    for split, summary in stats["splits"].items():
        print(
            f"  {split:<5} gambar={summary['images']:<6} kotak={summary['boxes']:<6} "
            f"latar={summary['negatives']}"
        )
    print("\ngambar per kelas (train/val/test):")
    for key in stats["splits"]["train"]["per_class"]:
        counts = " / ".join(
            str(stats["splits"][split]["per_class"][key]["images"]) for split in SPLITS
        )
        total = stats["splits"]["train"]["per_class"][key]["boxes"]
        flag = " < min" if total and total < min_boxes else ""
        print(f"  {key:<15} {counts:<14} kotak={total}{flag}")
    low = [
        key
        for key, entry in stats["splits"]["train"]["per_class"].items()
        if entry["boxes"] < min_boxes
    ]
    if low:
        print(
            f"\nPERINGATAN: {len(low)} kelas punya < {min_boxes} kotak di train: "
            + ", ".join(low)
        )
    if stats["counters"].get("negatives.excluded_watchlist"):
        print(
            "Gambar berpantau babi yang sengaja tidak dipakai sebagai latar: "
            f"{stats['counters']['negatives.excluded_watchlist']}"
        )


def check_box_sizes(records: list[ImageRecord], min_median_pixels: float = 4.0) -> None:
    """Gagal keras jika kotak terlalu kecil (tanda skala bbox salah)."""
    widths: list[float] = []
    heights: list[float] = []
    for record in records:
        for _, (_, _, box_width, box_height) in record.boxes:
            widths.append(box_width * record.width)
            heights.append(box_height * record.height)
    if not widths:
        raise SystemExit("Tidak ada kotak di split train. Periksa pemetaan kelas.")
    widths.sort()
    heights.sort()
    median_width = widths[len(widths) // 2]
    median_height = heights[len(heights) // 2]
    print(f"\nmedian ukuran kotak train: {median_width:.1f} x {median_height:.1f} px")
    if min(median_width, median_height) < min_median_pixels:
        raise SystemExit(
            f"Median ukuran kotak hanya {median_width:.1f} x {median_height:.1f} px. "
            "Kemungkinan skala bbox salah (piksel vs ternormalisasi)."
        )


def clean_output(out_dir: Path) -> None:
    """Hapus dataset lama supaya berkas yatim tidak ikut terpakai Ultralytics."""
    for name in ("images", "labels", "splits"):
        target = out_dir / name
        if target.is_dir():
            shutil.rmtree(target)


def write_split(out_dir: Path, split: str, records: list[ImageRecord]) -> list[str]:
    images_dir = out_dir / "images" / split
    labels_dir = out_dir / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    listing: list[str] = []
    for record in records:
        file_name = f"{record.digest[:12]}{record.source.suffix.lower()}"
        destination = images_dir / file_name
        link_or_copy(record.source, destination)
        lines = [
            f"{class_id} " + " ".join(BOX_FORMAT.format(value) for value in box)
            for class_id, box in sorted(record.boxes)
        ]
        label_text = "\n".join(lines) + ("\n" if lines else "")
        (labels_dir / f"{destination.stem}.txt").write_text(label_text, encoding="utf-8")
        listing.append(f"images/{split}/{file_name}")
    return listing


def write_listings(splits_dir: Path, listings: dict[str, list[str]]) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split, lines in listings.items():
        (splits_dir / f"{split}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )


def link_or_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def write_dataset_yaml(config: Path, out_dir: Path, classes: list[dict[str, Any]]) -> None:
    lines = [
        "# Dibuat otomatis oleh ml/scripts/prepare_data.py. Jangan diedit manual.",
        f"path: {out_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    lines.extend(f"  {entry['id']}: {entry['key']}" for entry in classes)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
