"""Membuat hasil referensi (golden) dari best.onnx untuk tes postprocess TypeScript.

Menjalankan model ONNX pada beberapa gambar test dengan `agnostic_nms=True`, lalu
menyimpan kotak dalam koordinat foto asli. Hasilnya dibandingkan dengan
`web/lib/inference/postprocess.ts` (toleransi kotak 2 px, skor 0.01).

Catatan lisensi: gambar UECFOOD-256 hanya untuk riset. Jangan commit gambar ke
repo publik; simpan golden JSON saja dan sediakan gambarnya terpisah.

Contoh:
    python scripts/make_golden.py --model ../../web/models/best.onnx
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    classes = json.loads((REPO_ROOT / "data" / "classes.json").read_text(encoding="utf-8"))
    class_keys = {int(entry["id"]): entry["key"] for entry in classes}

    split_file = args.splits / "test.txt"
    if not split_file.is_file():
        raise SystemExit(f"Daftar test tidak ditemukan: {split_file}")
    listing = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not listing:
        raise SystemExit(f"{split_file} kosong")
    images = [args.images / line.removeprefix("images/") for line in listing[: args.limit]]
    missing = [path for path in images if not path.is_file()]
    if missing:
        raise SystemExit(f"Gambar test tidak ditemukan: {missing[0]}")

    if not args.model.is_file():
        raise SystemExit(f"Model ONNX tidak ditemukan: {args.model}")
    from ultralytics import YOLO  # impor lambat: tes tidak butuh ultralytics

    model = YOLO(str(args.model), task="detect")
    # best.onnx diekspor dengan batch tetap 1 (dynamic=False), sama seperti di web.
    # Satu list berisi N gambar akan dikirim sebagai batch N dan ditolak ONNX Runtime,
    # jadi prediksi dijalankan satu gambar per panggilan.
    # device="cpu" agar hasil setara dengan onnxruntime-node (CPU) di Next.js.
    results = [
        model.predict(
            str(path),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            agnostic_nms=True,
            device="cpu",
            verbose=False,
        )[0]
        for path in images
    ]

    payload = {
        "model": args.model.as_posix(),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "agnostic_nms": True,
        "images": [],
    }
    for path, result in zip(images, results, strict=True):
        height, width = (int(value) for value in result.orig_shape[:2])
        detections = []
        boxes = result.boxes
        if boxes is not None:
            for box, confidence, class_id in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True
            ):
                detections.append(
                    {
                        "class_id": int(class_id),
                        "class_key": class_keys.get(int(class_id), "?"),
                        "confidence": round(float(confidence), 6),
                        "box": [round(float(value), 3) for value in box],
                    }
                )
        payload["images"].append(
            {
                "file": path.name,
                "width": width,
                "height": height,
                "detections": detections,
            }
        )
        if args.copy_images:
            image_dir = args.out / "images"
            image_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, image_dir / path.name)

    args.out.mkdir(parents=True, exist_ok=True)
    args.out.joinpath("golden.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Golden: {args.out / 'golden.json'} ({len(payload['images'])} gambar)")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", type=Path, default=REPO_ROOT / "web" / "models" / "best.onnx"
    )
    parser.add_argument(
        "--images", type=Path, default=REPO_ROOT / "ml" / "datasets" / "yolo" / "images"
    )
    parser.add_argument(
        "--splits", type=Path, default=REPO_ROOT / "ml" / "datasets" / "splits"
    )
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "web" / "tests" / "golden")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help=(
            "Salin gambar test ke <out>/images supaya tes TypeScript bisa jalan. "
            "Folder itu di-.gitignore (lisensi research only)."
        ),
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())