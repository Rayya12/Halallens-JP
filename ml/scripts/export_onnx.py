"""Mengekspor bobot YOLOv11 hasil training ke ONNX tanpa NMS bawaan.

Output yang diharapkan: tensor `[1, 4+24, N]` sehingga aplikasi menerima skor
semua kelas per kotak (dibutuhkan aturan eskalasi MERAH di Fase 3).

Contoh:
    python scripts/export_onnx.py --weights runs/y11s_640/weights/best.pt \
        --dest ../../web/models/best.onnx
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.weights.is_file():
        raise SystemExit(f"Bobot tidak ditemukan: {args.weights}")
    from ultralytics import YOLO  # impor lambat: tes tidak butuh ultralytics

    model = YOLO(str(args.weights))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=True,
            dynamic=False,
        )
    )
    print(f"ONNX: {exported}")
    if args.dest is not None:
        args.dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exported, args.dest)
        print(f"Disalin ke: {args.dest}")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--weights",
        type=Path,
        default=REPO_ROOT / "ml" / "runs" / "y11s_640" / "weights" / "best.pt",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Salin hasil ekspor ke path ini, mis. web/models/best.onnx",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
