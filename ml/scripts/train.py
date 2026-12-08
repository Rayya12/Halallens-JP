"""Melatih YOLOv11 untuk 24 kelas HalalLens-JP.

Dijalankan di Colab (GPU). Skrip ini tidak dijalankan oleh agen karena butuh
dataset dan GPU; lihat `ml/notebooks/colab_train.ipynb`.

Contoh:
    python scripts/train.py --data configs/halallens.yaml --model yolo11s.pt \
        --name y11s_640 --project /content/drive/MyDrive/halallens/runs

Lanjutkan run yang terputus (mis. kuota Colab habis):
    python scripts/train.py --name y11s_640 \
        --project /content/drive/MyDrive/halallens/runs --resume
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_dir(args: argparse.Namespace) -> Path:
    """Folder run Ultralytics: `<project>/<name>`."""
    return args.project / args.name


def check_run_dir(args: argparse.Namespace) -> None:
    """Cegah run lama tertimpa tanpa disengaja."""
    if args.resume or args.exist_ok:
        return
    target = run_dir(args)
    if target.exists() and any(target.iterdir()):
        raise SystemExit(
            f"Folder run sudah ada: {target}\n"
            "Gunakan --resume untuk melanjutkan, atau --exist-ok untuk menimpa."
        )


def start_weights(args: argparse.Namespace) -> tuple[str, bool]:
    """Kembalikan (bobot awal, resume) untuk `model.train`.

    Saat `--resume`, training melanjutkan `last.pt` di folder run yang sama
    supaya run yang terputus (mis. kuota Colab habis) tidak hilang.
    """
    if not args.resume:
        return args.model, False
    last = run_dir(args) / "weights" / "last.pt"
    if not last.is_file():
        raise SystemExit(
            f"Checkpoint untuk resume tidak ditemukan: {last}\n"
            "Jalankan tanpa --resume untuk memulai run baru."
        )
    return str(last), True


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    check_run_dir(args)
    weights, resume = start_weights(args)
    from ultralytics import YOLO  # impor lambat: tes tidak butuh ultralytics

    model = YOLO(weights)
    model.train(
        data=str(args.data),
        imgsz=args.imgsz,
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        seed=args.seed,
        deterministic=True,
        project=str(args.project),
        name=args.name,
        exist_ok=resume or args.exist_ok,
        resume=resume,
    )
    metrics = model.val(split="test")
    print("mAP50:", float(metrics.box.map50))
    print("mAP50-95:", float(metrics.box.map))
    print("bobot terbaik:", args.project / args.name / "weights" / "best.pt")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "ml" / "configs" / "halallens.yaml")
    parser.add_argument("--model", default="yolo11s.pt", help="Bobot awal COCO atau best.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch", type=int, default=-1, help="-1 = otomatis sesuai VRAM")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=Path, default=REPO_ROOT / "ml" / "runs")
    parser.add_argument("--name", default="y11s_640")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Lanjutkan training dari <project>/<name>/weights/last.pt",
    )
    parser.add_argument(
        "--exist-ok",
        action="store_true",
        help="Timpa folder run dengan nama sama (default: gagal agar run lama tidak hilang)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
