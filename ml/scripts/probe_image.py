"""Lihat skor kelas model ONNX untuk satu foto, tanpa ambang apa pun.

Berguna saat aplikasi menjawab "tidak ada hidangan dikenali": skrip ini
menunjukkan kelas apa yang sebenarnya paling mendekati dan seberapa jauh
skornya dari ambang `conf_threshold`.

    python scripts/probe_image.py foto.jpg --model ../web/models/best.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SIZE = 640


def letterbox(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Ubah ukuran dengan menjaga rasio, isi sisa dengan abu-abu 114."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = round(h * scale), round(w * scale)
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def class_scores(model: Path, image: Path) -> np.ndarray:
    """Skor maksimum tiap kelas di seluruh anchor, bentuk (jumlah_kelas,)."""
    import onnxruntime as ort

    img = cv2.imread(str(image))
    if img is None:
        raise SystemExit(f"Gambar tidak bisa dibaca: {image}")
    tensor = letterbox(img)[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
    session = ort.InferenceSession(str(model))
    out = session.run(None, {session.get_inputs()[0].name: tensor})[0][0]
    return out[4:].max(axis=1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "web" / "models" / "best.onnx")
    parser.add_argument("--classes", type=Path, default=REPO_ROOT / "data" / "classes.json")
    parser.add_argument("--thresholds", type=Path, default=REPO_ROOT / "data" / "thresholds.json")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args(argv)

    names = [c["display_name"] for c in json.loads(args.classes.read_text(encoding="utf-8"))]
    conf = json.loads(args.thresholds.read_text(encoding="utf-8"))["conf_threshold"]
    scores = class_scores(args.model, args.image)
    order = np.argsort(-scores)[: args.top]
    print(f"Ambang deteksi aplikasi: {conf}")
    for i in order:
        mark = "lolos" if scores[i] >= conf else "di bawah ambang"
        print(f"{names[i]:<16} {scores[i]:.3f}  {mark}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
