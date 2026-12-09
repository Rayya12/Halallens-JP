"""Mengevaluasi performa deteksi model YOLOv11 (Lapis 1) pada test/val set.

Menjalankan model `.pt` (Ultralytics) atau `.onnx` (ONNX Runtime), menghitung
mAP@0.5 dan mAP@0.5:0.95 via `pycocotools`, mencatat waktu inferensi rata-rata
(ms/gambar), dan menyimpan prediksi per gambar ke JSON untuk `eval_status.py`.

Jika model berformat `.onnx` (ekspor tanpa NMS, output `[1, 4+24, 8400]`),
setiap kotak prediksi juga menyertakan vektor `scores` 24 kelas agar aturan
eskalasi MERAH di `eval_status.py` dapat diuji penuh.

Contoh di Colab:
    python scripts/eval_yolo.py --model ../web/models/best.onnx \
        --dataset-dir datasets/yolo --split test \
        --out-preds reports/yolo_preds_test.json \
        --out-metrics reports/yolo_metrics_test.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from eval_coco import compute_coco_metrics, load_split_gt, preds_to_coco_results

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"


def _compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def postprocess_onnx_output(
    output: Any,
    orig_width: int,
    orig_height: int,
    *,
    imgsz: int = 640,
    num_classes: int = 24,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> list[dict[str, Any]]:
    """Postprocess tensor ONNX `[1, 4+24, 8400]` identik dengan `web/lib/inference/postprocess.ts`."""
    import numpy as np

    arr = np.asarray(output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape[0] != 4 + num_classes:
        raise ValueError(f"Bentuk output ONNX tidak sesuai: {arr.shape}")

    scale = min(imgsz / orig_width, imgsz / orig_height)
    pad_x = (imgsz - orig_width * scale) / 2.0
    pad_y = (imgsz - orig_height * scale) / 2.0

    class_scores = arr[4:, :]  # [24, N]
    best_cls = np.argmax(class_scores, axis=0)
    best_conf = class_scores[best_cls, np.arange(arr.shape[1])]
    keep_mask = best_conf >= conf_threshold
    indices = np.where(keep_mask)[0]

    candidates: list[dict[str, Any]] = []
    for idx in indices:
        cx, cy, w, h = arr[0, idx], arr[1, idx], arr[2, idx], arr[3, idx]
        x1 = max(0.0, min(float(orig_width), (float(cx - w / 2.0) - pad_x) / scale))
        y1 = max(0.0, min(float(orig_height), (float(cy - h / 2.0) - pad_y) / scale))
        x2 = max(0.0, min(float(orig_width), (float(cx + w / 2.0) - pad_x) / scale))
        y2 = max(0.0, min(float(orig_height), (float(cy + h / 2.0) - pad_y) / scale))
        if x2 <= x1 or y2 <= y1:
            continue
        candidates.append(
            {
                "box": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
                "class_id": int(best_cls[idx]),
                "confidence": round(float(best_conf[idx]), 6),
                "scores": [round(float(s), 6) for s in class_scores[:, idx]],
            }
        )

    # Class-agnostic NMS
    candidates.sort(key=lambda item: item["confidence"], reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in candidates:
        if all(_compute_iou(cand["box"], prev["box"]) < iou_threshold for prev in kept):
            kept.append(cand)
    return kept


def _run_onnx_predictions(
    model_path: Path,
    images_dir: Path,
    image_names: Sequence[str],
    *,
    imgsz: int,
    conf: float,
    iou: float,
    num_classes: int,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageOps

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    available = set(ort.get_available_providers())
    chosen = [p for p in providers if p in available] or ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(model_path), providers=chosen)
    input_name = session.get_inputs()[0].name

    preds_by_image: dict[str, list[dict[str, Any]]] = {}
    total_ms = 0.0

    for name in image_names:
        img_path = images_dir / name
        with Image.open(img_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img).convert("RGB")
            orig_w, orig_h = img.size
            scale = min(imgsz / orig_w, imgsz / orig_h)
            new_w = round(orig_w * scale)
            new_h = round(orig_h * scale)
            resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
            canvas = Image.new("RGB", (imgsz, imgsz), (114, 114, 114))
            pad_x = (imgsz - new_w) // 2
            pad_y = (imgsz - new_h) // 2
            canvas.paste(resized, (pad_x, pad_y))
            tensor = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None, ...] / 255.0

        t0 = time.perf_counter()
        outputs = session.run(None, {input_name: tensor})
        total_ms += (time.perf_counter() - t0) * 1000.0

        preds_by_image[name] = postprocess_onnx_output(
            outputs[0],
            orig_w,
            orig_h,
            imgsz=imgsz,
            num_classes=num_classes,
            conf_threshold=conf,
            iou_threshold=iou,
        )

    ms_per_image = total_ms / len(image_names) if image_names else 0.0
    return preds_by_image, round(ms_per_image, 3)


def _run_pt_predictions(
    model_path: Path,
    images_dir: Path,
    image_names: Sequence[str],
    *,
    imgsz: int,
    conf: float,
    iou: float,
    device: str | None,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    from ultralytics import YOLO

    model = YOLO(str(model_path), task="detect")
    preds_by_image: dict[str, list[dict[str, Any]]] = {}
    total_ms = 0.0

    for name in image_names:
        img_path = images_dir / name
        t0 = time.perf_counter()
        result = model.predict(
            str(img_path),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            agnostic_nms=True,
            device=device,
            verbose=False,
        )[0]
        total_ms += (time.perf_counter() - t0) * 1000.0

        items: list[dict[str, Any]] = []
        boxes = result.boxes
        if boxes is not None:
            for box, score, cls_id in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True
            ):
                items.append(
                    {
                        "box": [round(float(v), 3) for v in box],
                        "class_id": int(cls_id),
                        "confidence": round(float(score), 6),
                    }
                )
        preds_by_image[name] = items

    ms_per_image = total_ms / len(image_names) if image_names else 0.0
    return preds_by_image, round(ms_per_image, 3)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi deteksi YOLOv11 Lapis 1 via pycocotools.")
    parser.add_argument("--model", type=Path, required=True, help="Path model .onnx atau .pt.")
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "ml" / "datasets" / "yolo")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001, help="Ambang confidence rendah untuk kurva mAP COCO.")
    parser.add_argument("--iou", type=float, default=0.45, help="Ambang IoU NMS.")
    parser.add_argument("--device", default=None, help="Device untuk model .pt (mis. '0' atau 'cpu').")
    parser.add_argument("--out-preds", type=Path, required=True, help="Output JSON prediksi per gambar.")
    parser.add_argument("--out-metrics", type=Path, help="Output JSON metrik Lapis 1.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.model.is_file():
        raise SystemExit(f"Model tidak ditemukan: {args.model}")

    classes = json.loads((args.data_dir / "classes.json").read_text(encoding="utf-8"))
    gt_by_image, _, coco_gt_dict = load_split_gt(args.dataset_dir, args.split, classes)
    images_dir = args.dataset_dir / "images" / args.split
    image_names = sorted(gt_by_image.keys())

    if args.model.suffix.lower() == ".onnx":
        preds_by_image, ms_per_image = _run_onnx_predictions(
            args.model,
            images_dir,
            image_names,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            num_classes=len(classes),
        )
    else:
        preds_by_image, ms_per_image = _run_pt_predictions(
            args.model,
            images_dir,
            image_names,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
        )

    coco_results = preds_to_coco_results(preds_by_image, coco_gt_dict)
    coco_metrics = compute_coco_metrics(coco_gt_dict, coco_results, classes)

    preds_payload = {
        "model": args.model.as_posix(),
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "ms_per_image": ms_per_image,
        "predictions": preds_by_image,
    }
    args.out_preds.parent.mkdir(parents=True, exist_ok=True)
    args.out_preds.write_text(json.dumps(preds_payload, ensure_ascii=False) + "\n", encoding="utf-8")

    metrics_payload = {
        "model": args.model.name,
        "split": args.split,
        "images": len(image_names),
        "ms_per_image": ms_per_image,
        **coco_metrics,
    }
    print(json.dumps({"map50": metrics_payload["map50"], "map50_95": metrics_payload["map50_95"], "ms_per_image": ms_per_image}, indent=2))

    if args.out_metrics is not None:
        args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.out_metrics.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
