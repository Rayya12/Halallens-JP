"""Utilitas bersama evaluasi COCO (Lapis 1) untuk `eval_yolo.py` dan `eval_gdino.py`.

Memastikan ground truth dan metrik `pycocotools` (mAP@0.5, mAP@0.5:0.95, serta
metrik per kelas) dihitung identik untuk YOLOv11 dan Grounding DINO.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Any, Sequence

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def load_split_gt(
    dataset_dir: Path,
    split: str,
    classes: Sequence[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, tuple[int, int]], dict[str, Any]]:
    """Memuat GT dari dataset YOLO dan membangun struktur COCO GT dictionary."""
    from PIL import Image

    images_dir = dataset_dir / "images" / split
    labels_dir = dataset_dir / "labels" / split
    if not images_dir.is_dir():
        raise SystemExit(f"Folder gambar tidak ditemukan: {images_dir}")

    gt_by_image: dict[str, list[dict[str, Any]]] = {}
    image_sizes: dict[str, tuple[int, int]] = {}
    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    ann_id = 1

    img_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    for image_id, img_path in enumerate(img_paths, start=1):
        with Image.open(img_path) as img:
            width, height = img.size

        image_sizes[img_path.name] = (width, height)
        coco_images.append(
            {
                "id": image_id,
                "file_name": img_path.name,
                "width": width,
                "height": height,
            }
        )

        boxes: list[dict[str, Any]] = []
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                cx, cy, w, h = (float(val) for val in parts[1:])
                bw = w * width
                bh = h * height
                x1 = (cx - w / 2.0) * width
                y1 = (cy - h / 2.0) * height
                x2 = x1 + bw
                y2 = y1 + bh
                boxes.append({"class_id": cls_id, "box": [x1, y1, x2, y2]})
                coco_annotations.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": cls_id,
                        "bbox": [round(x1, 3), round(y1, 3), round(bw, 3), round(bh, 3)],
                        "area": round(max(0.0, bw) * max(0.0, bh), 3),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
        gt_by_image[img_path.name] = boxes

    coco_categories = [
        {"id": int(entry["id"]), "name": entry["key"]}
        for entry in classes
    ]
    coco_gt_dict = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": coco_categories,
    }
    return gt_by_image, image_sizes, coco_gt_dict


def preds_to_coco_results(
    preds_by_image: dict[str, list[dict[str, Any]]],
    coco_gt_dict: dict[str, Any],
) -> list[dict[str, Any]]:
    """Mengubah prediksi [x1, y1, x2, y2] per gambar ke format COCO results."""
    name_to_id = {img["file_name"]: int(img["id"]) for img in coco_gt_dict["images"]}
    results: list[dict[str, Any]] = []
    for file_name, preds in preds_by_image.items():
        image_id = name_to_id.get(file_name)
        if image_id is None:
            continue
        for pred in preds:
            x1, y1, x2, y2 = (float(v) for v in pred["box"])
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            results.append(
                {
                    "image_id": image_id,
                    "category_id": int(pred["class_id"]),
                    "bbox": [round(x1, 3), round(y1, 3), round(w, 3), round(h, 3)],
                    "score": round(float(pred["confidence"]), 6),
                }
            )
    return results


def compute_coco_metrics(
    coco_gt_dict: dict[str, Any],
    coco_results: list[dict[str, Any]],
    classes: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Menghitung mAP@0.5, mAP@0.5:0.95, dan metrik per kelas memakai `pycocotools`."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO()
    coco_gt.dataset = coco_gt_dict
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()

    if not coco_results:
        return {
            "map50": 0.0,
            "map50_95": 0.0,
            "per_class": {entry["key"]: {"ap50": 0.0, "ap50_95": 0.0, "recall50": 0.0} for entry in classes},
        }

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(coco_results)
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    map50_95 = float(evaluator.stats[0])
    map50 = float(evaluator.stats[1])

    # precision shape: [T, R, K, A, M], recall shape: [T, K, A, M]
    # T=0 -> IoU 0.50, A=0 -> all areas, M=-1 -> maxDets=100
    precision_arr = evaluator.eval["precision"]
    recall_arr = evaluator.eval["recall"]

    per_class: dict[str, dict[str, float]] = {}
    for k_idx, entry in enumerate(classes):
        p_all = precision_arr[:, :, k_idx, 0, -1]
        p_50 = precision_arr[0, :, k_idx, 0, -1]
        r_50 = recall_arr[0, k_idx, 0, -1]

        valid_all = p_all[p_all > -1]
        valid_50 = p_50[p_50 > -1]
        ap50_95 = float(valid_all.mean()) if valid_all.size > 0 else 0.0
        ap50 = float(valid_50.mean()) if valid_50.size > 0 else 0.0
        rec50 = float(r_50) if r_50 > -1 else 0.0

        per_class[entry["key"]] = {
            "ap50": round(ap50, 6),
            "ap50_95": round(ap50_95, 6),
            "recall50": round(rec50, 6),
        }

    return {
        "map50": round(map50, 6),
        "map50_95": round(map50_95, 6),
        "per_class": per_class,
    }
