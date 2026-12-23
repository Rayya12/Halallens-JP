"""Mengevaluasi status halal, recall MERAH, MERAH lolos, dan akurasi status (Lapis 2).

Mencocokkan ground truth dan prediksi (IoU >= 0.5, greedy berdasarkan confidence),
lalu menerapkan aturan status yang identik dengan `web/lib/halal/status.ts`:
1. Basis pengetahuan dari `data/halal_kb.json`.
2. Eskalasi MERAH: jika kelas teratas bukan MERAH tetapi ada kelas MERAH dengan
   skor >= `T_RED`, status dinaikkan menjadi minimal KUNING.
3. Tidak yakin: jika confidence < `T_UNSURE`, kotak tidak pernah berstatus HIJAU.

Contoh:
    python scripts/eval_status.py --preds-json reports/yolo_preds_test.json \
        --dataset-dir datasets/yolo --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"

GT_STATUSES = ("MERAH", "KUNING", "HIJAU")
PRED_STATUSES = ("MERAH", "KUNING", "HIJAU", "TIDAK_TERDETEKSI")


def load_halal_metadata(
    data_dir: Path = DEFAULT_DATA_DIR,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Memuat classes.json, halal_kb.json, dan thresholds.json."""
    classes = json.loads((data_dir / "classes.json").read_text(encoding="utf-8"))
    kb = json.loads((data_dir / "halal_kb.json").read_text(encoding="utf-8"))
    thresholds = json.loads((data_dir / "thresholds.json").read_text(encoding="utf-8"))
    return classes, kb, thresholds


def evaluate_dish_status(
    class_id: int,
    confidence: float,
    scores: Sequence[float] | None,
    classes: Sequence[dict[str, Any]],
    kb: dict[str, dict[str, Any]],
    thresholds: dict[str, Any],
    *,
    apply_escalation: bool = True,
    apply_unsure: bool = True,
) -> dict[str, Any]:
    """Menentukan status halal akhir satu deteksi, identik dengan `web/lib/halal/status.ts`."""
    if class_id < 0 or class_id >= len(classes):
        raise ValueError(f"Class ID {class_id} tidak ditemukan di classes.json")
    cls = classes[class_id]
    key = cls["key"]
    if key not in kb:
        raise ValueError(f"Class key '{key}' tidak ditemukan di halal_kb.json")
    kb_entry = kb[key]

    status: str = kb_entry["status"]
    reason: str = kb_entry["reason"]
    escalated = False
    t_unsure = float(thresholds.get("T_UNSURE", 0.5))
    t_red = float(thresholds.get("T_RED", 0.2))
    uncertain = confidence < t_unsure

    if apply_escalation and status != "MERAH" and scores is not None:
        best_red_class: dict[str, Any] | None = None
        best_red_score = -1.0
        for candidate in classes:
            cand_kb = kb.get(candidate["key"])
            if not cand_kb or cand_kb["status"] != "MERAH":
                continue
            cand_id = int(candidate["id"])
            score = float(scores[cand_id]) if cand_id < len(scores) else 0.0
            if score >= t_red and score > best_red_score:
                best_red_score = score
                best_red_class = candidate

        if best_red_class is not None:
            status = "KUNING"
            escalated = True
            red_reason = kb[best_red_class["key"]]["reason"].rstrip(".")
            reason = f"Perlu dicek: mirip {best_red_class['display_name']} ({red_reason})."

    if apply_unsure and uncertain and status == "HIJAU":
        status = "KUNING"

    return {
        "class_key": key,
        "display_name": cls["display_name"],
        "confidence": confidence,
        "status": status,
        "reason": reason,
        "uncertain": uncertain,
        "escalated": escalated,
    }


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Menghitung IoU dua kotak [x1, y1, x2, y2]."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def match_predictions(
    gt_boxes: Sequence[dict[str, Any]],
    pred_boxes: Sequence[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> list[tuple[int, int | None]]:
    """Mencocokkan GT dengan prediksi secara greedy berdasarkan confidence tertinggi."""
    sorted_pred_indices = sorted(
        range(len(pred_boxes)),
        key=lambda idx: float(pred_boxes[idx]["confidence"]),
        reverse=True,
    )
    gt_matched: dict[int, int] = {}

    for pred_idx in sorted_pred_indices:
        pred_box = pred_boxes[pred_idx]["box"]
        best_gt_idx: int | None = None
        best_iou = iou_threshold
        for gt_idx, gt in enumerate(gt_boxes):
            if gt_idx in gt_matched:
                continue
            iou = compute_iou(gt["box"], pred_box)
            if iou >= best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        if best_gt_idx is not None:
            gt_matched[best_gt_idx] = pred_idx

    return [(gt_idx, gt_matched.get(gt_idx)) for gt_idx in range(len(gt_boxes))]


def evaluate_status_dataset(
    gt_by_image: dict[str, list[dict[str, Any]]],
    preds_by_image: dict[str, list[dict[str, Any]]],
    classes: Sequence[dict[str, Any]],
    kb: dict[str, dict[str, Any]],
    thresholds: dict[str, Any],
    *,
    iou_threshold: float = 0.5,
    min_conf: float = 0.0,
    apply_escalation: bool = True,
    apply_unsure: bool = True,
) -> dict[str, Any]:
    """Menghitung recall MERAH, MERAH lolos, akurasi status, dan matriks konfusi."""
    matrix: dict[str, dict[str, int]] = {
        gt_s: {pred_s: 0 for pred_s in PRED_STATUSES} for gt_s in GT_STATUSES
    }
    escalated_count = 0
    uncertain_count = 0

    for image_id, gt_boxes in gt_by_image.items():
        raw_preds = preds_by_image.get(image_id, [])
        pred_boxes = (
            [p for p in raw_preds if float(p["confidence"]) >= min_conf]
            if min_conf > 0.0
            else raw_preds
        )
        matches = match_predictions(gt_boxes, pred_boxes, iou_threshold=iou_threshold)

        for gt_idx, pred_idx in matches:
            gt_cls_id = int(gt_boxes[gt_idx]["class_id"])
            gt_status = kb[classes[gt_cls_id]["key"]]["status"]

            if pred_idx is None:
                matrix[gt_status]["TIDAK_TERDETEKSI"] += 1
                continue

            pred = pred_boxes[pred_idx]
            result = evaluate_dish_status(
                class_id=int(pred["class_id"]),
                confidence=float(pred["confidence"]),
                scores=pred.get("scores"),
                classes=classes,
                kb=kb,
                thresholds=thresholds,
                apply_escalation=apply_escalation,
                apply_unsure=apply_unsure,
            )
            if result["escalated"]:
                escalated_count += 1
            if result["uncertain"]:
                uncertain_count += 1
            matrix[gt_status][result["status"]] += 1

    total_gt = sum(sum(row.values()) for row in matrix.values())
    total_merah = sum(matrix["MERAH"].values())
    merah_correct = matrix["MERAH"]["MERAH"]
    merah_leaked = matrix["MERAH"]["HIJAU"] + matrix["MERAH"]["TIDAK_TERDETEKSI"]
    status_correct = sum(matrix[s][s] for s in GT_STATUSES)

    return {
        "total_gt": total_gt,
        "total_merah": total_merah,
        "recall_merah": round(merah_correct / total_merah, 6) if total_merah > 0 else 0.0,
        "merah_lolos": round(merah_leaked / total_merah, 6) if total_merah > 0 else 0.0,
        "status_accuracy": round(status_correct / total_gt, 6) if total_gt > 0 else 0.0,
        "escalated_count": escalated_count,
        "uncertain_count": uncertain_count,
        "confusion_matrix": matrix,
    }


def load_yolo_gt_by_image(dataset_dir: Path, split: str) -> dict[str, list[dict[str, Any]]]:
    """Memuat ground truth kotak [x1, y1, x2, y2] dari label YOLO dan ukuran gambar."""
    from PIL import Image

    images_dir = dataset_dir / "images" / split
    labels_dir = dataset_dir / "labels" / split
    if not images_dir.is_dir():
        raise SystemExit(f"Folder gambar tidak ditemukan: {images_dir}")

    gt_by_image: dict[str, list[dict[str, Any]]] = {}
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        with Image.open(img_path) as img:
            width, height = img.size

        label_path = labels_dir / f"{img_path.stem}.txt"
        boxes: list[dict[str, Any]] = []
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                cx, cy, w, h = (float(x) for x in parts[1:])
                x1 = (cx - w / 2.0) * width
                y1 = (cy - h / 2.0) * height
                x2 = (cx + w / 2.0) * width
                y2 = (cy + h / 2.0) * height
                boxes.append({"class_id": cls_id, "box": [x1, y1, x2, y2]})
        gt_by_image[img_path.name] = boxes
    return gt_by_image


def load_preds_json(preds_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Memuat file JSON prediksi per gambar."""
    payload = json.loads(preds_path.read_text(encoding="utf-8"))
    if "predictions" in payload and isinstance(payload["predictions"], dict):
        return payload["predictions"]
    if isinstance(payload, dict):
        return payload
    raise ValueError(f"Format prediksi tidak dikenal di {preds_path}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi status halal Lapis 2 (recall MERAH & akurasi status).")
    parser.add_argument("--preds-json", type=Path, required=True, help="File JSON prediksi dari eval_yolo/eval_gdino.")
    parser.add_argument("--gt-json", type=Path, help="File JSON GT per gambar (opsional, alternatif --dataset-dir).")
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "ml" / "datasets" / "yolo")
    parser.add_argument("--split", default="test", help="Nama split GT (mis. test, val, test_low_quality, realworld).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--iou", type=float, default=0.5, help="Ambang IoU pencocokan GT-prediksi.")
    parser.add_argument(
        "--min-conf",
        type=float,
        default=0.0,
        help="Saring prediksi di bawah ambang confidence sebelum mencocokkan GT (mis. 0.25).",
    )
    parser.add_argument("--out-json", type=Path, help="Simpan hasil evaluasi status ke JSON.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    classes, kb, thresholds = load_halal_metadata(args.data_dir)
    preds_by_image = load_preds_json(args.preds_json)

    if args.gt_json is not None:
        gt_by_image = json.loads(args.gt_json.read_text(encoding="utf-8"))
    else:
        gt_by_image = load_yolo_gt_by_image(args.dataset_dir, args.split)

    without_esc = evaluate_status_dataset(
        gt_by_image,
        preds_by_image,
        classes,
        kb,
        thresholds,
        iou_threshold=args.iou,
        min_conf=args.min_conf,
        apply_escalation=False,
        apply_unsure=True,
    )
    with_esc = evaluate_status_dataset(
        gt_by_image,
        preds_by_image,
        classes,
        kb,
        thresholds,
        iou_threshold=args.iou,
        min_conf=args.min_conf,
        apply_escalation=True,
        apply_unsure=True,
    )

    report = {
        "preds_json": args.preds_json.as_posix(),
        "iou_threshold": args.iou,
        "thresholds": thresholds,
        "without_escalation": without_esc,
        "with_escalation": with_esc,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
