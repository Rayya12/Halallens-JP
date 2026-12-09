"""Menggabungkan hasil evaluasi Lapis 1 & 2 menjadi `ml/reports/metrics.json`
serta memilih contoh kualitatif Lapis 3 ke `ml/reports/qualitative/`.

Contoh di Colab:
    python scripts/build_report.py \
        --yolo-metrics reports/yolo_metrics_test.json \
        --yolo-status reports/yolo_status_test.json \
        --gdino-uec-metrics reports/gdino_uec_metrics_test.json \
        --gdino-uec-status reports/gdino_uec_status_test.json \
        --gdino-desc-metrics reports/gdino_desc_metrics_test.json \
        --gdino-desc-status reports/gdino_desc_status_test.json \
        --out-metrics reports/metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from eval_status import evaluate_dish_status, load_halal_metadata, load_preds_json, load_yolo_gt_by_image, match_predictions

REPO_ROOT = Path(__file__).resolve().parents[2]
SIMILAR_PAIRS = frozenset(
    {
        ("katsudon", "tendon"),
        ("tendon", "katsudon"),
        ("oyakodon", "katsudon"),
        ("katsudon", "oyakodon"),
        ("ramen", "udon"),
        ("udon", "ramen"),
    }
)


def _row_from_parts(
    label: str,
    det_metrics: dict[str, Any],
    status_metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model": label,
        "map50": det_metrics.get("map50"),
        "map50_95": det_metrics.get("map50_95"),
        "recall_merah": status_metrics.get("recall_merah"),
        "merah_lolos": status_metrics.get("merah_lolos"),
        "status_accuracy": status_metrics.get("status_accuracy"),
        "ms_per_image": det_metrics.get("ms_per_image"),
        "confusion_matrix": status_metrics.get("confusion_matrix"),
    }


def build_metrics_report(
    *,
    yolo_metrics: dict[str, Any] | None = None,
    yolo_status: dict[str, Any] | None = None,
    gdino_uec_metrics: dict[str, Any] | None = None,
    gdino_uec_status: dict[str, Any] | None = None,
    gdino_desc_metrics: dict[str, Any] | None = None,
    gdino_desc_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Menyusun struktur `ml/reports/metrics.json` untuk `/evaluasi`."""
    rows: list[dict[str, Any]] = []

    if yolo_metrics and yolo_status:
        rows.append(
            _row_from_parts(
                "YOLOv11s fine-tuned",
                yolo_metrics,
                yolo_status["without_escalation"],
            )
        )
        rows.append(
            _row_from_parts(
                "YOLOv11s + eskalasi",
                yolo_metrics,
                yolo_status["with_escalation"],
            )
        )

    if gdino_uec_metrics and gdino_uec_status:
        rows.append(
            _row_from_parts(
                "Grounding DINO tiny (nama UEC)",
                gdino_uec_metrics,
                gdino_uec_status["without_escalation"],
            )
        )

    if gdino_desc_metrics and gdino_desc_status:
        rows.append(
            _row_from_parts(
                "Grounding DINO tiny (nama deskriptif)",
                gdino_desc_metrics,
                gdino_desc_status["without_escalation"],
            )
        )

    return {"models": rows}


def select_qualitative_examples(
    gt_by_image: dict[str, list[dict[str, Any]]],
    preds_by_image: dict[str, list[dict[str, Any]]],
    classes: Sequence[dict[str, Any]],
    kb: dict[str, dict[str, Any]],
    thresholds: dict[str, Any],
    *,
    limit_per_group: int = 5,
    iou_threshold: float = 0.5,
) -> dict[str, list[dict[str, Any]]]:
    """Memilih contoh berhasil, gagal, dan pasangan mirip untuk galeri Lapis 3."""
    success: list[dict[str, Any]] = []
    failure: list[dict[str, Any]] = []
    similar_pairs: list[dict[str, Any]] = []

    for image_name in sorted(gt_by_image.keys()):
        gt_boxes = gt_by_image[image_name]
        if not gt_boxes:
            continue
        pred_boxes = preds_by_image.get(image_name, [])
        matches = match_predictions(gt_boxes, pred_boxes, iou_threshold=iou_threshold)

        all_correct = True
        has_merah_leak = False
        has_similar_confusion = False
        notes: list[str] = []

        for gt_idx, pred_idx in matches:
            gt_key = classes[int(gt_boxes[gt_idx]["class_id"])]["key"]
            gt_status = kb[gt_key]["status"]

            if pred_idx is None:
                all_correct = False
                if gt_status == "MERAH":
                    has_merah_leak = True
                notes.append(f"{gt_key} ({gt_status}) tidak terdeteksi")
                continue

            pred = pred_boxes[pred_idx]
            res = evaluate_dish_status(
                class_id=int(pred["class_id"]),
                confidence=float(pred["confidence"]),
                scores=pred.get("scores"),
                classes=classes,
                kb=kb,
                thresholds=thresholds,
            )
            pred_key = res["class_key"]
            pred_status = res["status"]

            if (gt_key, pred_key) in SIMILAR_PAIRS:
                has_similar_confusion = True
                notes.append(f"Tertukar pasangan mirip: GT {gt_key} -> {pred_key} ({pred_status})")

            if pred_status != gt_status:
                all_correct = False
                if gt_status == "MERAH" and pred_status == "HIJAU":
                    has_merah_leak = True
                if (gt_key, pred_key) not in SIMILAR_PAIRS:
                    notes.append(f"Status GT {gt_key} ({gt_status}) diprediksi {pred_key} ({pred_status})")

        entry = {
            "image": image_name,
            "gt_count": len(gt_boxes),
            "pred_count": len(pred_boxes),
            "note": "; ".join(notes) if notes else "Semua hidangan dan status halal terdeteksi tepat.",
        }

        if has_similar_confusion and len(similar_pairs) < limit_per_group:
            similar_pairs.append(entry)
        if all_correct and len(success) < limit_per_group:
            success.append(entry)
        elif (not all_correct or has_merah_leak) and len(failure) < limit_per_group:
            failure.append(entry)

    return {
        "success": success,
        "failure": failure,
        "similar_pairs": similar_pairs,
    }


def _read_optional_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bangun metrics.json dan galeri kualitatif Fase 4.")
    parser.add_argument("--yolo-metrics", type=Path)
    parser.add_argument("--yolo-status", type=Path)
    parser.add_argument("--gdino-uec-metrics", type=Path)
    parser.add_argument("--gdino-uec-status", type=Path)
    parser.add_argument("--gdino-desc-metrics", type=Path)
    parser.add_argument("--gdino-desc-status", type=Path)
    parser.add_argument("--out-metrics", type=Path, default=REPO_ROOT / "ml" / "reports" / "metrics.json")
    parser.add_argument("--yolo-preds", type=Path, help="Opsional: prediksi YOLO untuk galeri kualitatif.")
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "ml" / "datasets" / "yolo")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--out-qualitative", type=Path, default=REPO_ROOT / "ml" / "reports" / "qualitative" / "gallery.json")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_metrics_report(
        yolo_metrics=_read_optional_json(args.yolo_metrics),
        yolo_status=_read_optional_json(args.yolo_status),
        gdino_uec_metrics=_read_optional_json(args.gdino_uec_metrics),
        gdino_uec_status=_read_optional_json(args.gdino_uec_status),
        gdino_desc_metrics=_read_optional_json(args.gdino_desc_metrics),
        gdino_desc_status=_read_optional_json(args.gdino_desc_status),
    )
    args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
    args.out_metrics.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.yolo_preds is not None and args.yolo_preds.is_file():
        classes, kb, thresholds = load_halal_metadata(args.data_dir)
        gt_by_image = load_yolo_gt_by_image(args.dataset_dir, args.split)
        preds_by_image = load_preds_json(args.yolo_preds)
        gallery = select_qualitative_examples(gt_by_image, preds_by_image, classes, kb, thresholds)
        args.out_qualitative.parent.mkdir(parents=True, exist_ok=True)
        args.out_qualitative.write_text(json.dumps(gallery, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
