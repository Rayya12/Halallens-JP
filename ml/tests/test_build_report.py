"""Tes unit untuk build_report.py (metrics.json dan seleksi galeri kualitatif)."""

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_report import build_metrics_report, select_qualitative_examples  # noqa: E402
from eval_status import load_halal_metadata  # noqa: E402


def test_build_metrics_report_empat_baris() -> None:
    det = {"map50": 0.626, "map50_95": 0.471, "ms_per_image": 12.4}
    st = {
        "without_escalation": {"recall_merah": 0.70, "merah_lolos": 0.25, "status_accuracy": 0.78, "confusion_matrix": {}},
        "with_escalation": {"recall_merah": 0.70, "merah_lolos": 0.10, "status_accuracy": 0.76, "confusion_matrix": {}},
    }
    gd = {"map50": 0.21, "map50_95": 0.14, "ms_per_image": 95.0}
    gd_st = {
        "without_escalation": {"recall_merah": 0.30, "merah_lolos": 0.65, "status_accuracy": 0.40, "confusion_matrix": {}},
    }

    report = build_metrics_report(
        yolo_metrics=det,
        yolo_status=st,
        gdino_uec_metrics=gd,
        gdino_uec_status=gd_st,
        gdino_desc_metrics=gd,
        gdino_desc_status=gd_st,
    )
    models = [row["model"] for row in report["models"]]
    assert models == [
        "YOLOv11s fine-tuned",
        "YOLOv11s + eskalasi",
        "Grounding DINO tiny (nama UEC)",
        "Grounding DINO tiny (nama deskriptif)",
    ]
    assert report["models"][0]["merah_lolos"] == 0.25
    assert report["models"][1]["merah_lolos"] == 0.10


def test_select_qualitative_examples() -> None:
    classes, kb, thresholds = load_halal_metadata()
    gt = {
        "ok.jpg": [{"class_id": 18, "box": [0, 0, 50, 50]}],
        "fail.jpg": [{"class_id": 0, "box": [0, 0, 50, 50]}],
        "pair.jpg": [{"class_id": 0, "box": [0, 0, 50, 50]}],
    }
    preds = {
        "ok.jpg": [{"class_id": 18, "confidence": 0.9, "box": [0, 0, 50, 50]}],
        "fail.jpg": [],
        "pair.jpg": [{"class_id": 12, "confidence": 0.8, "box": [0, 0, 50, 50]}],
    }
    gallery = select_qualitative_examples(gt, preds, classes, kb, thresholds)
    assert [x["image"] for x in gallery["success"]] == ["ok.jpg"]
    assert [x["image"] for x in gallery["failure"]] == ["fail.jpg", "pair.jpg"]
    assert [x["image"] for x in gallery["similar_pairs"]] == ["pair.jpg"]
