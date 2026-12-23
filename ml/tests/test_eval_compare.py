"""Tes unit untuk eval_compare.py (aggregasi perbandingan, delta, CSV, Markdown, chart, dan kualitatif)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml" / "scripts"))

import eval_compare  # noqa: E402
from eval_status import load_halal_metadata  # noqa: E402


def _fake_metrics(map50: float, map50_95: float, prec: float, rec: float, prep_ms: float, inf_ms: float, classes: list[dict[str, Any]]) -> dict[str, Any]:
    per_class = {
        c["key"]: {
            "ap50": round(max(0.0, min(1.0, map50 + (i % 5) * 0.02 - 0.04)), 4),
            "ap50_95": round(max(0.0, min(1.0, map50_95 + (i % 5) * 0.01)), 4),
            "recall50": round(max(0.0, min(1.0, rec + (i % 3) * 0.02 - 0.02)), 4),
        }
        for i, c in enumerate(classes)
    }
    f1 = round(2 * prec * rec / (prec + rec), 6) if (prec + rec) > 0 else 0.0
    return {
        "images": 100,
        "map50": map50,
        "map50_95": map50_95,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "preprocess_ms_per_image": prep_ms,
        "inference_ms_per_image": inf_ms,
        "ms_per_image": round(prep_ms + inf_ms, 3),
        "blurry_images": 12,
        "per_class": per_class,
    }


def _fake_status(recall_m: float, lolos_m: float, acc: float) -> dict[str, Any]:
    cm = {
        "MERAH": {"MERAH": 15, "KUNING": 3, "HIJAU": 1, "TIDAK_TERDETEKSI": 1},
        "KUNING": {"MERAH": 1, "KUNING": 20, "HIJAU": 2, "TIDAK_TERDETEKSI": 2},
        "HIJAU": {"MERAH": 0, "KUNING": 2, "HIJAU": 18, "TIDAK_TERDETEKSI": 0},
    }
    block_no = {
        "total_gt": 65,
        "total_merah": 20,
        "recall_merah": round(max(0.0, recall_m - 0.02), 6),
        "merah_lolos": round(min(1.0, lolos_m + 0.05), 6),
        "status_accuracy": round(acc, 6),
        "escalated_count": 0,
        "uncertain_count": 3,
        "confusion_matrix": cm,
    }
    block_yes = {
        "total_gt": 65,
        "total_merah": 20,
        "recall_merah": recall_m,
        "merah_lolos": lolos_m,
        "status_accuracy": round(acc + 0.01, 6),
        "escalated_count": 4,
        "uncertain_count": 3,
        "confusion_matrix": cm,
    }
    return {"without_escalation": block_no, "with_escalation": block_yes}


def test_build_comparison_report_dan_ekspor_lengkap(tmp_path: Path) -> None:
    classes, kb, thresholds = load_halal_metadata()

    scenario_inputs = [
        {
            "id": "test",
            "label": "Test Standar (UECFOOD-256)",
            "images": 100,
            "gt_boxes": 65,
            "variants": [
                ("biasa", _fake_metrics(0.62, 0.47, 0.63, 0.60, 1.0, 9.0, classes), _fake_status(0.70, 0.15, 0.78)),
                ("preprocessing", _fake_metrics(0.61, 0.46, 0.62, 0.59, 4.5, 9.0, classes), _fake_status(0.69, 0.16, 0.77)),
                ("augmentasi", _fake_metrics(0.67, 0.51, 0.68, 0.65, 1.0, 9.0, classes), _fake_status(0.78, 0.09, 0.83)),
            ],
        },
        {
            "id": "test_low_quality",
            "label": "Test Kondisi Buruk (Redup & Buram)",
            "images": 100,
            "gt_boxes": 65,
            "variants": [
                ("biasa", _fake_metrics(0.42, 0.30, 0.45, 0.40, 1.0, 9.0, classes), _fake_status(0.45, 0.38, 0.55)),
                ("preprocessing", _fake_metrics(0.53, 0.38, 0.56, 0.51, 4.5, 9.0, classes), _fake_status(0.60, 0.22, 0.69)),
                ("augmentasi", _fake_metrics(0.58, 0.43, 0.60, 0.57, 1.0, 9.0, classes), _fake_status(0.68, 0.14, 0.74)),
            ],
        },
    ]

    report = eval_compare.build_comparison_report(
        scenario_inputs=scenario_inputs,
        classes=classes,
        kb=kb,
        thresholds=thresholds,
        baseline_model="web/models/best.onnx",
        aug_model="runs/y11s_640_aug/weights/best.onnx",
    )

    assert len(report["scenarios"]) == 2
    low_q = report["scenarios"][1]
    aug_row = next(v for v in low_q["variants"] if v["id"] == "augmentasi")
    prep_row = next(v for v in low_q["variants"] if v["id"] == "preprocessing")

    assert aug_row["delta_vs_biasa"]["map50"] == pytest.approx(0.16, abs=1e-5)
    assert aug_row["delta_vs_biasa"]["merah_lolos_esc"] == pytest.approx(-0.24, abs=1e-5)
    assert prep_row["delta_vs_biasa"]["map50"] == pytest.approx(0.11, abs=1e-5)

    out_dir = tmp_path / "reports"
    outputs = eval_compare.export_comparison_artifacts(report, out_dir=out_dir, classes=classes, kb=kb)

    assert outputs["json"].is_file()
    assert outputs["summary_csv"].is_file()
    assert outputs["per_class_csv"].is_file()
    assert outputs["markdown"].is_file()
    assert len(outputs["charts"]) >= 3
    for chart in outputs["charts"]:
        assert chart.is_file()
        assert chart.stat().st_size > 1000

    # Validasi isi CSV ringkasan
    with outputs["summary_csv"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert "map50" in rows[0]
    assert "recall_merah_esc" in rows[0]

    # Validasi isi CSV per kelas
    with outputs["per_class_csv"].open(encoding="utf-8", newline="") as handle:
        cls_rows = list(csv.DictReader(handle))
    assert len(cls_rows) == 2 * len(classes)

    # Validasi Markdown dapat dibaca dan memuat nama varian
    md_text = outputs["markdown"].read_text(encoding="utf-8")
    assert "Biasa" in md_text
    assert "Preprocessing" in md_text
    assert "Augmentasi" in md_text


def test_select_qualitative_comparison_dan_render_panel(tmp_path: Path) -> None:
    classes, kb, thresholds = load_halal_metadata()
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True)
    Image.new("RGB", (200, 150), (140, 100, 80)).save(img_dir / "sample.jpg")

    gt = {"sample.jpg": [{"class_id": 0, "box": [20.0, 20.0, 160.0, 120.0]}]}
    preds_by_variant = {
        "biasa": {"sample.jpg": []},  # gagal mendeteksi katsudon (MERAH)
        "preprocessing": {"sample.jpg": [{"class_id": 0, "confidence": 0.42, "box": [22.0, 20.0, 158.0, 120.0]}]},
        "augmentasi": {"sample.jpg": [{"class_id": 0, "confidence": 0.84, "box": [20.0, 20.0, 160.0, 120.0]}]},
    }

    highlights = eval_compare.select_qualitative_comparison(
        gt_by_image=gt,
        preds_by_variant=preds_by_variant,
        classes=classes,
        kb=kb,
        thresholds=thresholds,
        images_dir=img_dir,
        render_dir=tmp_path / "qualitative",
        scenario_id="test_low_quality",
        limit=3,
    )
    assert len(highlights) == 1
    item = highlights[0]
    assert item["image"] == "sample.jpg"
    assert item["category"] == "improvement"
    assert (tmp_path / "qualitative" / item["panel_image"]).is_file()
