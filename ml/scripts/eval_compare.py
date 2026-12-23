"""Evaluasi perbandingan 3 arah: Augmentasi vs Preprocessing vs Biasa (+ Kombinasi).

Menjalankan evaluasi Lapis 1 (deteksi COCO & threshold aplikasi), Lapis 2
(keselamatan status halal dengan & tanpa eskalasi), dan Lapis 3 (contoh
kualitatif berdampingan) pada split standar (`test`), split kondisi buruk
(`test_low_quality`), dan split dunia nyata (`realworld`, jika tersedia), lalu
menghasilkan:
- `comparison.json` (dibaca halaman `/evaluasi` Next.js)
- `comparison_summary.csv` & `comparison_per_class.csv` (siap dibuka Excel/Sheets)
- `comparison_report.md` (tabel & ringkasan siap salin untuk laporan)
- `charts/*.png` (grafik perbandingan resolusi tinggi)
- `qualitative/compare_*.jpg` (panel perbandingan gambar GT vs Prediksi)

Contoh di Colab:
    python scripts/eval_compare.py \
        --baseline-model ../web/models/best.onnx \
        --aug-model /content/drive/MyDrive/halallens/runs/y11s_640_aug/weights/best.onnx \
        --dataset-dir datasets/yolo --with-degraded
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from eval_coco import compute_coco_metrics, compute_threshold_metrics, load_split_gt, preds_to_coco_results
from eval_status import (
    evaluate_dish_status,
    evaluate_status_dataset,
    load_halal_metadata,
    match_predictions,
)
from eval_yolo import _run_onnx_predictions, _run_pt_predictions
from preprocess_eval import build_degraded_split

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"

VARIANT_META: dict[str, dict[str, str]] = {
    "biasa": {
        "label": "Biasa (Baseline + Standar)",
        "short": "Biasa",
        "preprocess_mode": "standard",
        "model_role": "baseline",
    },
    "preprocessing": {
        "label": "Preprocessing (Baseline + Low-Quality)",
        "short": "Preprocessing",
        "preprocess_mode": "low_quality",
        "model_role": "baseline",
    },
    "augmentasi": {
        "label": "Augmentasi (Model Aug + Standar)",
        "short": "Augmentasi",
        "preprocess_mode": "standard",
        "model_role": "augmented",
    },
    "augmentasi_preprocessing": {
        "label": "Kombinasi (Model Aug + Low-Quality)",
        "short": "Aug + Prep",
        "preprocess_mode": "low_quality",
        "model_role": "augmented",
    },
}

SCENARIO_LABELS: dict[str, str] = {
    "test": "Test Standar (UECFOOD-256)",
    "test_low_quality": "Test Kondisi Buruk (Redup & Buram)",
    "realworld": "Foto Dunia Nyata",
    "val": "Split Validasi",
}

STATUS_COLORS: dict[str, tuple[int, int, int]] = {
    "MERAH": (184, 50, 42),
    "KUNING": (226, 167, 46),
    "HIJAU": (47, 122, 87),
}


def _round_delta(val: float | None, base: float | None) -> float | None:
    if val is None or base is None:
        return None
    return round(float(val) - float(base), 6)


def _summarize_variant(
    variant_id: str,
    det_metrics: dict[str, Any],
    status_report: dict[str, Any],
    *,
    model_name: str,
) -> dict[str, Any]:
    meta = VARIANT_META[variant_id]
    return {
        "id": variant_id,
        "label": meta["label"],
        "short": meta["short"],
        "model_role": meta["model_role"],
        "model_name": model_name,
        "preprocess_mode": meta["preprocess_mode"],
        "detection": {
            "map50": det_metrics.get("map50", 0.0),
            "map50_95": det_metrics.get("map50_95", 0.0),
            "precision": det_metrics.get("precision", 0.0),
            "recall": det_metrics.get("recall", 0.0),
            "f1": det_metrics.get("f1", 0.0),
            "preprocess_ms": det_metrics.get("preprocess_ms_per_image", 0.0),
            "inference_ms": det_metrics.get("inference_ms_per_image", det_metrics.get("ms_per_image", 0.0)),
            "ms_per_image": det_metrics.get("ms_per_image", 0.0),
            "blurry_images": det_metrics.get("blurry_images", 0),
        },
        "status_without_escalation": status_report["without_escalation"],
        "status_with_escalation": status_report["with_escalation"],
        "per_class": det_metrics.get("per_class", {}),
    }


def _attach_deltas(variants: list[dict[str, Any]]) -> None:
    baseline = next((v for v in variants if v["id"] == "biasa"), None)
    for var in variants:
        if baseline is None:
            var["delta_vs_biasa"] = {}
            continue
        b_det = baseline["detection"]
        v_det = var["detection"]
        b_esc = baseline["status_with_escalation"]
        v_esc = var["status_with_escalation"]
        b_no = baseline["status_without_escalation"]
        v_no = var["status_without_escalation"]
        var["delta_vs_biasa"] = {
            "map50": _round_delta(v_det.get("map50"), b_det.get("map50")),
            "map50_95": _round_delta(v_det.get("map50_95"), b_det.get("map50_95")),
            "precision": _round_delta(v_det.get("precision"), b_det.get("precision")),
            "recall": _round_delta(v_det.get("recall"), b_det.get("recall")),
            "f1": _round_delta(v_det.get("f1"), b_det.get("f1")),
            "ms_per_image": _round_delta(v_det.get("ms_per_image"), b_det.get("ms_per_image")),
            "recall_merah_no_esc": _round_delta(v_no.get("recall_merah"), b_no.get("recall_merah")),
            "merah_lolos_no_esc": _round_delta(v_no.get("merah_lolos"), b_no.get("merah_lolos")),
            "status_accuracy_no_esc": _round_delta(v_no.get("status_accuracy"), b_no.get("status_accuracy")),
            "recall_merah_esc": _round_delta(v_esc.get("recall_merah"), b_esc.get("recall_merah")),
            "merah_lolos_esc": _round_delta(v_esc.get("merah_lolos"), b_esc.get("merah_lolos")),
            "status_accuracy_esc": _round_delta(v_esc.get("status_accuracy"), b_esc.get("status_accuracy")),
        }


def build_comparison_report(
    *,
    scenario_inputs: list[dict[str, Any]],
    classes: Sequence[dict[str, Any]],
    kb: dict[str, dict[str, Any]],
    thresholds: dict[str, Any],
    baseline_model: str,
    aug_model: str | None,
) -> dict[str, Any]:
    """Menyusun payload JSON lengkap untuk perbandingan Augmentasi vs Preprocessing vs Biasa."""
    scenarios: list[dict[str, Any]] = []
    for item in scenario_inputs:
        variants: list[dict[str, Any]] = []
        for variant_id, det_metrics, status_report in item["variants"]:
            model_name = (
                Path(aug_model).name
                if aug_model and VARIANT_META[variant_id]["model_role"] == "augmented"
                else Path(baseline_model).name
            )
            variants.append(
                _summarize_variant(
                    variant_id,
                    det_metrics,
                    status_report,
                    model_name=det_metrics.get("model", model_name),
                )
            )
        _attach_deltas(variants)
        scenarios.append(
            {
                "id": item["id"],
                "label": item.get("label") or SCENARIO_LABELS.get(item["id"], item["id"]),
                "images": item.get("images", 0),
                "gt_boxes": item.get("gt_boxes", 0),
                "variants": variants,
                "qualitative_highlights": item.get("qualitative_highlights", []),
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "baseline_model": baseline_model,
        "aug_model": aug_model,
        "thresholds": thresholds,
        "classes": [
            {
                "id": int(entry["id"]),
                "key": entry["key"],
                "display_name": entry["display_name"],
                "status": kb[entry["key"]]["status"],
            }
            for entry in classes
        ],
        "scenarios": scenarios,
    }


def _draw_boxes_on_panel(
    img: Image.Image,
    title: str,
    preds: Sequence[dict[str, Any]],
    classes: Sequence[dict[str, Any]],
    kb: dict[str, dict[str, Any]],
    thresholds: dict[str, Any],
    *,
    is_gt: bool = False,
) -> Image.Image:
    canvas = img.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    w, _ = canvas.size

    # Banner judul atas
    draw.rectangle([(0, 0), (w, 24)], fill=(24, 38, 74))
    draw.text((6, 6), title, fill=(255, 255, 255))

    min_conf = float(thresholds.get("conf_threshold", 0.25))
    for item in preds:
        if not is_gt and float(item.get("confidence", 0.0)) < min_conf:
            continue
        x1, y1, x2, y2 = (float(v) for v in item["box"])
        if is_gt:
            cls = classes[int(item["class_id"])]
            status = kb[cls["key"]]["status"]
            label = f"GT: {cls['display_name']} ({status})"
        else:
            res = evaluate_dish_status(
                class_id=int(item["class_id"]),
                confidence=float(item["confidence"]),
                scores=item.get("scores"),
                classes=classes,
                kb=kb,
                thresholds=thresholds,
            )
            status = res["status"]
            label = f"{res['display_name']} {res['confidence']:.2f} [{status}]"

        color = STATUS_COLORS.get(status, (200, 200, 200))
        draw.rectangle([(x1, max(25.0, y1)), (x2, y2)], outline=color, width=3)
        text_y = max(26.0, y1 - 14)
        draw.rectangle([(x1, text_y), (min(float(w), x1 + len(label) * 6.5 + 8), text_y + 14)], fill=color)
        draw.text((x1 + 4, text_y + 2), label, fill=(255, 255, 255))
    return canvas


def select_qualitative_comparison(
    *,
    gt_by_image: dict[str, list[dict[str, Any]]],
    preds_by_variant: dict[str, dict[str, list[dict[str, Any]]]],
    classes: Sequence[dict[str, Any]],
    kb: dict[str, dict[str, Any]],
    thresholds: dict[str, Any],
    images_dir: Path,
    render_dir: Path | None = None,
    scenario_id: str = "test",
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Memilih contoh gambar di mana hasil antar metode berbeda mencolok untuk bahan laporan."""
    min_conf = float(thresholds.get("conf_threshold", 0.25))
    highlights: list[dict[str, Any]] = []

    def _score_image(image_name: str, variant_id: str) -> tuple[int, int, list[str]]:
        gt_boxes = gt_by_image[image_name]
        raw_preds = preds_by_variant.get(variant_id, {}).get(image_name, [])
        filtered = [p for p in raw_preds if float(p["confidence"]) >= min_conf]
        matches = match_predictions(gt_boxes, filtered, iou_threshold=0.5)
        exact_status = 0
        merah_leaks = 0
        summary_labels: list[str] = []
        for gt_idx, pred_idx in matches:
            gt_key = classes[int(gt_boxes[gt_idx]["class_id"])]["key"]
            gt_status = kb[gt_key]["status"]
            if pred_idx is None:
                if gt_status == "MERAH":
                    merah_leaks += 1
                summary_labels.append(f"{gt_key}: tidak terdeteksi")
                continue
            pred = filtered[pred_idx]
            res = evaluate_dish_status(
                class_id=int(pred["class_id"]),
                confidence=float(pred["confidence"]),
                scores=pred.get("scores"),
                classes=classes,
                kb=kb,
                thresholds=thresholds,
            )
            if res["status"] == gt_status:
                exact_status += 1
            elif gt_status == "MERAH" and res["status"] == "HIJAU":
                merah_leaks += 1
            summary_labels.append(f"{res['display_name']} ({res['confidence']:.2f}, {res['status']})")
        return exact_status, merah_leaks, summary_labels

    available_variants = [v for v in ("biasa", "preprocessing", "augmentasi") if v in preds_by_variant]
    if not available_variants:
        return []

    improvements: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []

    for image_name in sorted(gt_by_image.keys()):
        gt_boxes = gt_by_image[image_name]
        if not gt_boxes:
            continue
        per_var: dict[str, Any] = {}
        for vid in available_variants:
            exact, leaks, desc = _score_image(image_name, vid)
            per_var[vid] = {"exact": exact, "leaks": leaks, "desc": desc}

        base_exact = per_var.get("biasa", {}).get("exact", 0)
        best_other = max(
            (per_var[vid]["exact"] for vid in available_variants if vid != "biasa"),
            default=base_exact,
        )
        worst_other = min(
            (per_var[vid]["exact"] for vid in available_variants if vid != "biasa"),
            default=base_exact,
        )
        gt_desc = [
            f"{classes[int(b['class_id'])]['display_name']} ({kb[classes[int(b['class_id'])]['key']]['status']})"
            for b in gt_boxes
        ]

        if best_other > base_exact:
            improvements.append(
                {
                    "image": image_name,
                    "category": "improvement",
                    "gt": gt_desc,
                    "variants": {vid: per_var[vid]["desc"] for vid in available_variants},
                    "gain": best_other - base_exact,
                }
            )
        elif worst_other < base_exact:
            regressions.append(
                {
                    "image": image_name,
                    "category": "tradeoff",
                    "gt": gt_desc,
                    "variants": {vid: per_var[vid]["desc"] for vid in available_variants},
                    "gain": base_exact - worst_other,
                }
            )

    improvements.sort(key=lambda x: x["gain"], reverse=True)
    regressions.sort(key=lambda x: x["gain"], reverse=True)
    chosen = improvements[: max(1, limit - 1)] + regressions[:1]

    for idx, item in enumerate(chosen[:limit], start=1):
        img_path = images_dir / item["image"]
        panel_name: str | None = None
        if render_dir is not None and img_path.is_file():
            render_dir.mkdir(parents=True, exist_ok=True)
            with Image.open(img_path) as raw:
                panels = [
                    _draw_boxes_on_panel(raw, "Ground Truth", gt_by_image[item["image"]], classes, kb, thresholds, is_gt=True)
                ]
                for vid in available_variants:
                    preds = preds_by_variant[vid].get(item["image"], [])
                    panels.append(
                        _draw_boxes_on_panel(raw, VARIANT_META[vid]["short"], preds, classes, kb, thresholds)
                    )
                pw, ph = panels[0].size
                strip = Image.new("RGB", (pw * len(panels), ph), (238, 241, 245))
                for p_idx, panel in enumerate(panels):
                    strip.paste(panel, (p_idx * pw, 0))
                panel_name = f"compare_{scenario_id}_{idx:02d}_{Path(item['image']).stem}.jpg"
                strip.save(render_dir / panel_name, format="JPEG", quality=90)

        highlights.append(
            {
                "image": item["image"],
                "category": item["category"],
                "gt": item["gt"],
                "variants": item["variants"],
                "panel_image": panel_name,
            }
        )
    return highlights


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.2f}%"


def _fmt_num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def _fmt_delta(value: float | None, as_pct: bool = False) -> str:
    if value is None:
        return "-"
    if as_pct:
        return f"{value * 100:+.2f}%"
    return f"{value:+.3f}"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Bangun dokumen Markdown lengkap siap pakai untuk laporan."""
    lines: list[str] = [
        "# Laporan Evaluasi Perbandingan HalalLens-JP",
        "",
        f"- **Model Baseline (`biasa` & `preprocessing`)**: `{report.get('baseline_model')}`",
        f"- **Model Augmentasi (`augmentasi`)**: `{report.get('aug_model') or 'Belum disediakan'}`",
        f"- **Ambang Aplikasi**: `conf={report['thresholds'].get('conf_threshold')}`, "
        f"`iou={report['thresholds'].get('iou_threshold')}`, "
        f"`T_RED={report['thresholds'].get('T_RED')}`, "
        f"`T_UNSURE={report['thresholds'].get('T_UNSURE')}`",
        "",
    ]

    for scenario in report.get("scenarios", []):
        lines.extend(
            [
                f"## Skenario: {scenario['label']} (`{scenario['id']}`)",
                f"Jumlah gambar: **{scenario['images']}** | Kotak ground truth: **{scenario['gt_boxes']}**",
                "",
                "### 1. Lapis 1 — Performa Deteksi & Kecepatan",
                "",
                "| Metode | mAP@0.5 | Δ mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | Preprocess (ms) | Inferensi (ms) | Total (ms/gbr) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for v in scenario["variants"]:
            d = v["detection"]
            dl = v.get("delta_vs_biasa", {})
            lines.append(
                f"| {v['label']} | {_fmt_num(d['map50'])} | {_fmt_delta(dl.get('map50'))} | "
                f"{_fmt_num(d['map50_95'])} | {_fmt_pct(d['precision'])} | {_fmt_pct(d['recall'])} | "
                f"{_fmt_pct(d['f1'])} | {_fmt_num(d['preprocess_ms'], 2)} | {_fmt_num(d['inference_ms'], 2)} | "
                f"{_fmt_num(d['ms_per_image'], 2)} |"
            )

        lines.extend(
            [
                "",
                "### 2. Lapis 2 — Keamanan Status Halal (Dengan Aturan Eskalasi MERAH)",
                "",
                "| Metode | Recall MERAH | Δ Recall MERAH | MERAH Lolos (↓ lebih baik) | Δ MERAH Lolos | Akurasi Status | Δ Akurasi | Eskalasi | Tidak Yakin |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for v in scenario["variants"]:
            st = v["status_with_escalation"]
            dl = v.get("delta_vs_biasa", {})
            lines.append(
                f"| {v['label']} | {_fmt_pct(st['recall_merah'])} | {_fmt_delta(dl.get('recall_merah_esc'), True)} | "
                f"{_fmt_pct(st['merah_lolos'])} | {_fmt_delta(dl.get('merah_lolos_esc'), True)} | "
                f"{_fmt_pct(st['status_accuracy'])} | {_fmt_delta(dl.get('status_accuracy_esc'), True)} | "
                f"{st['escalated_count']} | {st['uncertain_count']} |"
            )

        lines.extend(
            [
                "",
                "### 3. Lapis 2 — Tanpa Aturan Eskalasi (Murni Top-1)",
                "",
                "| Metode | Recall MERAH | MERAH Lolos | Akurasi Status |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for v in scenario["variants"]:
            st = v["status_without_escalation"]
            lines.append(
                f"| {v['label']} | {_fmt_pct(st['recall_merah'])} | {_fmt_pct(st['merah_lolos'])} | {_fmt_pct(st['status_accuracy'])} |"
            )

        # Matriks konfusi ringkas per varian
        lines.extend(["", "### 4. Matriks Konfusi Status (Dengan Eskalasi)", ""])
        for v in scenario["variants"]:
            cm = v["status_with_escalation"]["confusion_matrix"]
            lines.extend(
                [
                    f"**{v['label']}**",
                    "",
                    "| GT \\ Prediksi | MERAH | KUNING | HIJAU | TIDAK_TERDETEKSI |",
                    "| --- | ---: | ---: | ---: | ---: |",
                ]
            )
            for gt_status in ("MERAH", "KUNING", "HIJAU"):
                row = cm[gt_status]
                lines.append(
                    f"| {gt_status} | {row['MERAH']} | {row['KUNING']} | {row['HIJAU']} | {row['TIDAK_TERDETEKSI']} |"
                )
            lines.append("")

        # Kelas MERAH per kelas
        red_classes = [c for c in report.get("classes", []) if c["status"] == "MERAH"]
        if red_classes and scenario["variants"]:
            lines.extend(["### 5. Perbandingan AP@0.5 Kelas MERAH", ""])
            header = "| Kelas | " + " | ".join(v["short"] for v in scenario["variants"]) + " |"
            sep = "| --- | " + " | ".join("---:" for _ in scenario["variants"]) + " |"
            lines.extend([header, sep])
            for cls in red_classes:
                vals = [
                    _fmt_num(v["per_class"].get(cls["key"], {}).get("ap50"))
                    for v in scenario["variants"]
                ]
                lines.append(f"| {cls['display_name']} (`{cls['key']}`) | " + " | ".join(vals) + " |")
            lines.append("")

        if scenario.get("qualitative_highlights"):
            lines.extend(["### 6. Sorotan Kualitatif", ""])
            for item in scenario["qualitative_highlights"]:
                gt_txt = ", ".join(item["gt"])
                var_txt = " | ".join(f"{k}: {', '.join(val)}" for k, val in item["variants"].items())
                lines.append(f"- `{item['image']}` ({item['category']}) — GT: [{gt_txt}] → {var_txt}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _write_summary_csv(report: dict[str, Any], path: Path) -> None:
    fieldnames = [
        "scenario_id",
        "scenario_label",
        "variant_id",
        "variant_label",
        "model_name",
        "preprocess_mode",
        "map50",
        "delta_map50",
        "map50_95",
        "delta_map50_95",
        "precision",
        "recall",
        "f1",
        "preprocess_ms",
        "inference_ms",
        "ms_per_image",
        "recall_merah_no_esc",
        "merah_lolos_no_esc",
        "status_accuracy_no_esc",
        "recall_merah_esc",
        "delta_recall_merah_esc",
        "merah_lolos_esc",
        "delta_merah_lolos_esc",
        "status_accuracy_esc",
        "delta_status_accuracy_esc",
        "escalated_count",
        "uncertain_count",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for scenario in report["scenarios"]:
            for v in scenario["variants"]:
                d = v["detection"]
                dl = v.get("delta_vs_biasa", {})
                no_esc = v["status_without_escalation"]
                esc = v["status_with_escalation"]
                writer.writerow(
                    {
                        "scenario_id": scenario["id"],
                        "scenario_label": scenario["label"],
                        "variant_id": v["id"],
                        "variant_label": v["label"],
                        "model_name": v["model_name"],
                        "preprocess_mode": v["preprocess_mode"],
                        "map50": d["map50"],
                        "delta_map50": dl.get("map50"),
                        "map50_95": d["map50_95"],
                        "delta_map50_95": dl.get("map50_95"),
                        "precision": d["precision"],
                        "recall": d["recall"],
                        "f1": d["f1"],
                        "preprocess_ms": d["preprocess_ms"],
                        "inference_ms": d["inference_ms"],
                        "ms_per_image": d["ms_per_image"],
                        "recall_merah_no_esc": no_esc["recall_merah"],
                        "merah_lolos_no_esc": no_esc["merah_lolos"],
                        "status_accuracy_no_esc": no_esc["status_accuracy"],
                        "recall_merah_esc": esc["recall_merah"],
                        "delta_recall_merah_esc": dl.get("recall_merah_esc"),
                        "merah_lolos_esc": esc["merah_lolos"],
                        "delta_merah_lolos_esc": dl.get("merah_lolos_esc"),
                        "status_accuracy_esc": esc["status_accuracy"],
                        "delta_status_accuracy_esc": dl.get("status_accuracy_esc"),
                        "escalated_count": esc["escalated_count"],
                        "uncertain_count": esc["uncertain_count"],
                    }
                )


def _write_per_class_csv(
    report: dict[str, Any],
    path: Path,
    classes: Sequence[dict[str, Any]],
    kb: dict[str, dict[str, Any]],
) -> None:
    variant_ids = ("biasa", "preprocessing", "augmentasi", "augmentasi_preprocessing")
    fieldnames = ["scenario_id", "class_id", "class_key", "display_name", "status"]
    for vid in variant_ids:
        fieldnames.extend([f"{vid}_ap50", f"{vid}_ap50_95", f"{vid}_recall50"])

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for scenario in report["scenarios"]:
            by_vid = {v["id"]: v["per_class"] for v in scenario["variants"]}
            for cls in classes:
                key = cls["key"]
                row: dict[str, Any] = {
                    "scenario_id": scenario["id"],
                    "class_id": cls["id"],
                    "class_key": key,
                    "display_name": cls["display_name"],
                    "status": kb[key]["status"],
                }
                for vid in variant_ids:
                    metrics = by_vid.get(vid, {}).get(key, {})
                    row[f"{vid}_ap50"] = metrics.get("ap50", "")
                    row[f"{vid}_ap50_95"] = metrics.get("ap50_95", "")
                    row[f"{vid}_recall50"] = metrics.get("recall50", "")
                writer.writerow(row)


def generate_comparison_charts(report: dict[str, Any], charts_dir: Path) -> list[Path]:
    """Membuat grafik PNG resolusi tinggi untuk keperluan laporan."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    charts_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    scenarios = report.get("scenarios", [])
    if not scenarios:
        return generated

    palette = {
        "biasa": "#5b6f9c",
        "preprocessing": "#e2a72e",
        "augmentasi": "#2f7a57",
        "augmentasi_preprocessing": "#18264a",
    }

    # 1. Grafik mAP@0.5 dan mAP@0.5:0.95 antar skenario & varian
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    all_vids = [v["id"] for v in scenarios[0]["variants"]]
    x = np.arange(len(scenarios))
    width = 0.72 / max(1, len(all_vids))

    for ax, metric_key, title in (
        (axes[0], "map50", "Perbandingan mAP@0.5"),
        (axes[1], "map50_95", "Perbandingan mAP@0.5:0.95"),
    ):
        for idx, vid in enumerate(all_vids):
            vals = []
            for sc in scenarios:
                match = next((v for v in sc["variants"] if v["id"] == vid), None)
                vals.append(match["detection"][metric_key] if match else 0.0)
            offset = (idx - (len(all_vids) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width=width * 0.9, label=VARIANT_META[vid]["short"], color=palette.get(vid, "#333"))
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([sc["label"] for sc in scenarios], fontsize=8.5)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    det_path = charts_dir / "detection_comparison.png"
    fig.savefig(det_path)
    plt.close(fig)
    generated.append(det_path)

    # 2. Grafik Keamanan Halal (Recall MERAH, Akurasi Status, MERAH Lolos)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), dpi=160)
    for ax, m_key, title in (
        (axes[0], "recall_merah", "Recall MERAH (↑ lebih baik)"),
        (axes[1], "merah_lolos", "MERAH Lolos (↓ lebih baik)"),
        (axes[2], "status_accuracy", "Akurasi Status (↑ lebih baik)"),
    ):
        for idx, vid in enumerate(all_vids):
            vals = []
            for sc in scenarios:
                match = next((v for v in sc["variants"] if v["id"] == vid), None)
                vals.append((match["status_with_escalation"][m_key] * 100.0) if match else 0.0)
            offset = (idx - (len(all_vids) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width=width * 0.9, label=VARIANT_META[vid]["short"], color=palette.get(vid, "#333"))
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([sc["id"] for sc in scenarios], fontsize=8.5)
        ax.set_ylim(0, 110)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    safe_path = charts_dir / "halal_safety_comparison.png"
    fig.savefig(safe_path)
    plt.close(fig)
    generated.append(safe_path)

    # 3. Grafik Latensi (Preprocess vs Inferensi) pada skenario pertama
    ref_sc = scenarios[0]
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=160)
    names = [v["short"] for v in ref_sc["variants"]]
    prep_vals = [v["detection"]["preprocess_ms"] for v in ref_sc["variants"]]
    inf_vals = [v["detection"]["inference_ms"] for v in ref_sc["variants"]]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, prep_vals, color="#e2a72e", label="Preprocess (ms)")
    ax.barh(y_pos, inf_vals, left=prep_vals, color="#18264a", label="Inferensi (ms)")
    for idx, (p, inf) in enumerate(zip(prep_vals, inf_vals, strict=True)):
        ax.text(p + inf + 0.2, idx, f"{p + inf:.2f} ms", va="center", fontsize=8.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Milidetik per gambar")
    ax.set_title(f"Rincian Latensi per Gambar ({ref_sc['label']})", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    lat_path = charts_dir / "latency_breakdown.png"
    fig.savefig(lat_path)
    plt.close(fig)
    generated.append(lat_path)

    # 4. Grafik AP@0.5 khusus kelas MERAH (ambil skenario stress/low_quality jika ada, atau pertama)
    focus_sc = next((s for s in scenarios if "low_quality" in s["id"]), scenarios[0])
    red_classes = [c for c in report.get("classes", []) if c["status"] == "MERAH"]
    if red_classes:
        fig, ax = plt.subplots(figsize=(13, 5.2), dpi=160)
        cx = np.arange(len(red_classes))
        cw = 0.76 / max(1, len(all_vids))
        for idx, vid in enumerate(all_vids):
            match = next((v for v in focus_sc["variants"] if v["id"] == vid), None)
            vals = [match["per_class"].get(c["key"], {}).get("ap50", 0.0) if match else 0.0 for c in red_classes]
            offset = (idx - (len(all_vids) - 1) / 2.0) * cw
            ax.bar(cx + offset, vals, width=cw * 0.9, label=VARIANT_META[vid]["short"], color=palette.get(vid, "#333"))
        ax.set_xticks(cx)
        ax.set_xticklabels([c["display_name"] for c in red_classes], rotation=28, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"AP@0.5 Kelas MERAH — {focus_sc['label']}", fontweight="bold")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        red_path = charts_dir / "red_classes_ap50.png"
        fig.savefig(red_path)
        plt.close(fig)
        generated.append(red_path)

    return generated


def export_comparison_artifacts(
    report: dict[str, Any],
    *,
    out_dir: Path,
    classes: Sequence[dict[str, Any]],
    kb: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Menulis JSON, CSV, Markdown, dan grafik PNG ke `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "comparison.json"
    summary_csv = out_dir / "comparison_summary.csv"
    per_class_csv = out_dir / "comparison_per_class.csv"
    md_path = out_dir / "comparison_report.md"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_summary_csv(report, summary_csv)
    _write_per_class_csv(report, per_class_csv, classes, kb)
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    charts = generate_comparison_charts(report, out_dir / "charts")

    return {
        "json": json_path,
        "summary_csv": summary_csv,
        "per_class_csv": per_class_csv,
        "markdown": md_path,
        "charts": charts,
    }


def _evaluate_single_variant(
    *,
    model_path: Path,
    preprocess_mode: str,
    dataset_dir: Path,
    split: str,
    classes: Sequence[dict[str, Any]],
    kb: dict[str, dict[str, Any]],
    thresholds: dict[str, Any],
    gt_by_image: dict[str, list[dict[str, Any]]],
    coco_gt_dict: dict[str, Any],
    imgsz: int,
    conf_coco: float,
    iou: float,
    device: str | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[dict[str, Any]]]]:
    images_dir = dataset_dir / "images" / split
    image_names = sorted(gt_by_image.keys())
    app_conf = float(thresholds.get("conf_threshold", 0.25))

    if model_path.suffix.lower() == ".onnx":
        preds_by_image, timing = _run_onnx_predictions(
            model_path,
            images_dir,
            image_names,
            imgsz=imgsz,
            conf=conf_coco,
            iou=iou,
            num_classes=len(classes),
            preprocess_mode=preprocess_mode,
        )
    else:
        preds_by_image, timing = _run_pt_predictions(
            model_path,
            images_dir,
            image_names,
            imgsz=imgsz,
            conf=conf_coco,
            iou=iou,
            device=device,
            preprocess_mode=preprocess_mode,
        )

    coco_results = preds_to_coco_results(preds_by_image, coco_gt_dict)
    coco_metrics = compute_coco_metrics(coco_gt_dict, coco_results, classes)
    thresh_metrics = compute_threshold_metrics(gt_by_image, preds_by_image, conf_threshold=app_conf, iou_threshold=0.50)

    det_metrics = {
        "model": model_path.name,
        "split": split,
        "preprocess_mode": preprocess_mode,
        "images": len(image_names),
        **timing,
        "precision": thresh_metrics["precision"],
        "recall": thresh_metrics["recall"],
        "f1": thresh_metrics["f1"],
        **coco_metrics,
    }

    without_esc = evaluate_status_dataset(
        gt_by_image,
        preds_by_image,
        classes,
        kb,
        thresholds,
        iou_threshold=0.50,
        min_conf=app_conf,
        apply_escalation=False,
        apply_unsure=True,
    )
    with_esc = evaluate_status_dataset(
        gt_by_image,
        preds_by_image,
        classes,
        kb,
        thresholds,
        iou_threshold=0.50,
        min_conf=app_conf,
        apply_escalation=True,
        apply_unsure=True,
    )
    status_report = {"without_escalation": without_esc, "with_escalation": with_esc}
    return det_metrics, status_report, preds_by_image


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--baseline-model",
        type=Path,
        default=REPO_ROOT / "web" / "models" / "best.onnx",
        help="Path model baseline (.onnx disarankan agar eskalasi MERAH teruji).",
    )
    parser.add_argument(
        "--aug-model",
        type=Path,
        default=None,
        help="Path model versi augmentasi (.onnx disarankan).",
    )
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "ml" / "datasets" / "yolo")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "ml" / "reports")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["test"],
        help="Daftar split yang dievaluasi (mis. test).",
    )
    parser.add_argument(
        "--with-degraded",
        action="store_true",
        help="Buat dan ikut evaluasi split kondisi buruk `test_low_quality` dari `test`.",
    )
    parser.add_argument(
        "--skip-combined",
        action="store_true",
        help="Hanya jalankan Biasa, Preprocessing, Augmentasi (tanpa baris kombinasi Aug+Prep).",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.baseline_model.is_file():
        raise SystemExit(f"Model baseline tidak ditemukan: {args.baseline_model}")
    if args.aug_model is not None and not args.aug_model.is_file():
        raise SystemExit(f"Model augmentasi tidak ditemukan: {args.aug_model}")

    classes, kb, thresholds = load_halal_metadata(args.data_dir)
    splits = list(args.splits)
    if args.with_degraded and "test_low_quality" not in splits:
        info = build_degraded_split(
            args.dataset_dir,
            source_split="test",
            target_split="test_low_quality",
            seed=args.seed,
        )
        print(f"Split kondisi buruk siap: {info}")
        splits.append("test_low_quality")

    if (args.dataset_dir / "images" / "realworld").is_dir() and "realworld" not in splits:
        splits.append("realworld")

    variant_plan: list[tuple[str, Path, str]] = [
        ("biasa", args.baseline_model, "standard"),
        ("preprocessing", args.baseline_model, "low_quality"),
    ]
    if args.aug_model is not None:
        variant_plan.append(("augmentasi", args.aug_model, "standard"))
        if not args.skip_combined:
            variant_plan.append(("augmentasi_preprocessing", args.aug_model, "low_quality"))

    raw_dir = args.out_dir / "compare_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    scenario_inputs: list[dict[str, Any]] = []

    for split in splits:
        gt_by_image, _, coco_gt_dict = load_split_gt(args.dataset_dir, split, classes)
        variant_results: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        preds_by_variant: dict[str, dict[str, list[dict[str, Any]]]] = {}

        for vid, model_path, prep_mode in variant_plan:
            print(f"[{split}] Mengevaluasi '{vid}' ({model_path.name}, mode={prep_mode})...")
            det_metrics, status_report, preds_by_image = _evaluate_single_variant(
                model_path=model_path,
                preprocess_mode=prep_mode,
                dataset_dir=args.dataset_dir,
                split=split,
                classes=classes,
                kb=kb,
                thresholds=thresholds,
                gt_by_image=gt_by_image,
                coco_gt_dict=coco_gt_dict,
                imgsz=args.imgsz,
                conf_coco=args.conf,
                iou=args.iou,
                device=args.device,
            )
            variant_results.append((vid, det_metrics, status_report))
            preds_by_variant[vid] = preds_by_image

            (raw_dir / f"{split}_{vid}_metrics.json").write_text(
                json.dumps(det_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            (raw_dir / f"{split}_{vid}_status.json").write_text(
                json.dumps(status_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

        highlights = select_qualitative_comparison(
            gt_by_image=gt_by_image,
            preds_by_variant=preds_by_variant,
            classes=classes,
            kb=kb,
            thresholds=thresholds,
            images_dir=args.dataset_dir / "images" / split,
            render_dir=args.out_dir / "qualitative",
            scenario_id=split,
        )

        scenario_inputs.append(
            {
                "id": split,
                "label": SCENARIO_LABELS.get(split, split),
                "images": len(gt_by_image),
                "gt_boxes": sum(len(boxes) for boxes in gt_by_image.values()),
                "variants": variant_results,
                "qualitative_highlights": highlights,
            }
        )

    report = build_comparison_report(
        scenario_inputs=scenario_inputs,
        classes=classes,
        kb=kb,
        thresholds=thresholds,
        baseline_model=args.baseline_model.as_posix(),
        aug_model=args.aug_model.as_posix() if args.aug_model else None,
    )
    outputs = export_comparison_artifacts(report, out_dir=args.out_dir, classes=classes, kb=kb)
    print("\nArtefak laporan selesai dibuat:")
    print(f"- JSON:     {outputs['json']}")
    print(f"- CSV:      {outputs['summary_csv']}")
    print(f"- PerKelas: {outputs['per_class_csv']}")
    print(f"- Markdown: {outputs['markdown']}")
    print(f"- Grafik:   {len(outputs['charts'])} file di {args.out_dir / 'charts'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
