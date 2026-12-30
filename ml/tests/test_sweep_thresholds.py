"""Tes unit untuk sweep_thresholds.py (perbandingan banyak kombinasi threshold ke CSV)."""

import csv
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_status import load_halal_metadata  # noqa: E402
from sweep_thresholds import (  # noqa: E402
    CSV_FIELDNAMES,
    main,
    parse_pred_spec,
    sweep_thresholds,
)


def _scores(class_id: int, conf: float, extra: dict[int, float] | None = None) -> list[float]:
    vec = [0.01] * 36
    vec[class_id] = conf
    if extra:
        for cid, val in extra.items():
            vec[cid] = val
    return vec


def test_parse_pred_spec_dengan_dan_tanpa_label() -> None:
    label, path = parse_pred_spec("yolo=reports/yolo_preds_val.json")
    assert label == "yolo"
    assert path == Path("reports/yolo_preds_val.json")

    label2, path2 = parse_pred_spec("reports/gdino_uec_preds_test.json")
    assert label2 == "gdino_uec_preds_test"
    assert path2 == Path("reports/gdino_uec_preds_test.json")

    with pytest.raises(ValueError):
        parse_pred_spec("=reports/a.json")


def test_sweep_thresholds_dengan_dan_tanpa_scores() -> None:
    classes, kb, _ = load_halal_metadata()

    gt_by_image: dict[str, list[dict[str, Any]]] = {
        "img1.jpg": [{"class_id": 0, "box": [0.0, 0.0, 100.0, 100.0]}],   # katsudon (MERAH)
        "img2.jpg": [{"class_id": 18, "box": [0.0, 0.0, 100.0, 100.0]}],  # rice (HIJAU)
    }

    preds_with_scores: dict[str, list[dict[str, Any]]] = {
        # Diprediksi rice (HIJAU) conf=0.80, tapi skor katsudon=0.22 -> diselamatkan eskalasi saat T_RED <= 0.22
        "img1.jpg": [
            {
                "class_id": 18,
                "confidence": 0.80,
                "box": [0.0, 0.0, 100.0, 100.0],
                "scores": _scores(18, 0.80, {0: 0.22}),
            }
        ],
        # Diprediksi rice (HIJAU) conf=0.45 -> menjadi KUNING (uncertain) saat T_UNSURE=0.50
        "img2.jpg": [
            {
                "class_id": 18,
                "confidence": 0.45,
                "box": [0.0, 0.0, 100.0, 100.0],
                "scores": _scores(18, 0.45),
            }
        ],
    }

    preds_no_scores: dict[str, list[dict[str, Any]]] = {
        "img1.jpg": [{"class_id": 0, "confidence": 0.30, "box": [0.0, 0.0, 100.0, 100.0]}],
        "img2.jpg": [{"class_id": 18, "confidence": 0.60, "box": [0.0, 0.0, 100.0, 100.0]}],
    }

    rows = sweep_thresholds(
        named_preds=[("yolo_onnx", preds_with_scores), ("gdino_uec", preds_no_scores)],
        gt_by_image=gt_by_image,
        classes=classes,
        kb=kb,
        split="val",
        confs=[0.25, 0.50],
        t_reds=[0.20, 0.30],
        t_unsures=[0.40, 0.50],
    )

    yolo_rows = [r for r in rows if r["model"] == "yolo_onnx"]
    gdino_rows = [r for r in rows if r["model"] == "gdino_uec"]

    # YOLO (punya scores): 2 conf x 2 t_unsure x (1 tanpa eskalasi + 2 T_RED) = 12 baris
    assert len(yolo_rows) == 12
    # GDINO (tanpa scores): 2 conf x 2 t_unsure x 1 (tanpa T_RED duplikat) = 4 baris
    assert len(gdino_rows) == 4
    assert all(r["apply_escalation"] is False and r["T_RED"] == "" for r in gdino_rows)

    # Saat conf=0.25, T_RED=0.20, T_UNSURE=0.40 -> eskalasi menyelamatkan img1 agar tidak lolos HIJAU
    row_safe = next(
        r
        for r in yolo_rows
        if r["conf_threshold"] == 0.25
        and r["apply_escalation"] is True
        and r["T_RED"] == 0.20
        and r["T_UNSURE"] == 0.40
    )
    assert row_safe["merah_lolos"] == 0.0
    assert row_safe["escalated_count"] == 1
    assert row_safe["uncertain_count"] == 0

    # Saat T_UNSURE=0.50, img2 (conf=0.45) ditandai uncertain
    row_unsure = next(
        r
        for r in yolo_rows
        if r["conf_threshold"] == 0.25
        and r["apply_escalation"] is True
        and r["T_RED"] == 0.20
        and r["T_UNSURE"] == 0.50
    )
    assert row_unsure["uncertain_count"] == 1

    # Saat T_RED=0.30, skor 0.22 tidak memicu eskalasi -> MERAH lolos menjadi HIJAU (1.0)
    row_leak = next(
        r
        for r in yolo_rows
        if r["conf_threshold"] == 0.25
        and r["apply_escalation"] is True
        and r["T_RED"] == 0.30
        and r["T_UNSURE"] == 0.40
    )
    assert row_leak["merah_lolos"] == 1.0
    assert row_leak["escalated_count"] == 0

    # Pada GDINO saat conf=0.50, prediksi katsudon (0.30) tersaring -> merah_lolos=1.0
    gdino_high_conf = next(
        r for r in gdino_rows if r["conf_threshold"] == 0.50 and r["T_UNSURE"] == 0.40
    )
    assert gdino_high_conf["merah_lolos"] == 1.0


def test_main_menulis_csv_valid(tmp_path: Path) -> None:
    img_dir = tmp_path / "yolo" / "images" / "val"
    lbl_dir = tmp_path / "yolo" / "labels" / "val"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    Image.new("RGB", (200, 200), (120, 120, 120)).save(img_dir / "sample.jpg")
    (lbl_dir / "sample.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")

    preds_path = tmp_path / "preds.json"
    preds_path.write_text(
        json.dumps(
            {
                "predictions": {
                    "sample.jpg": [
                        {
                            "class_id": 0,
                            "confidence": 0.70,
                            "box": [50.0, 50.0, 150.0, 150.0],
                            "scores": _scores(0, 0.70),
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    out_csv = tmp_path / "out" / "sweep.csv"
    rc = main(
        [
            "--pred",
            f"yolo_val={preds_path}",
            "--dataset-dir",
            str(tmp_path / "yolo"),
            "--split",
            "val",
            "--confs",
            "0.25",
            "0.5",
            "--t-reds",
            "0.2",
            "--t-unsures",
            "0.5",
            "--out-csv",
            str(out_csv),
        ]
    )
    assert rc == 0
    assert out_csv.is_file()

    with out_csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == list(CSV_FIELDNAMES)
        written = list(reader)

    # 2 conf x 1 t_unsure x (1 tanpa eskalasi + 1 T_RED=0.2) = 4 baris
    assert len(written) == 4
    assert all(row["model"] == "yolo_val" and row["split"] == "val" for row in written)
    assert all(float(row["recall_merah"]) == 1.0 and float(row["merah_lolos"]) == 0.0 for row in written)
