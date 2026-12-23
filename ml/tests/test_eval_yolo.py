"""Tes unit untuk eval_coco.py dan eval_yolo.py."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_coco import compute_threshold_metrics, load_split_gt, preds_to_coco_results  # noqa: E402
from eval_yolo import parse_args, postprocess_onnx_output  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_load_split_gt_dan_coco_results(tmp_path: Path) -> None:
    classes = json.loads((REPO_ROOT / "data" / "classes.json").read_text(encoding="utf-8"))
    img_dir = tmp_path / "images" / "test"
    lbl_dir = tmp_path / "labels" / "test"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    Image.new("RGB", (400, 200), (10, 20, 30)).save(img_dir / "sample.jpg")
    # class 0 (katsudon), cx=0.5, cy=0.5, w=0.5, h=0.5 -> [100, 50, 300, 150]
    (lbl_dir / "sample.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")

    gt_by_image, sizes, coco_gt = load_split_gt(tmp_path, "test", classes)
    assert sizes["sample.jpg"] == (400, 200)
    assert len(gt_by_image["sample.jpg"]) == 1
    assert gt_by_image["sample.jpg"][0]["box"] == pytest.approx([100.0, 50.0, 300.0, 150.0])
    assert len(coco_gt["annotations"]) == 1
    assert coco_gt["annotations"][0]["bbox"] == pytest.approx([100.0, 50.0, 200.0, 100.0])

    preds = {"sample.jpg": [{"class_id": 0, "confidence": 0.85, "box": [100.0, 50.0, 300.0, 150.0]}]}
    coco_res = preds_to_coco_results(preds, coco_gt)
    assert len(coco_res) == 1
    assert coco_res[0]["bbox"] == pytest.approx([100.0, 50.0, 200.0, 100.0])
    assert coco_res[0]["score"] == pytest.approx(0.85)


def test_postprocess_onnx_output_letterbox_dan_nms() -> None:
    # Gambar asli 640x320 -> scale=1.0, pad_x=0, pad_y=160 pada 640x640
    tensor = np.zeros((1, 40, 3), dtype=np.float32)

    # Kandidat 0: kotak di tengah (cx=320, cy=320, w=100, h=100), kelas 18 (rice) conf=0.9, katsudon=0.25
    tensor[0, 0:4, 0] = [320.0, 320.0, 100.0, 100.0]
    tensor[0, 4 + 18, 0] = 0.90
    tensor[0, 4 + 0, 0] = 0.25

    # Kandidat 1: kotak hampir sama (IoU tinggi), kelas 0 conf=0.70 -> harus dibuang NMS agnostic
    tensor[0, 0:4, 1] = [322.0, 322.0, 100.0, 100.0]
    tensor[0, 4 + 0, 1] = 0.70

    # Kandidat 2: di bawah conf_threshold=0.25 -> dibuang
    tensor[0, 0:4, 2] = [100.0, 200.0, 50.0, 50.0]
    tensor[0, 4 + 1, 2] = 0.20

    dets = postprocess_onnx_output(tensor, 640, 320, imgsz=640, conf_threshold=0.25, iou_threshold=0.45)
    assert len(dets) == 1
    assert dets[0]["class_id"] == 18
    assert dets[0]["confidence"] == pytest.approx(0.90, abs=1e-5)
    # y1 = (320 - 50) - 160 = 110, y2 = (320 + 50) - 160 = 210
    assert dets[0]["box"] == pytest.approx([270.0, 110.0, 370.0, 210.0], abs=1e-3)
    assert len(dets[0]["scores"]) == 36
    assert dets[0]["scores"][0] == pytest.approx(0.25, abs=1e-5)


def test_parse_args_mendukung_preprocess_mode_dan_custom_split() -> None:
    args = parse_args(
        [
            "--model",
            "dummy.onnx",
            "--split",
            "test_low_quality",
            "--preprocess-mode",
            "low_quality",
            "--out-preds",
            "out.json",
        ]
    )
    assert args.split == "test_low_quality"
    assert args.preprocess_mode == "low_quality"


def test_compute_threshold_metrics_precision_recall_f1() -> None:
    gt = {
        "a.jpg": [
            {"class_id": 0, "box": [0.0, 0.0, 100.0, 100.0]},
            {"class_id": 18, "box": [120.0, 0.0, 220.0, 100.0]},
        ]
    }
    preds = {
        "a.jpg": [
            {"class_id": 0, "confidence": 0.90, "box": [0.0, 0.0, 100.0, 100.0]},   # TP
            {"class_id": 1, "confidence": 0.40, "box": [250.0, 0.0, 350.0, 100.0]}, # FP
            {"class_id": 18, "confidence": 0.15, "box": [120.0, 0.0, 220.0, 100.0]},# di bawah conf_threshold -> FN
        ]
    }
    res = compute_threshold_metrics(gt, preds, conf_threshold=0.25, iou_threshold=0.5)
    assert res["tp"] == 1
    assert res["fp"] == 1
    assert res["fn"] == 1
    assert res["precision"] == pytest.approx(0.5)
    assert res["recall"] == pytest.approx(0.5)
    assert res["f1"] == pytest.approx(0.5)
