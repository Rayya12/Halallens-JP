"""Tes unit untuk eval_status.py (aturan status, eskalasi MERAH, pencocokan IoU, dan matriks konfusi)."""

import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_status import (  # noqa: E402
    compute_iou,
    evaluate_dish_status,
    evaluate_status_dataset,
    load_halal_metadata,
    match_predictions,
)


@pytest.fixture(scope="module")
def metadata() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    return load_halal_metadata()


def _scores(class_id: int, conf: float, extra: dict[int, float] | None = None) -> list[float]:
    vec = [0.01] * 36
    vec[class_id] = conf
    if extra:
        for cid, val in extra.items():
            vec[cid] = val
    return vec


# 20 kasus sintetis aturan status halal (identik dengan web/lib/halal/status.ts):
# ID referensi: 0=katsudon (MERAH), 1=tonkatsu (MERAH), 7=ramen (MERAH),
# 11=miso_soup (KUNING), 12=tendon (KUNING), 17=udon (KUNING),
# 18=rice (HIJAU), 19=sashimi (HIJAU), 23=green_salad (HIJAU).
SYNTHETIC_CASES = [
    # (class_id, confidence, extra_scores, apply_esc, apply_unsure, expected_status, expected_esc, expected_uncertain)
    (0, 0.90, None, True, True, "MERAH", False, False),       # 1. MERAH yakin
    (0, 0.30, None, True, True, "MERAH", False, True),        # 2. MERAH tidak yakin tetap MERAH
    (1, 0.10, None, True, True, "MERAH", False, True),        # 3. MERAH confidence sangat rendah tetap MERAH
    (7, 0.85, {18: 0.90}, True, True, "MERAH", False, False), # 4. MERAH tidak terpengaruh skor HIJAU
    (11, 0.80, None, True, True, "KUNING", False, False),     # 5. KUNING yakin tanpa eskalasi
    (11, 0.40, None, True, True, "KUNING", False, True),      # 6. KUNING tidak yakin tetap KUNING
    (12, 0.75, {0: 0.25}, True, True, "KUNING", True, False), # 7. KUNING + skor MERAH >= T_RED -> escalated=True
    (12, 0.75, {0: 0.19}, True, True, "KUNING", False, False),# 8. KUNING + skor MERAH < T_RED -> escalated=False
    (12, 0.75, {0: 0.20}, True, True, "KUNING", True, False), # 9. KUNING + skor MERAH == T_RED -> escalated=True
    (18, 0.92, None, True, True, "HIJAU", False, False),      # 10. HIJAU yakin tanpa eskalasi
    (18, 0.49, None, True, True, "KUNING", False, True),      # 11. HIJAU tidak yakin -> naik KUNING
    (18, 0.50, None, True, True, "HIJAU", False, False),      # 12. HIJAU tepat di T_UNSURE -> HIJAU
    (18, 0.88, {0: 0.25}, True, True, "KUNING", True, False), # 13. HIJAU yakin + skor MERAH >= T_RED -> KUNING escalated
    (19, 0.85, {1: 0.20}, True, True, "KUNING", True, False), # 14. HIJAU + skor tonkatsu == T_RED -> KUNING escalated
    (19, 0.85, {1: 0.199}, True, True, "HIJAU", False, False),# 15. HIJAU + skor tonkatsu < T_RED -> HIJAU
    (23, 0.45, {7: 0.30}, True, True, "KUNING", True, True),  # 16. HIJAU tidak yakin + eskalasi -> KUNING (both flags)
    (18, 0.88, {0: 0.35}, False, True, "HIJAU", False, False),# 17. Eskalasi dimatikan -> tetap HIJAU
    (18, 0.35, None, True, False, "HIJAU", False, True),      # 18. Aturan tidak yakin dimatikan -> tetap HIJAU
    (17, 0.70, {7: 0.40}, True, True, "KUNING", True, False), # 19. Udon mirip ramen -> KUNING escalated
    (23, 0.80, {11: 0.60}, True, True, "HIJAU", False, False),# 20. Skor KUNING tinggi tidak memicu eskalasi MERAH
]


@pytest.mark.parametrize(
    "class_id,conf,extra,apply_esc,apply_unsure,exp_status,exp_esc,exp_uncertain",
    SYNTHETIC_CASES,
)
def test_20_kasus_sintetis_status(
    metadata: tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]],
    class_id: int,
    conf: float,
    extra: dict[int, float] | None,
    apply_esc: bool,
    apply_unsure: bool,
    exp_status: str,
    exp_esc: bool,
    exp_uncertain: bool,
) -> None:
    classes, kb, _ = metadata
    thresholds = {"T_RED": 0.2, "T_UNSURE": 0.5}
    scores = None if extra is None and not apply_esc else _scores(class_id, conf, extra)
    res = evaluate_dish_status(
        class_id=class_id,
        confidence=conf,
        scores=scores,
        classes=classes,
        kb=kb,
        thresholds=thresholds,
        apply_escalation=apply_esc,
        apply_unsure=apply_unsure,
    )
    assert res["status"] == exp_status
    assert res["escalated"] is exp_esc
    assert res["uncertain"] is exp_uncertain


def test_iou_dan_greedy_matching() -> None:
    assert compute_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert compute_iou([0, 0, 10, 10], [20, 20, 30, 30]) == pytest.approx(0.0)
    assert compute_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)

    gt = [{"class_id": 0, "box": [0, 0, 100, 100]}, {"class_id": 18, "box": [200, 200, 300, 300]}]
    preds = [
        {"class_id": 18, "confidence": 0.6, "box": [2, 2, 98, 98]},
        {"class_id": 0, "confidence": 0.9, "box": [0, 0, 100, 100]},
    ]
    matches = match_predictions(gt, preds, iou_threshold=0.5)
    # Prediksi conf=0.9 mengambil GT 0; prediksi conf=0.6 tidak cocok dengan GT 1
    assert matches == [(0, 1), (1, None)]


def test_evaluate_status_dataset_efek_eskalasi(
    metadata: tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]],
) -> None:
    classes, kb, _ = metadata
    thresholds = {"T_RED": 0.2, "T_UNSURE": 0.5}

    gt_by_image = {
        "img1.jpg": [
            {"class_id": 0, "box": [0, 0, 100, 100]},     # katsudon (MERAH) -> salah prediksi jadi rice, tapi skor katsudon=0.25
            {"class_id": 1, "box": [150, 0, 250, 100]},   # tonkatsu (MERAH) -> terdeteksi benar tonkatsu
            {"class_id": 7, "box": [300, 0, 400, 100]},   # ramen (MERAH) -> tidak terdeteksi
            {"class_id": 18, "box": [0, 150, 100, 250]},  # rice (HIJAU) -> terdeteksi benar rice
        ]
    }
    preds_by_image = {
        "img1.jpg": [
            {"class_id": 18, "confidence": 0.80, "box": [0, 0, 100, 100], "scores": _scores(18, 0.80, {0: 0.25})},
            {"class_id": 1, "confidence": 0.85, "box": [150, 0, 250, 100], "scores": _scores(1, 0.85)},
            {"class_id": 18, "confidence": 0.90, "box": [0, 150, 100, 250], "scores": _scores(18, 0.90)},
        ]
    }

    no_esc = evaluate_status_dataset(gt_by_image, preds_by_image, classes, kb, thresholds, apply_escalation=False)
    with_esc = evaluate_status_dataset(gt_by_image, preds_by_image, classes, kb, thresholds, apply_escalation=True)

    # Tanpa eskalasi: 1 MERAH benar, 1 MERAH jadi HIJAU, 1 MERAH TIDAK_TERDETEKSI -> merah_lolos = 2/3
    assert no_esc["recall_merah"] == pytest.approx(1 / 3, abs=1e-5)
    assert no_esc["merah_lolos"] == pytest.approx(2 / 3, abs=1e-5)

    # Dengan eskalasi: kotak pertama naik jadi KUNING -> MERAH yang lolos tinggal 1/3 (yang tidak terdeteksi)
    assert with_esc["recall_merah"] == pytest.approx(1 / 3, abs=1e-5)
    assert with_esc["merah_lolos"] == pytest.approx(1 / 3, abs=1e-5)
    assert with_esc["escalated_count"] == 1
    assert with_esc["confusion_matrix"]["MERAH"]["KUNING"] == 1


def test_evaluate_status_dataset_filter_min_conf(
    metadata: tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]],
) -> None:
    classes, kb, _ = metadata
    thresholds = {"T_RED": 0.2, "T_UNSURE": 0.5}
    gt = {"img.jpg": [{"class_id": 0, "box": [0, 0, 100, 100]}]}
    preds = {"img.jpg": [{"class_id": 0, "confidence": 0.12, "box": [0, 0, 100, 100]}]}

    filtered = evaluate_status_dataset(gt, preds, classes, kb, thresholds, min_conf=0.25)
    assert filtered["confusion_matrix"]["MERAH"]["TIDAK_TERDETEKSI"] == 1
    assert filtered["merah_lolos"] == 1.0
