"""Tes unit untuk eval_gdino.py (prompt builder dan pemetaan label ke class_id)."""

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_gdino import (  # noqa: E402
    _post_process_gdino,
    build_prompt_and_mapping,
    map_label_to_class_id,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_build_prompt_uec_dan_descriptive() -> None:
    classes = json.loads((REPO_ROOT / "data" / "classes.json").read_text(encoding="utf-8"))

    uec_prompt, uec_map = build_prompt_and_mapping(classes, "uec")
    assert uec_prompt.endswith(".")
    assert "pork cutlet on rice" in uec_map
    assert uec_map["pork cutlet on rice"] == 0
    assert uec_map["pork cutlet"] == 1
    assert len(set(uec_map.values())) == 24

    desc_prompt, desc_map = build_prompt_and_mapping(classes, "descriptive")
    assert desc_prompt.endswith(".")
    assert len(desc_map) == 24
    assert len(set(desc_map.values())) == 24


def test_map_label_to_class_id_prioritaskan_frasa_spesifik() -> None:
    classes = json.loads((REPO_ROOT / "data" / "classes.json").read_text(encoding="utf-8"))
    _, uec_map = build_prompt_and_mapping(classes, "uec")

    # "pork cutlet on rice" harus dipetakan ke katsudon (0), bukan tonkatsu (1)
    assert map_label_to_class_id("pork cutlet on rice", uec_map) == 0
    assert map_label_to_class_id("pork cutlet", uec_map) == 1
    assert map_label_to_class_id("miso soup", uec_map) == 11
    assert map_label_to_class_id("pork miso soup", uec_map) == 6
    assert map_label_to_class_id("", uec_map) is None


def test_post_process_gdino_kompatibel_threshold_lama_dan_baru() -> None:
    class NewProcessor:
        def post_process_grounded_object_detection(
            self, outputs, input_ids=None, threshold=0.25, text_threshold=0.25, target_sizes=None
        ):
            return [{"threshold_used": threshold, "text_threshold": text_threshold}]

    class OldProcessor:
        def post_process_grounded_object_detection(
            self, outputs, input_ids=None, box_threshold=0.25, text_threshold=0.25, target_sizes=None
        ):
            return [{"box_threshold_used": box_threshold, "text_threshold": text_threshold}]

    res_new = _post_process_gdino(
        NewProcessor(), None, None, box_threshold=0.1, text_threshold=0.2, target_sizes=[(100, 100)]
    )
    assert res_new["threshold_used"] == 0.1

    res_old = _post_process_gdino(
        OldProcessor(), None, None, box_threshold=0.1, text_threshold=0.2, target_sizes=[(100, 100)]
    )
    assert res_old["box_threshold_used"] == 0.1
