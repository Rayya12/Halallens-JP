"""Tes unit untuk eval_gdino.py (prompt builder dan pemetaan label ke class_id)."""

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_gdino import build_prompt_and_mapping, map_label_to_class_id  # noqa: E402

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
