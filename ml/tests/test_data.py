"""Mengunci konsistensi data/classes.json, data/halal_kb.json, dan CSV kategori UEC."""

import csv
import json
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"

STATUS_VALID = {"MERAH", "KUNING", "HIJAU"}
STATUS_COUNTS = {"MERAH": 11, "KUNING": 18, "HIJAU": 7}
EXPECTED_CLASS_COUNT = 36


def _read_json(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _uec_names() -> dict[int, str]:
    path = DATA_DIR / "uec256_categories.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return {int(row["uec_id"]): row["uec_name"] for row in reader}


@pytest.fixture(scope="module")
def classes() -> list[dict[str, Any]]:
    return _read_json("classes.json")


@pytest.fixture(scope="module")
def kb() -> dict[str, dict[str, Any]]:
    return _read_json("halal_kb.json")


def test_jumlah_kelas(classes: list[dict[str, Any]]) -> None:
    assert len(classes) == EXPECTED_CLASS_COUNT


def test_id_kelas_berurutan_dan_unik(classes: list[dict[str, Any]]) -> None:
    assert [entry["id"] for entry in classes] == list(range(EXPECTED_CLASS_COUNT))


def test_key_kelas_unik_dan_slug(classes: list[dict[str, Any]]) -> None:
    keys = [entry["key"] for entry in classes]
    assert len(set(keys)) == len(keys)
    for key in keys:
        assert key.replace("_", "").isalnum()
        assert key.islower()


def test_display_name_terisi(classes: list[dict[str, Any]]) -> None:
    for entry in classes:
        assert isinstance(entry["display_name"], str)
        assert entry["display_name"].strip()


def test_uec_ids_ada_di_csv_dan_tidak_dipakai_dua_kali(
    classes: list[dict[str, Any]],
) -> None:
    known = _uec_names()
    assert len(known) == 256

    used: dict[int, str] = {}
    for entry in classes:
        uec_ids = entry["uec_ids"]
        assert uec_ids, f"{entry['key']} tidak punya uec_ids"
        assert len(set(uec_ids)) == len(uec_ids), f"{entry['key']} punya uec_id ganda"
        for uec_id in uec_ids:
            assert uec_id in known, f"{entry['key']}: uec_id {uec_id} tidak ada di CSV"
            assert uec_id not in used, (
                f"uec_id {uec_id} dipakai {used[uec_id]} dan {entry['key']}"
            )
            used[uec_id] = entry["key"]


def test_kb_memuat_semua_kelas_dan_hanya_kelas_itu(
    classes: list[dict[str, Any]], kb: dict[str, dict[str, Any]]
) -> None:
    class_keys = {entry["key"] for entry in classes}
    assert set(kb) == class_keys


def test_status_valid_dan_komposisinya(classes: list[dict[str, Any]], kb: dict[str, dict[str, Any]]) -> None:
    counts = {"MERAH": 0, "KUNING": 0, "HIJAU": 0}
    for entry in classes:
        status = kb[entry["key"]]["status"]
        assert status in STATUS_VALID, f"{entry['key']}: status {status!r} tidak valid"
        counts[status] += 1
    assert counts == STATUS_COUNTS


def test_teks_wajib_terisi(classes: list[dict[str, Any]], kb: dict[str, dict[str, Any]]) -> None:
    for entry in classes:
        item = kb[entry["key"]]
        for field in ("reason", "name_ja", "ask_staff"):
            assert isinstance(item[field], str), f"{entry['key']}.{field} bukan string"
            assert item[field].strip(), f"{entry['key']}.{field} kosong"


def test_kelas_merah_memuat_katakunci_pantau(kb: dict[str, dict[str, Any]]) -> None:
    """Kelas MERAH harus menyebut sumber babi agar alasan tidak menyesatkan."""
    for key in (
        "katsudon",
        "tonkatsu",
        "gyoza",
        "shogayaki",
        "subuta",
        "kakuni",
        "tonjiru",
        "ramen",
        "mapo_tofu",
        "nikuman",
    ):
        assert kb[key]["status"] == "MERAH"
        assert "babi" in kb[key]["reason"].lower()


def test_kebijakan_data_valid(classes: list[dict[str, Any]], kb: dict[str, dict[str, Any]]) -> None:
    policy = _read_json("data_policy.json")
    known = _uec_names()

    assert 0 < float(policy["negative_fraction"]) <= 1
    assert 0 < float(policy["train_val_fraction"]) < 1
    assert int(policy["min_boxes_per_class"]) > 0

    watchlist = [int(value) for value in policy["negative_exclude_uec_ids"]]
    assert len(set(watchlist)) == len(watchlist)
    assert set(watchlist) <= set(known), "watchlist memuat uec_id yang tidak ada di CSV"

    # Kelas MERAH tidak boleh punya id pantau yang juga dipakai kelas non-MERAH.
    kelas_non_merah = {
        int(uec_id)
        for entry in classes
        for uec_id in entry["uec_ids"]
        if kb[entry["key"]]["status"] != "MERAH"
    }
    assert not (set(watchlist) & kelas_non_merah)


def test_thresholds_valid() -> None:
    thresholds = _read_json("thresholds.json")
    assert 0 < float(thresholds["T_RED"]) < 1
    assert 0 < float(thresholds["T_UNSURE"]) < 1
    assert 0 < float(thresholds["conf_threshold"]) < 1
    assert 0 < float(thresholds["iou_threshold"]) < 1
