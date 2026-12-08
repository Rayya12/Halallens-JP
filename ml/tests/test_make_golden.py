"""Tes default make_golden.py agar konsisten dengan keluaran prepare_data.py."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml" / "scripts"))

import make_golden  # noqa: E402
import prepare_data  # noqa: E402


def test_default_splits_sama_dengan_prepare_data() -> None:
    args = make_golden.parse_args([])

    assert args.splits == prepare_data.DEFAULT_SPLITS_DIR


def test_default_gambar_di_folder_yolo() -> None:
    args = make_golden.parse_args([])

    assert args.images == prepare_data.DEFAULT_OUT_DIR / "images"


def test_golden_disimpan_di_folder_tes_web() -> None:
    args = make_golden.parse_args([])

    assert args.out == REPO_ROOT / "web" / "tests" / "golden"
