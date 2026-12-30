"""Smoke test untuk memastikan semua skrip ML dapat diimpor."""

import importlib.util
import sys
from pathlib import Path

SCRIPT_NAMES = [
    "prepare_data",
    "augment_dataset",
    "train",
    "export_onnx",
    "make_golden",
    "eval_yolo",
    "eval_gdino",
    "eval_status",
    "eval_compare",
    "sweep_thresholds",
]


def test_semua_skrip_dapat_diimpor() -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"

    for name in SCRIPT_NAMES:
        path = scripts_dir / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None
        assert spec.loader is not None

        module = importlib.util.module_from_spec(spec)
        sys.modules.setdefault(name, module)
        spec.loader.exec_module(module)
        assert callable(module.main)
