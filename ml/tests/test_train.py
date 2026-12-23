"""Tes argumen dan logika resume di train.py (tanpa menjalankan training)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml" / "scripts"))

import train  # noqa: E402


def test_default_memakai_bobot_coco_tanpa_resume() -> None:
    args = train.parse_args([])

    weights, resume = train.start_weights(args)

    assert weights == "yolo11s.pt"
    assert resume is False


def test_default_tidak_menimpa_run_lama() -> None:
    assert train.parse_args([]).exist_ok is False
    assert train.parse_args(["--exist-ok"]).exist_ok is True


def test_resume_memakai_last_pt_di_folder_run(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "y11s_640"
    weights_dir = run / "weights"
    weights_dir.mkdir(parents=True)
    last = weights_dir / "last.pt"
    last.write_bytes(b"dummy")

    args = train.parse_args(
        ["--project", str(tmp_path / "runs"), "--name", "y11s_640", "--resume"]
    )

    assert train.start_weights(args) == (str(last), True)


def test_resume_tanpa_checkpoint_berhenti(tmp_path: Path) -> None:
    args = train.parse_args(
        ["--project", str(tmp_path), "--name", "tidak_ada", "--resume"]
    )

    with pytest.raises(SystemExit, match="last.pt"):
        train.start_weights(args)


def test_run_lama_tidak_ditimpa_tanpa_izin(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "y11s_640"
    run.mkdir(parents=True)
    (run / "args.yaml").write_text("data: configs/halallens.yaml\n", encoding="utf-8")

    args = train.parse_args(
        ["--project", str(tmp_path / "runs"), "--name", "y11s_640"]
    )

    with pytest.raises(SystemExit, match="--exist-ok"):
        train.check_run_dir(args)


def test_run_lama_boleh_ditimpa_dengan_exist_ok(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "y11s_640"
    run.mkdir(parents=True)
    (run / "args.yaml").write_text("data: configs/halallens.yaml\n", encoding="utf-8")

    args = train.parse_args(
        ["--project", str(tmp_path / "runs"), "--name", "y11s_640", "--exist-ok"]
    )

    train.check_run_dir(args)  # tidak raise


def test_default_optimizer_bukan_auto() -> None:
    args = train.parse_args([])

    assert args.optimizer == "SGD"
    assert args.min_map50 == 0.0


def test_validasi_map50_gagal_jika_di_bawah_batas() -> None:
    with pytest.raises(SystemExit, match="mAP50"):
        train.check_map50(0.0, 0.01)


def test_validasi_map50_lolos_jika_memenuhi_batas() -> None:
    train.check_map50(0.25, 0.01)  # tidak raise


def test_resume_tidak_terhalang_cek_folder_run(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "y11s_640"
    weights_dir = run / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "last.pt").write_bytes(b"dummy")

    args = train.parse_args(
        ["--project", str(tmp_path / "runs"), "--name", "y11s_640", "--resume"]
    )

    train.check_run_dir(args)  # tidak raise


def test_default_optimizer_bukan_auto() -> None:
    args = train.parse_args([])

    assert args.optimizer == "SGD"
    assert args.min_map50 == 0.0


def test_validasi_map50_gagal_jika_di_bawah_batas() -> None:
    with pytest.raises(SystemExit, match="mAP50"):
        train.check_map50(0.0, 0.01)


def test_validasi_map50_lolos_jika_memenuhi_batas() -> None:
    train.check_map50(0.25, 0.01)  # tidak raise


def test_argumen_opsional_kosong_tidak_diteruskan() -> None:
    args = train.parse_args([])
    assert train.extra_train_kwargs(args) == {}


def test_argumen_opsional_yang_diisi_diteruskan() -> None:
    args = train.parse_args(["--hsv-s", "0.8", "--scale", "0.7", "--mixup", "0.1", "--cls", "1.0"])
    assert train.extra_train_kwargs(args) == {
        "hsv_s": 0.8,
        "scale": 0.7,
        "mixup": 0.1,
        "cls": 1.0,
    }


def test_aug_preset_strong_dan_override_manual() -> None:
    args = train.parse_args(["--aug-preset", "strong", "--degrees", "12", "--mixup", "0.2"])
    kwargs = train.extra_train_kwargs(args)
    assert kwargs["hsv_s"] == 0.8
    assert kwargs["hsv_v"] == 0.55
    assert kwargs["scale"] == 0.7
    assert kwargs["erasing"] == 0.5
    assert kwargs["degrees"] == 12.0
    assert kwargs["mixup"] == 0.2
    assert kwargs["translate"] == 0.15
    assert kwargs["close_mosaic"] == 15

