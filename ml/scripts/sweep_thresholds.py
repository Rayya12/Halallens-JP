"""Membandingkan banyak kombinasi threshold (`conf_threshold`, `T_RED`, `T_UNSURE`) ke CSV.

Menjalankan sweep tanpa mengulang inferensi model dari file JSON prediksi yang
dihasilkan `eval_yolo.py` atau `eval_gdino.py`. Untuk kalibrasi ambang aplikasi
(`data/thresholds.json`), gunakan split `val` agar bebas kebocoran data test.

Contoh:
    python scripts/sweep_thresholds.py \
        --pred yolo=reports/yolo_preds_val.json \
        --dataset-dir datasets/yolo --split val \
        --out-csv reports/threshold_sweep_val.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Sequence

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from eval_coco import compute_threshold_metrics
from eval_status import (
    evaluate_status_dataset,
    load_halal_metadata,
    load_preds_json,
    load_yolo_gt_by_image,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"

DEFAULT_CONFS = (0.15, 0.20, 0.25, 0.30, 0.35)
DEFAULT_T_REDS = (0.10, 0.15, 0.20, 0.25, 0.30)
DEFAULT_T_UNSURES = (0.40, 0.50, 0.60)

CSV_FIELDNAMES = (
    "model",
    "split",
    "conf_threshold",
    "apply_escalation",
    "T_RED",
    "T_UNSURE",
    "precision",
    "recall",
    "f1",
    "recall_merah",
    "merah_lolos",
    "status_accuracy",
    "escalated_count",
    "uncertain_count",
    "total_gt",
    "total_merah",
)


def parse_pred_spec(spec: str) -> tuple[str, Path]:
    """Mem-parsing argumen `LABEL=PATH` atau `PATH` menjadi `(label, Path)`."""
    if "=" in spec:
        label, raw_path = spec.split("=", 1)
        label = label.strip()
        raw_path = raw_path.strip()
        if not label or not raw_path:
            raise ValueError(f"Format --pred tidak valid: {spec!r} (pakai LABEL=PATH)")
        return label, Path(raw_path)
    path = Path(spec.strip())
    if not str(path):
        raise ValueError(f"Format --pred tidak valid: {spec!r}")
    return path.stem, path


def _has_class_scores(preds_by_image: dict[str, list[dict[str, Any]]]) -> bool:
    return any(
        item.get("scores") is not None
        for items in preds_by_image.values()
        for item in items
    )


def sweep_thresholds(
    *,
    named_preds: Sequence[tuple[str, dict[str, list[dict[str, Any]]]]],
    gt_by_image: dict[str, list[dict[str, Any]]],
    classes: Sequence[dict[str, Any]],
    kb: dict[str, dict[str, Any]],
    split: str,
    confs: Sequence[float] = DEFAULT_CONFS,
    t_reds: Sequence[float] = DEFAULT_T_REDS,
    t_unsures: Sequence[float] = DEFAULT_T_UNSURES,
    iou_threshold: float = 0.50,
) -> list[dict[str, Any]]:
    """Mengevaluasi kombinasi `(conf_threshold, T_RED, T_UNSURE)` untuk satu atau lebih model."""
    all_rows: list[dict[str, Any]] = []

    for model_label, preds_by_image in named_preds:
        has_scores = _has_class_scores(preds_by_image)
        model_rows: list[dict[str, Any]] = []

        for conf in confs:
            det = compute_threshold_metrics(
                gt_by_image,
                preds_by_image,
                conf_threshold=float(conf),
                iou_threshold=iou_threshold,
            )
            for t_unsure in t_unsures:
                esc_configs: list[tuple[bool, float | None]] = [(False, None)]
                if has_scores:
                    esc_configs.extend((True, float(t_red)) for t_red in t_reds)

                for apply_esc, t_red in esc_configs:
                    thresh_cfg: dict[str, Any] = {"T_UNSURE": float(t_unsure)}
                    if t_red is not None:
                        thresh_cfg["T_RED"] = t_red

                    status_res = evaluate_status_dataset(
                        gt_by_image,
                        preds_by_image,
                        classes,
                        kb,
                        thresh_cfg,
                        iou_threshold=iou_threshold,
                        min_conf=float(conf),
                        apply_escalation=apply_esc,
                        apply_unsure=True,
                    )
                    model_rows.append(
                        {
                            "model": model_label,
                            "split": split,
                            "conf_threshold": round(float(conf), 4),
                            "apply_escalation": apply_esc,
                            "T_RED": "" if t_red is None else round(float(t_red), 4),
                            "T_UNSURE": round(float(t_unsure), 4),
                            "precision": det["precision"],
                            "recall": det["recall"],
                            "f1": det["f1"],
                            "recall_merah": status_res["recall_merah"],
                            "merah_lolos": status_res["merah_lolos"],
                            "status_accuracy": status_res["status_accuracy"],
                            "escalated_count": status_res["escalated_count"],
                            "uncertain_count": status_res["uncertain_count"],
                            "total_gt": status_res["total_gt"],
                            "total_merah": status_res["total_merah"],
                        }
                    )

        model_rows.sort(
            key=lambda row: (
                row["merah_lolos"],
                -row["status_accuracy"],
                -row["f1"],
                row["conf_threshold"],
            )
        )
        all_rows.extend(model_rows)

    return all_rows


def write_sweep_csv(rows: Sequence[dict[str, Any]], out_csv: Path) -> None:
    """Menulis hasil sweep threshold ke file CSV."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pred",
        action="append",
        required=True,
        metavar="[LABEL=]PATH",
        help="File JSON prediksi (boleh diulang untuk membandingkan beberapa model).",
    )
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "ml" / "datasets" / "yolo")
    parser.add_argument("--split", default="val", help="Split GT untuk evaluasi (mis. val atau test).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--confs", nargs="+", type=float, default=list(DEFAULT_CONFS))
    parser.add_argument("--t-reds", nargs="+", type=float, default=list(DEFAULT_T_REDS))
    parser.add_argument("--t-unsures", nargs="+", type=float, default=list(DEFAULT_T_UNSURES))
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--out-csv", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    classes, kb, _ = load_halal_metadata(args.data_dir)
    gt_by_image = load_yolo_gt_by_image(args.dataset_dir, args.split)

    named_preds: list[tuple[str, dict[str, list[dict[str, Any]]]]] = []
    for raw_spec in args.pred:
        label, path = parse_pred_spec(raw_spec)
        if not path.is_file():
            raise SystemExit(f"File prediksi tidak ditemukan: {path}")
        named_preds.append((label, load_preds_json(path)))

    rows = sweep_thresholds(
        named_preds=named_preds,
        gt_by_image=gt_by_image,
        classes=classes,
        kb=kb,
        split=args.split,
        confs=args.confs,
        t_reds=args.t_reds,
        t_unsures=args.t_unsures,
        iou_threshold=args.iou,
    )
    write_sweep_csv(rows, args.out_csv)
    print(f"Sweep threshold selesai ({len(rows)} baris): {args.out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
