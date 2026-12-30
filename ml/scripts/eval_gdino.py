"""Mengevaluasi pembanding Grounding DINO secara zero-shot (Lapis 1).

Mendukung dua varian prompt sesuai `docs/rencana.md`:
1. `uec`: nama kategori UECFOOD-256 asli (dari `data/uec256_categories.csv`).
2. `descriptive`: nama deskriptif bahasa Inggris untuk 24 kelas.

Menghitung mAP@0.5 dan mAP@0.5:0.95 via `pycocotools` pada ground truth test
yang sama dengan `eval_yolo.py`, mencatat waktu inferensi (ms/gambar), dan
menyimpan prediksi ke JSON untuk `eval_status.py`.

Contoh di Colab:
    python scripts/eval_gdino.py --prompt-variant uec --dataset-dir datasets/yolo --split test \
        --out-preds reports/gdino_uec_preds_test.json --out-metrics reports/gdino_uec_metrics_test.json
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import inspect
import json
import os
import re
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from eval_coco import compute_coco_metrics, load_split_gt, preds_to_coco_results

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_DOTENV_PATH = REPO_ROOT / ".env"
DEFAULT_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
DEFAULT_MAX_TEXT_TOKENS = 256
PROMPT_TOKEN_MARGIN = 4
HF_TOKEN_ENV_KEYS = ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN")

DESCRIPTIVE_PROMPTS: dict[str, str] = {
    "katsudon": "katsudon, pork cutlet rice bowl",
    "tonkatsu": "tonkatsu, breaded deep fried pork cutlet",
    "gyoza": "gyoza, pan fried dumplings",
    "shogayaki": "shogayaki, ginger pork stir fry",
    "subuta": "subuta, sweet and sour pork",
    "kakuni": "kakuni, braised pork belly",
    "tonjiru": "tonjiru, pork miso soup",
    "ramen": "ramen, japanese noodle soup",
    "mapo_tofu": "mapo tofu, spicy chili tofu",
    "nikuman": "nikuman, steamed pork bun",
    "fish_teriyaki": "teriyaki grilled fish",
    "miso_soup": "miso soup in bowl",
    "tendon": "tendon, tempura rice bowl",
    "oyakodon": "oyakodon, chicken and egg rice bowl",
    "gyudon": "gyudon, beef rice bowl",
    "karaage": "karaage, japanese fried chicken",
    "yakitori": "yakitori, grilled chicken skewers",
    "udon": "udon, thick noodle soup",
    "rice": "steamed white rice bowl",
    "sashimi": "sashimi, sliced raw fish",
    "grilled_salmon": "grilled salmon fillet",
    "grilled_sanma": "grilled pacific saury fish",
    "hiyayakko": "hiyayakko, cold tofu",
    "green_salad": "green vegetable salad",
    "sushi": "sushi, nigiri and sushi rice",
    "beef_curry": "japanese beef curry rice",
    "unadon": "unadon, grilled eel rice bowl",
    "soba": "soba, japanese buckwheat noodle",
    "tempura": "tempura, battered deep fried seafood and vegetables",
    "okonomiyaki": "okonomiyaki, japanese savory pancake",
    "takoyaki": "takoyaki, octopus balls",
    "oden": "oden, japanese simmered fishcake and radish hotpot",
    "sukiyaki": "sukiyaki, japanese beef hotpot",
    "omurice": "omurice, omelet over fried rice",
    "onigiri": "onigiri, japanese rice ball",
    "natto": "natto, fermented soybeans",
}


def _normalize_phrase(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s-]", " ", text.lower())).strip()


def load_uec_names(data_dir: Path = DEFAULT_DATA_DIR) -> dict[int, str]:
    """Memuat pemetaan uec_id -> nama kategori dari data/uec256_categories.csv."""
    csv_path = data_dir / "uec256_categories.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        return {int(row["uec_id"]): row["uec_name"] for row in csv.DictReader(handle)}


def build_prompt_and_mapping(
    classes: Sequence[dict[str, Any]],
    variant: str,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> tuple[str, dict[str, int]]:
    """Membangun string prompt Grounding DINO dan peta frasa -> class_id."""
    phrase_to_class: dict[str, int] = {}
    phrases: list[str] = []

    if variant == "uec":
        uec_names = load_uec_names(data_dir)
        for entry in classes:
            cid = int(entry["id"])
            for uid in entry["uec_ids"]:
                raw_name = uec_names[int(uid)]
                norm = _normalize_phrase(raw_name)
                if norm and norm not in phrase_to_class:
                    phrase_to_class[norm] = cid
                    phrases.append(norm)
    elif variant == "descriptive":
        for entry in classes:
            cid = int(entry["id"])
            key = entry["key"]
            phrase = DESCRIPTIVE_PROMPTS.get(key, entry["display_name"])
            norm = _normalize_phrase(phrase)
            phrase_to_class[norm] = cid
            phrases.append(norm)
    else:
        raise ValueError(f"Varian prompt tidak dikenal: {variant}")

    prompt = " . ".join(phrases) + " ."
    return prompt, phrase_to_class


def map_label_to_class_id(label: str, phrase_to_class: dict[str, int]) -> int | None:
    """Memetakan label teks hasil Grounding DINO kembali ke class_id (0..23)."""
    norm = _normalize_phrase(label)
    if not norm:
        return None
    if norm in phrase_to_class:
        return phrase_to_class[norm]

    # Urutkan frasa terpanjang lebih dulu agar "pork cutlet on rice" menang atas "pork cutlet"
    sorted_phrases = sorted(phrase_to_class.keys(), key=len, reverse=True)
    for phrase in sorted_phrases:
        if phrase in norm or norm in phrase:
            return phrase_to_class[phrase]

    # Fallback kecocokan token terbanyak
    norm_tokens = set(norm.split())
    best_cid: int | None = None
    best_overlap = 0
    for phrase in sorted_phrases:
        overlap = len(norm_tokens & set(phrase.split()))
        if overlap > best_overlap:
            best_overlap = overlap
            best_cid = phrase_to_class[phrase]
    return best_cid if best_overlap > 0 else None


def _extract_prompt_phrases(prompt: str) -> list[str]:
    """Memecah string prompt bertanda titik menjadi daftar frasa bersih."""
    return [part.strip() for part in prompt.split(".") if part.strip()]


def _estimate_tokens(text: str) -> int:
    """Perkiraan konservatif jumlah token WordPiece saat tokenizer tidak tersedia."""
    return sum(max(1, (len(tok) + 3) // 4) for tok in text.split()) + 2


def _build_token_counter(processor: Any) -> Callable[[str], int]:
    """Membangun penghitung token dari tokenizer processor jika tersedia."""
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        return _estimate_tokens

    def _count(text: str) -> int:
        if hasattr(tokenizer, "encode"):
            return len(tokenizer.encode(text, add_special_tokens=True))
        encoded = tokenizer(text, add_special_tokens=True)
        input_ids = encoded["input_ids"]
        if input_ids and isinstance(input_ids[0], list):
            return len(input_ids[0])
        return len(input_ids)

    return _count


def split_prompt_chunks(
    prompt: str,
    phrase_to_class: dict[str, int],
    *,
    max_tokens: int = DEFAULT_MAX_TEXT_TOKENS,
    token_counter: Callable[[str], int] | None = None,
) -> list[tuple[str, dict[str, int]]]:
    """Memecah prompt multi-frasa menjadi beberapa bagian agar muat di batas token model."""
    phrases = _extract_prompt_phrases(prompt)
    if not phrases:
        return []

    count_fn = token_counter or _estimate_tokens
    chunks: list[tuple[str, dict[str, int]]] = []
    current_phrases: list[str] = []

    def _flush(group: Sequence[str]) -> tuple[str, dict[str, int]]:
        chunk_prompt = " . ".join(group) + " ."
        chunk_map = {
            phrase: phrase_to_class[phrase]
            for phrase in group
            if phrase in phrase_to_class
        }
        return chunk_prompt, (chunk_map or dict(phrase_to_class))

    for phrase in phrases:
        candidate_phrases = [*current_phrases, phrase]
        candidate_prompt = " . ".join(candidate_phrases) + " ."
        if current_phrases and count_fn(candidate_prompt) > max_tokens:
            chunks.append(_flush(current_phrases))
            current_phrases = [phrase]
        else:
            current_phrases = candidate_phrases

    if current_phrases:
        chunks.append(_flush(current_phrases))

    return chunks


def _post_process_gdino(
    processor: Any,
    outputs: Any,
    input_ids: Any,
    *,
    box_threshold: float,
    text_threshold: float,
    target_sizes: list[tuple[int, int]],
) -> dict[str, Any]:
    """Panggil post_process_grounded_object_detection kompatibel lintas versi transformers."""
    params = inspect.signature(processor.post_process_grounded_object_detection).parameters
    box_kwarg = "threshold" if "threshold" in params else "box_threshold"
    kwargs: dict[str, Any] = {
        box_kwarg: box_threshold,
        "text_threshold": text_threshold,
        "target_sizes": target_sizes,
    }
    return processor.post_process_grounded_object_detection(outputs, input_ids, **kwargs)[0]


def _predict_with_loaded_model(
    model: Any,
    processor: Any,
    prompt: str,
    phrase_to_class: dict[str, int],
    images_dir: Path,
    image_names: Sequence[str],
    *,
    box_threshold: float,
    text_threshold: float,
    target_device: str = "cpu",
    torch_module: Any | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    """Menjalankan inferensi Grounding DINO per gambar dengan pemecahan chunk prompt."""
    from PIL import Image, ImageOps

    config = getattr(model, "config", None)
    raw_max_len = getattr(config, "max_text_len", None)
    max_text_len = (
        int(raw_max_len)
        if isinstance(raw_max_len, int) and raw_max_len > 0
        else DEFAULT_MAX_TEXT_TOKENS
    )
    token_budget = max(16, max_text_len - PROMPT_TOKEN_MARGIN)
    prompt_chunks = split_prompt_chunks(
        prompt,
        phrase_to_class,
        max_tokens=token_budget,
        token_counter=_build_token_counter(processor),
    )

    preds_by_image: dict[str, list[dict[str, Any]]] = {}
    total_ms = 0.0
    total_images = len(image_names)

    for idx, name in enumerate(image_names, start=1):
        img_path = images_dir / name
        with Image.open(img_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img).convert("RGB")
            orig_w, orig_h = img.size

        items: list[dict[str, Any]] = []
        for chunk_prompt, chunk_map in prompt_chunks:
            inputs = processor(images=img, text=chunk_prompt, return_tensors="pt").to(target_device)
            no_grad_ctx = torch_module.no_grad() if torch_module is not None else contextlib.nullcontext()
            t0 = time.perf_counter()
            with no_grad_ctx:
                outputs = model(**inputs)
            if torch_module is not None and target_device.startswith("cuda"):
                torch_module.cuda.synchronize()
            total_ms += (time.perf_counter() - t0) * 1000.0

            processed = _post_process_gdino(
                processor,
                outputs,
                inputs.input_ids,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[(orig_h, orig_w)],
            )

            raw_labels = processed.get("text_labels")
            labels = raw_labels if raw_labels is not None else processed.get("labels", [])
            boxes = processed["boxes"].tolist()
            scores = processed["scores"].tolist()

            for box, score, label in zip(boxes, scores, labels, strict=True):
                cid = map_label_to_class_id(str(label), chunk_map)
                if cid is None:
                    continue
                x1 = max(0.0, min(float(orig_w), float(box[0])))
                y1 = max(0.0, min(float(orig_h), float(box[1])))
                x2 = max(0.0, min(float(orig_w), float(box[2])))
                y2 = max(0.0, min(float(orig_h), float(box[3])))
                if x2 <= x1 or y2 <= y1:
                    continue
                items.append(
                    {
                        "box": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
                        "class_id": cid,
                        "confidence": round(float(score), 6),
                    }
                )

        items.sort(key=lambda item: item["confidence"], reverse=True)
        preds_by_image[name] = items
        if total_images >= 100 and (idx % 200 == 0 or idx == total_images):
            print(f"[eval_gdino] {idx}/{total_images} gambar selesai", file=sys.stderr, flush=True)

    ms_per_image = total_ms / len(image_names) if image_names else 0.0
    return preds_by_image, round(ms_per_image, 3)


def _read_token_from_dotenv(dotenv_path: Path) -> str | None:
    if not dotenv_path.is_file():
        return None
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() not in HF_TOKEN_ENV_KEYS:
            continue
        cleaned = value.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
            cleaned = cleaned[1:-1].strip()
        if cleaned:
            return cleaned
    return None


def resolve_hf_token(dotenv_path: Path | None = None) -> str | None:
    """Mengambil HF_TOKEN dari environment variable (atau .env) dan menyetelnya ke os.environ."""
    resolved_dotenv = DEFAULT_DOTENV_PATH if dotenv_path is None else dotenv_path
    for key in HF_TOKEN_ENV_KEYS:
        value = os.environ.get(key, "").strip()
        if value:
            if not os.environ.get("HF_TOKEN", "").strip():
                os.environ["HF_TOKEN"] = value
            return value

    value = _read_token_from_dotenv(resolved_dotenv)
    if value:
        os.environ["HF_TOKEN"] = value
        return value
    return None


def _run_gdino_predictions(
    model_id: str,
    prompt: str,
    phrase_to_class: dict[str, int],
    images_dir: Path,
    image_names: Sequence[str],
    *,
    box_threshold: float,
    text_threshold: float,
    device: str | None,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    hf_token = resolve_hf_token()
    hub_kwargs: dict[str, Any] = {"token": hf_token} if hf_token else {}
    processor = AutoProcessor.from_pretrained(model_id, **hub_kwargs)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, **hub_kwargs).to(target_device)
    model.eval()

    return _predict_with_loaded_model(
        model,
        processor,
        prompt,
        phrase_to_class,
        images_dir,
        image_names,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        target_device=target_device,
        torch_module=torch,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi zero-shot Grounding DINO Lapis 1.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face model ID.")
    parser.add_argument("--prompt-variant", default="uec", choices=("uec", "descriptive"))
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "ml" / "datasets" / "yolo")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--box-threshold", type=float, default=0.1)
    parser.add_argument("--text-threshold", type=float, default=0.1)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-preds", type=Path, required=True)
    parser.add_argument("--out-metrics", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    classes = json.loads((args.data_dir / "classes.json").read_text(encoding="utf-8"))
    prompt, phrase_to_class = build_prompt_and_mapping(classes, args.prompt_variant, args.data_dir)
    gt_by_image, _, coco_gt_dict = load_split_gt(args.dataset_dir, args.split, classes)
    images_dir = args.dataset_dir / "images" / args.split
    image_names = sorted(gt_by_image.keys())

    preds_by_image, ms_per_image = _run_gdino_predictions(
        args.model_id,
        prompt,
        phrase_to_class,
        images_dir,
        image_names,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        device=args.device,
    )

    coco_results = preds_to_coco_results(preds_by_image, coco_gt_dict)
    coco_metrics = compute_coco_metrics(coco_gt_dict, coco_results, classes)

    preds_payload = {
        "model": args.model_id,
        "prompt_variant": args.prompt_variant,
        "split": args.split,
        "box_threshold": args.box_threshold,
        "text_threshold": args.text_threshold,
        "ms_per_image": ms_per_image,
        "predictions": preds_by_image,
    }
    args.out_preds.parent.mkdir(parents=True, exist_ok=True)
    args.out_preds.write_text(json.dumps(preds_payload, ensure_ascii=False) + "\n", encoding="utf-8")

    metrics_payload = {
        "model": f"{args.model_id} ({args.prompt_variant})",
        "split": args.split,
        "images": len(image_names),
        "ms_per_image": ms_per_image,
        **coco_metrics,
    }
    print(json.dumps({"map50": metrics_payload["map50"], "map50_95": metrics_payload["map50_95"], "ms_per_image": ms_per_image}, indent=2))

    if args.out_metrics is not None:
        args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.out_metrics.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
