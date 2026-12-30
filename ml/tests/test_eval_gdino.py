"""Tes unit untuk eval_gdino.py (prompt builder dan pemetaan label ke class_id)."""

import json
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_gdino import (  # noqa: E402
    _post_process_gdino,
    _predict_with_loaded_model,
    _run_gdino_predictions,
    build_prompt_and_mapping,
    map_label_to_class_id,
    resolve_hf_token,
    split_prompt_chunks,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_build_prompt_uec_dan_descriptive() -> None:
    classes = json.loads((REPO_ROOT / "data" / "classes.json").read_text(encoding="utf-8"))

    uec_prompt, uec_map = build_prompt_and_mapping(classes, "uec")
    assert uec_prompt.endswith(".")
    assert "pork cutlet on rice" in uec_map
    assert uec_map["pork cutlet on rice"] == 0
    assert uec_map["pork cutlet"] == 1
    assert len(set(uec_map.values())) == 36

    desc_prompt, desc_map = build_prompt_and_mapping(classes, "descriptive")
    assert desc_prompt.endswith(".")
    assert len(desc_map) == 36
    assert len(set(desc_map.values())) == 36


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


def _fake_subword_encode(text: str) -> list[int]:
    tokens = [101]  # [CLS]
    for word in text.split():
        if word == ".":
            tokens.append(1012)
        else:
            pieces = max(1, (len(word) + 3) // 4)
            tokens.extend([2000] * pieces)
    tokens.append(102)  # [SEP]
    return tokens


def test_split_prompt_chunks_pecah_prompt_melebihi_batas_token() -> None:
    classes = json.loads((REPO_ROOT / "data" / "classes.json").read_text(encoding="utf-8"))

    for variant in ("uec", "descriptive"):
        prompt, phrase_to_class = build_prompt_and_mapping(classes, variant)
        counter = lambda text: len(_fake_subword_encode(text))
        assert counter(prompt) > 256

        chunks = split_prompt_chunks(
            prompt,
            phrase_to_class,
            max_tokens=252,
            token_counter=counter,
        )
        assert len(chunks) >= 2

        seen_phrases: list[str] = []
        for chunk_prompt, chunk_map in chunks:
            assert chunk_prompt.endswith(".")
            assert counter(chunk_prompt) <= 252
            chunk_phrases = [p.strip() for p in chunk_prompt.split(".") if p.strip()]
            assert set(chunk_map.keys()) == set(chunk_phrases)
            seen_phrases.extend(chunk_phrases)

        assert seen_phrases == list(phrase_to_class.keys())


def test_split_prompt_chunks_kasus_tepi() -> None:
    assert split_prompt_chunks(" . ", {"a": 0}) == []

    short_chunks = split_prompt_chunks(
        "ramen . udon .",
        {"ramen": 7, "udon": 17},
        max_tokens=252,
        token_counter=lambda text: len(_fake_subword_encode(text)),
    )
    assert short_chunks == [("ramen . udon .", {"ramen": 7, "udon": 17})]

    oversized_chunks = split_prompt_chunks(
        "very long single phrase . short .",
        {"very long single phrase": 0, "short": 1},
        max_tokens=4,
        token_counter=lambda text: len(text.split()) + 2,
    )
    assert len(oversized_chunks) == 2
    assert oversized_chunks[0][0] == "very long single phrase ."
    assert oversized_chunks[1][0] == "short ."


def test_predict_with_loaded_model_memecah_prompt_dan_gabung_deteksi(tmp_path: Path) -> None:
    from PIL import Image

    Image.new("RGB", (100, 80), color=(255, 255, 255)).save(tmp_path / "img1.jpg")
    Image.new("RGB", (100, 80), color=(0, 0, 0)).save(tmp_path / "img2.jpg")

    classes = json.loads((REPO_ROOT / "data" / "classes.json").read_text(encoding="utf-8"))
    prompt, phrase_to_class = build_prompt_and_mapping(classes, "descriptive")

    class FakeTensorList:
        def __init__(self, data: list[Any]) -> None:
            self._data = data

        def tolist(self) -> list[Any]:
            return self._data

    class FakeInputs(dict):
        def __init__(self, input_ids: list[list[int]], image_marker: int, prompt_text: str) -> None:
            super().__init__(input_ids=input_ids)
            self.input_ids = input_ids
            self.image_marker = image_marker
            self.prompt_text = prompt_text

        def to(self, _device: str) -> "FakeInputs":
            return self

    class FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return _fake_subword_encode(text)

    class FakeProcessor:
        def __init__(self) -> None:
            self.tokenizer = FakeTokenizer()

        def __call__(self, images: Any, text: str, return_tensors: str = "pt") -> FakeInputs:
            # Tandai gambar putih (img1) vs hitam (img2) dari piksel (0, 0)
            marker = images.getpixel((0, 0))[0]
            return FakeInputs([self.tokenizer.encode(text)], marker, text)

        def post_process_grounded_object_detection(
            self,
            outputs: dict[str, Any],
            input_ids: Any = None,
            threshold: float = 0.1,
            text_threshold: float = 0.1,
            target_sizes: Any = None,
        ) -> list[dict[str, Any]]:
            if outputs["marker"] == 0:
                return [{"text_labels": [], "boxes": FakeTensorList([]), "scores": FakeTensorList([])}]

            chunk_text = outputs["prompt_text"]
            if "katsudon" in chunk_text:
                return [
                    {
                        "text_labels": ["katsudon pork cutlet rice bowl"],
                        "boxes": FakeTensorList([[-5.0, 10.0, 50.0, 90.0]]),
                        "scores": FakeTensorList([0.45]),
                    }
                ]
            if "natto" in chunk_text:
                return [
                    {
                        "text_labels": ["natto fermented soybeans"],
                        "boxes": FakeTensorList([[20.0, 15.0, 80.0, 75.0]]),
                        "scores": FakeTensorList([0.85]),
                    }
                ]
            return [{"text_labels": [], "boxes": FakeTensorList([]), "scores": FakeTensorList([])}]

    class FakeConfig:
        max_text_len = 256

    class FakeModel:
        def __init__(self) -> None:
            self.config = FakeConfig()
            self.seen_lengths: list[int] = []

        def __call__(self, input_ids: list[list[int]], **_: Any) -> dict[str, Any]:
            seq_len = len(input_ids[0])
            self.seen_lengths.append(seq_len)
            if seq_len > self.config.max_text_len:
                raise RuntimeError(
                    f"The size of tensor a ({seq_len}) must match the size of tensor b ({self.config.max_text_len})"
                )
            return last_meta[-1]

    last_meta: list[dict[str, Any]] = []

    class TrackingProcessor(FakeProcessor):
        def __call__(self, images: Any, text: str, return_tensors: str = "pt") -> FakeInputs:
            inp = super().__call__(images, text, return_tensors=return_tensors)
            last_meta.append({"marker": inp.image_marker, "prompt_text": text})
            return inp

    model = FakeModel()
    preds, ms_per_image = _predict_with_loaded_model(
        model,
        TrackingProcessor(),
        prompt,
        phrase_to_class,
        tmp_path,
        ["img1.jpg", "img2.jpg"],
        box_threshold=0.1,
        text_threshold=0.1,
    )

    assert ms_per_image >= 0.0
    assert len(model.seen_lengths) >= 4  # >= 2 chunk x 2 gambar
    assert all(length <= 256 for length in model.seen_lengths)
    assert preds["img2.jpg"] == []
    assert [item["class_id"] for item in preds["img1.jpg"]] == [35, 0]
    assert preds["img1.jpg"][0]["confidence"] == 0.85
    assert preds["img1.jpg"][1]["box"] == [0.0, 10.0, 50.0, 80.0]


def test_resolve_hf_token_dari_env_dan_dotenv(tmp_path: Path, monkeypatch: Any) -> None:
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(key, raising=False)

    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "# komentar\nOTHER=123\nexport HF_TOKEN=\"hf_from_dotenv\"\n",
        encoding="utf-8",
    )

    # Fallback membaca .env dan menulisnya ke os.environ["HF_TOKEN"]
    assert resolve_hf_token(dotenv) == "hf_from_dotenv"

    # Environment variable harus lebih prioritas daripada .env
    monkeypatch.setenv("HF_TOKEN", "  hf_from_env  ")
    assert resolve_hf_token(dotenv) == "hf_from_env"

    # Mendukung alias HUGGINGFACE_HUB_TOKEN bila HF_TOKEN kosong
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setenv("HUGGINGFACE_HUB_TOKEN", "hf_alias_token")
    assert resolve_hf_token(dotenv) == "hf_alias_token"

    # Tanpa env maupun .env -> None
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    assert resolve_hf_token(tmp_path / "missing.env") is None


def test_run_gdino_predictions_teruskan_hf_token(tmp_path: Path, monkeypatch: Any) -> None:
    import types

    calls: list[tuple[str, dict[str, Any]]] = []

    class DummyNoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_: Any) -> None:
            return None

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        no_grad=lambda: DummyNoGrad(),
    )

    class DummyProcessor:
        tokenizer = None

    class DummyModel:
        class config:
            max_text_len = 256

        def to(self, _device: str) -> "DummyModel":
            return self

        def eval(self) -> None:
            return None

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> DummyProcessor:
            calls.append(("processor", {"model_id": model_id, **kwargs}))
            return DummyProcessor()

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> DummyModel:
            calls.append(("model", {"model_id": model_id, **kwargs}))
            return DummyModel()

    fake_transformers = types.SimpleNamespace(
        AutoProcessor=FakeAutoProcessor,
        AutoModelForZeroShotObjectDetection=FakeAutoModel,
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret")

    preds, ms = _run_gdino_predictions(
        "IDEA-Research/grounding-dino-tiny",
        "ramen .",
        {"ramen": 7},
        tmp_path,
        [],
        box_threshold=0.1,
        text_threshold=0.1,
        device="cpu",
    )
    assert preds == {}
    assert ms == 0.0
    assert calls == [
        ("processor", {"model_id": "IDEA-Research/grounding-dino-tiny", "token": "hf_test_secret"}),
        ("model", {"model_id": "IDEA-Research/grounding-dino-tiny", "token": "hf_test_secret"}),
    ]

    calls.clear()
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("eval_gdino.DEFAULT_DOTENV_PATH", tmp_path / "missing.env")

    _run_gdino_predictions(
        "IDEA-Research/grounding-dino-tiny",
        "ramen .",
        {"ramen": 7},
        tmp_path,
        [],
        box_threshold=0.1,
        text_threshold=0.1,
        device="cpu",
    )
    assert calls == [
        ("processor", {"model_id": "IDEA-Research/grounding-dino-tiny"}),
        ("model", {"model_id": "IDEA-Research/grounding-dino-tiny"}),
    ]
