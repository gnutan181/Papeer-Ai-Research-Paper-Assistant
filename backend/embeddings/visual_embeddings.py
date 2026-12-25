from __future__ import annotations

import threading
from collections.abc import Sequence
from io import BytesIO

from backend.model_loading import LOAD_LOCK

VISUAL_MODEL = "google/siglip2-base-patch16-224"
# SigLIP2 reads the text's meaning from the last position, and was trained with
# every text in lower case and padded to this length. Other padding gives a
# meaningless vector.
TEXT_LENGTH = 64
_model = _processor = None
_lock = threading.Lock()


def _load():
    global _model, _processor
    with _lock:
        if _model is None:
            with LOAD_LOCK:
                from transformers import AutoModel, AutoProcessor

                _processor = AutoProcessor.from_pretrained(VISUAL_MODEL)
                _model = AutoModel.from_pretrained(VISUAL_MODEL)
                _model.eval()
    return _model, _processor


def _normalize(tensor):
    return tensor / tensor.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def embed_visual_texts(values: Sequence[str]) -> list[list[float]]:
    if not values:
        return []
    import torch

    model, processor = _load()
    with torch.inference_mode():
        output = model.get_text_features(
            **processor(
                text=[value.lower() for value in values],
                padding="max_length",
                max_length=TEXT_LENGTH,
                truncation=True,
                return_tensors="pt",
            )
        )
        features = _normalize(output.pooler_output)
    return features.cpu().tolist()


def embed_images(values: Sequence[bytes]) -> list[list[float]]:
    if not values:
        return []
    import torch
    from PIL import Image

    model, processor = _load()
    images = [Image.open(BytesIO(value)).convert("RGB") for value in values]
    with torch.inference_mode():
        output = model.get_image_features(**processor(images=images, return_tensors="pt"))
        features = _normalize(output.pooler_output)
    return features.cpu().tolist()


def visual_dimension() -> int:
    return len(embed_visual_texts(["dimension probe"])[0])
