"""The visual model's calls, on a tiny SigLIP2 with random weights."""

from __future__ import annotations

from io import BytesIO

import pytest
import torch
from PIL import Image
from transformers import SiglipConfig, SiglipModel

from backend.embeddings import visual_embeddings

SIZE = 32
WIDTH = 16


@pytest.fixture
def model_calls(monkeypatch):
    """The real transformers model class, so a change in what it returns fails
    here. The processor is a stand-in: the real one needs a download."""
    layers = {
        "hidden_size": WIDTH,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
    }
    config = SiglipConfig(
        text_config={
            **layers,
            "vocab_size": 50,
            "max_position_embeddings": visual_embeddings.TEXT_LENGTH,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
        vision_config={**layers, "image_size": SIZE, "patch_size": 16},
    )
    calls = []

    def processor(text=None, images=None, **options):
        calls.append({"text": text, **options})
        if images is not None:
            return {"pixel_values": torch.rand(len(images), 3, SIZE, SIZE)}
        length = options["max_length"]
        return {"input_ids": torch.randint(3, 50, (len(text), length))}

    model = SiglipModel(config).eval()
    monkeypatch.setattr(visual_embeddings, "_load", lambda: (model, processor))
    return calls


def _lengths(vectors: list[list[float]]) -> list[float]:
    return torch.tensor(vectors).norm(dim=-1).tolist()


def test_texts_become_unit_vectors(model_calls):
    vectors = visual_embeddings.embed_visual_texts(["a bar chart", "a diagram"])
    assert [len(vector) for vector in vectors] == [WIDTH, WIDTH]
    assert _lengths(vectors) == pytest.approx([1, 1], abs=1e-5)


def test_images_become_unit_vectors(model_calls):
    data = BytesIO()
    Image.new("RGB", (SIZE, SIZE), "white").save(data, "PNG")
    vectors = visual_embeddings.embed_images([data.getvalue()])
    assert [len(vector) for vector in vectors] == [WIDTH]
    assert _lengths(vectors) == pytest.approx([1], abs=1e-5)


def test_texts_are_prepared_as_in_the_models_training(model_calls):
    visual_embeddings.embed_visual_texts(["A Bar Chart"])
    options = model_calls[0]
    assert options["text"] == ["a bar chart"]
    assert (options["padding"], options["max_length"]) == ("max_length", 64)
    assert options["truncation"] is True
