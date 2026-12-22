"""Load the models a question needs once, when the process starts."""

from __future__ import annotations

import logging
import time

from backend.config import Settings

logger = logging.getLogger(__name__)


def warm_up_models(settings: Settings) -> None:
    """Load the text embedding model, the reranker and, when figures are
    searched by image, the visual model, so no question waits for a load.

    Each model stays in memory for the life of the process. A question that
    arrives during the load waits for it instead of loading a second copy.
    Never raises: a model that cannot load is tried again by the next question,
    which then answers without it where it can.
    """
    from backend import vector_store
    from backend.embeddings import text_embeddings, visual_embeddings

    loaders = [
        ("text embeddings", lambda: text_embeddings.embed_texts(["warm-up"])),
        ("reranker", lambda: vector_store.get_reranker().predict([("warm-up", "warm-up")])),
    ]
    if settings.enable_image_embeddings:
        loaders.append(
            ("visual embeddings", lambda: visual_embeddings.embed_visual_texts(["warm-up"]))
        )
    for name, load in loaders:
        started = time.perf_counter()
        try:
            load()
        except Exception as exc:  # noqa: BLE001 - questions retry and degrade
            logger.warning("The %s model did not load (%s).", name, type(exc).__name__)
            continue
        logger.info("Loaded the %s model in %.1f s.", name, time.perf_counter() - started)
