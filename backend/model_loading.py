"""One lock for loading models.

``transformers`` is not safe to import, or to load a model with, from two
threads at once: one of them fails with an ImportError or a RuntimeError. The
API loads Prompt Guard and the retrieval models in separate threads, so each
of them loads under this lock. Using a loaded model does not need it.
"""

from __future__ import annotations

import threading

LOAD_LOCK = threading.RLock()
