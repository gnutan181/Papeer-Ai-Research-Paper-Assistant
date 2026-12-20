"""Starts a real worker or dispatcher for test_chaos.py, without paid services.

    python tests/jobs/chaos_process.py worker|dispatcher

Only the model and the web are replaced: PostgreSQL, Redis, Celery, Qdrant and
every line of backend/jobs are real.
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend import vector_store
from backend.jobs import pipeline
from backend.retrieval import multimodal_store


class SlowEmbeddings:
    """Long enough for a test to kill the worker in the middle."""

    def embed_documents(self, texts):
        Path(os.environ["CHAOS_DIR"], "embedding").touch()
        time.sleep(float(os.environ.get("CHAOS_EMBED_SECONDS", "0")))
        return [[0.1] * vector_store.EMBEDDING_DIM for _ in texts]


vector_store._embeddings = SlowEmbeddings()
multimodal_store.embed_texts = lambda texts: [[0.1] * 384 for _ in texts]
_parse = pipeline.ingest_upload


def _count_parses(*args):
    with Path(os.environ["CHAOS_DIR"], "parses").open("a") as file:
        file.write("x")
    return _parse(*args)


pipeline.ingest_upload = _count_parses

if __name__ == "__main__":
    if sys.argv[1] == "dispatcher":
        from backend import dispatcher

        dispatcher.main()
    else:
        from backend import worker

        pool = ["--pool=solo"] if os.name == "nt" else ["--concurrency=1"]
        worker.app.worker_main(["worker", "-Q", "cpu,io", "-n", f"w{os.getpid()}@test", *pool])
