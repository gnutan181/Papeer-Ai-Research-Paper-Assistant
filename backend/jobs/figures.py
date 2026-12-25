"""Describes figures in the background while a phase does its own work.

The vision model's limit is tokens per minute, so most of its time is waiting,
which costs no CPU. Reading a paper's text, or its tables with Docling, is all
CPU. Side by side, the wait costs nothing.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, Self

from backend import providers
from backend.jobs.errors import classify
from backend.tracing import in_this_context
from backend.vision.schemas import FigureAnalysis

logger = logging.getLogger(__name__)
RETRY_SECONDS = 5
MAX_FAILURES = 3  # in a row, other than being told to slow down
CALL_SECONDS = 35  # a little more than one call may take


def _key(figure: dict[str, Any]) -> tuple:
    return figure["page"], *figure["box"]


class FigureReader:
    """Reads figures one by one in a thread until stopped. What it does not get
    to, or cannot do, is left for the vision queue. It never raises, and saves
    nothing: the phase takes the readings and stores them itself."""

    def __init__(
        self,
        figures: list[tuple[dict[str, Any], bytes]],
        analyze: Callable[[bytes], FigureAnalysis],
        traced: Callable[[], AbstractContextManager[Any]],
    ) -> None:
        self._figures, self._analyze, self._traced = figures, analyze, traced
        self._wanted = {_key(figure) for figure, _ in figures}
        self._readings: list[tuple[dict[str, Any], FigureAnalysis | None]] = []
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> Self:
        if self._figures:
            self._thread = threading.Thread(
                target=in_this_context(self._run), name="figures", daemon=True
            )
            self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def stop(self) -> None:
        """Ends a wait at once; a call under way is finished, not wasted."""
        self._stopped.set()
        if self._thread:
            self._thread.join(timeout=CALL_SECONDS)

    def keep(self, figures: list[dict[str, Any]]) -> None:
        """Only these are still wanted: others turned out to be tables."""
        self._wanted = {_key(figure) for figure in figures}

    def take(self) -> list[tuple[dict[str, Any], FigureAnalysis | None]]:
        """The wanted readings since the last call. None: could not be read."""
        with self._lock:
            readings, self._readings = self._readings, []
        return [reading for reading in readings if _key(reading[0]) in self._wanted]

    def _run(self) -> None:
        try:
            with self._traced():
                for figure, image in self._figures:
                    if not self._read(figure, image):
                        return
        except Exception as exc:  # noqa: BLE001 - the vision queue does the rest
            logger.warning("Figures are left for later (%s)", type(exc).__name__)

    def _read(self, figure: dict[str, Any], image: bytes) -> bool:
        """False when the rest should be left alone."""
        failures = 0
        while not self._stopped.is_set():
            if _key(figure) not in self._wanted:
                return True
            if wait := providers.paused_for("vision"):
                self._stopped.wait(wait)
                continue
            analysis = None
            try:
                analysis = self._analyze(image)
            except ValueError as exc:  # an unreadable reply: skip this figure only
                logger.warning("A figure was not described (%s)", type(exc).__name__)
            except Exception as exc:  # noqa: BLE001
                error = classify(exc, "vision")
                failures += error.code != "rate_limited"
                if not error.transient or failures >= MAX_FAILURES:
                    logger.warning("Figures are left for later (%s)", type(exc).__name__)
                    return False
                self._stopped.wait(error.retry_after or RETRY_SECONDS)
                continue
            with self._lock:
                self._readings.append((figure, analysis))
            return True
        return False
