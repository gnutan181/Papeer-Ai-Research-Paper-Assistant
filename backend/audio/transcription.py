"""Groq Whisper adapter with bounded retryable failure handling."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass

from backend.config import Settings
from backend.ingestion.validators import validate_audio
from backend.tracing import observe


class TranscriptionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Transcript:
    text: str
    model: str


# Groq bills at least this many seconds per request.
MIN_BILLED_SECONDS = 10


def _billed_seconds(response: object) -> dict[str, int]:
    duration = getattr(response, "duration", None)
    if not isinstance(duration, int | float):
        return {}
    return {"input": max(round(duration), MIN_BILLED_SECONDS)}


def transcribe_audio(
    data: bytes,
    filename: str,
    mime_type: str | None,
    settings: Settings,
    accuracy_sensitive: bool = False,
    client: object | None = None,
) -> Transcript:
    validate_audio(filename, data, mime_type, settings)
    model = "whisper-large-v3" if accuracy_sensitive else "whisper-large-v3-turbo"
    if client is None:
        try:
            from groq import Groq

            client = Groq(api_key=settings.groq_api_key, timeout=30)
        except ImportError as exc:
            raise TranscriptionError(
                "Speech transcription is not installed in this deployment."
            ) from exc
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            with observe(
                "transcribe-audio",
                "generation",
                model=model,
                input={"audio_bytes": len(data), "mime_type": mime_type},
            ) as step:
                response = client.audio.transcriptions.create(
                    file=(filename, io.BytesIO(data)),
                    model=model,
                    # Also gives the length of the recording, which Groq bills.
                    response_format="verbose_json",
                    temperature=0.0,
                )
                text = str(getattr(response, "text", "")).strip()
                step.update(output=text, usage_details=_billed_seconds(response))
            if not text:
                raise TranscriptionError("No speech was detected in that recording.")
            return Transcript(text=text, model=model)
        except Exception as exc:  # noqa: BLE001 - provider SDK has many transport exception types
            last_error = exc
            if attempt == 0 and ("429" in str(exc) or "timeout" in str(exc).lower()):
                time.sleep(0.4)
                continue
            break
    raise TranscriptionError(
        "Transcription is temporarily unavailable. Please type your question."
    ) from last_error
