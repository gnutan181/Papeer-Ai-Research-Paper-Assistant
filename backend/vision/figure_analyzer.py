"""A vision model's reading of one figure: chart, diagram, table image."""

from __future__ import annotations

import base64

from backend import providers
from backend.config import Settings
from backend.tracing import observe
from backend.vision.prompts import FIGURE_PROMPT
from backend.vision.schemas import FigureAnalysis


def _tokens(response: object) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    counts = [getattr(usage, name, 0) for name in ("prompt_tokens", "completion_tokens")]
    sent, received = (value if isinstance(value, int) else 0 for value in counts)
    return sent, received


def analyze_figure(
    image: bytes, settings: Settings, client: object | None = None, wait: bool = True
) -> FigureAnalysis:
    """``wait=False`` raises at once when Groq asks to slow down, so that the
    caller can wait in its own way."""
    if not settings.enable_vision:
        raise RuntimeError("Vision analysis is disabled.")
    if client is None:
        from groq import Groq

        client = Groq(
            api_key=settings.groq_api_key, timeout=30, max_retries=2 if wait else 0
        )
    encoded = base64.b64encode(image).decode("ascii")
    # Langfuse gets the prompt and the image's size, not the image: it is part
    # of the user's document.
    with observe(
        "describe-figure",
        "generation",
        model=settings.vision_model,
        input=[{"role": "user", "content": [FIGURE_PROMPT, f"<PNG image, {len(image)} bytes>"]}],
        model_parameters={"response_format": "json_object"},
    ) as step:
        response = client.chat.completions.create(
            model=settings.vision_model,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": FIGURE_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{encoded}"},
                        },
                    ],
                }
            ],
        )
        sent, received = _tokens(response)
        providers.record_usage(
            "groq", settings.vision_model, calls=1, input_tokens=sent, output_tokens=received
        )
        content = response.choices[0].message.content
        step.update(output=content, usage_details={"input": sent, "output": received})
    return FigureAnalysis.model_validate_json(content)
