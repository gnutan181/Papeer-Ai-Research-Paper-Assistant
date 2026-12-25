"""Tell Langfuse what Papeer's Groq models cost, so traces show costs.

    uv run python scripts/langfuse_prices.py

Safe to repeat. Uses LANGFUSE_* from .env. Langfuse prices only what it receives
after this runs, not older traces. Prices are Groq's list prices in USD from
https://console.groq.com/docs/models (December 2026); update them here when Groq
changes them.
"""

from __future__ import annotations

import os

import httpx
from dotenv import load_dotenv

MILLION = 1_000_000


def per_token(input_usd: float, output_usd: float) -> dict[str, float]:
    """USD per million tokens, as Langfuse wants them: per token, for each usage key
    that LangChain reports. Reasoning tokens are billed as output; cached input at
    half price."""
    return {
        "input": input_usd / MILLION,
        "input_cache_read": input_usd / 2 / MILLION,
        "output": output_usd / MILLION,
        "output_reasoning": output_usd / MILLION,
    }


def per_audio_second(usd_per_hour: float) -> dict[str, float]:
    return {"input": usd_per_hour / 3600}


MODELS = {
    # name: (pattern matched against the model of a generation, unit, prices)
    "groq/gpt-oss-120b": (r"(?i)^(openai/)?gpt-oss-120b$", "TOKENS", per_token(0.33, 0.71)),
    "groq/gpt-oss-20b": (
        r"(?i)^(openai/)?gpt-oss-(safeguard-)?20b$",
        "TOKENS",
        per_token(0.17, 0.36),
    ),
    "groq/llama-prompt-guard-2-86m": (
        r"(?i)^(meta-llama/)?llama-prompt-guard-2-86m$",
        "TOKENS",
        per_token(0.04, 0.04),
    ),
    # Describes charts and images at upload (VISION_MODEL).
    "groq/qwen3.8-27b": (r"(?i)^(qwen/)?qwen3\.8-27b$", "TOKENS", per_token(0.80, 4.00)),
    "groq/whisper-large-v3": (r"(?i)^whisper-large-v3$", "SECONDS", per_audio_second(0.111)),
    "groq/whisper-large-v3-turbo": (
        r"(?i)^whisper-large-v3-turbo$",
        "SECONDS",
        per_audio_second(0.04),
    ),
}


def main() -> None:
    load_dotenv()
    client = httpx.Client(
        base_url=os.environ["LANGFUSE_BASE_URL"],
        auth=(os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"]),
        timeout=30,
    )
    existing, page = {}, 1
    while True:
        response = client.get("/api/public/models", params={"limit": 100, "page": page})
        response.raise_for_status()
        body = response.json()
        existing |= {
            model["modelName"]: model["id"]
            for model in body["data"]
            if not model.get("isLangfuseManaged")
        }
        if page >= body["meta"]["totalPages"]:
            break
        page += 1
    for name, (pattern, unit, prices) in MODELS.items():
        definition = {
            "modelName": name,
            "matchPattern": pattern,
            "unit": unit,
            "pricingTiers": [
                {
                    "name": "Standard",
                    "isDefault": True,
                    "priority": 0,
                    "conditions": [],
                    "prices": prices,
                }
            ],
        }
        if name in existing:
            response = client.put(f"/api/public/models/{existing[name]}", json=definition)
        else:
            response = client.post("/api/public/models", json=definition)
        if response.status_code == 403:
            raise SystemExit(
                "Langfuse refused: this API key may not change model prices (it needs the "
                '"models:CUD" permission). Create a key that may, in Langfuse: Settings > '
                "API Keys, and put it in .env; or add the prices by hand in Settings > "
                "Models, as listed in MODELS in this script."
            )
        response.raise_for_status()
        print(("Updated " if name in existing else "Added ") + name)


if __name__ == "__main__":
    main()
