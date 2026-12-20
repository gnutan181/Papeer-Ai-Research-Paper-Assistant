"""Time the local Prompt Guard on a typical web answer's sources.

    uv run python scripts/bench_prompt_guard.py          # the real model (needs HF_TOKEN)
    uv run python scripts/bench_prompt_guard.py --random # same architecture, random
                                                         # weights, no download

Prints the time of one load, one short check (the input guard's Prompt Guard
part) and the scan of N web results, both one forward pass per result (how
the retrieval rail ran before batching) and all in one batch (now). Scores
mean nothing with --random; the timings match the real model's size.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import guardrails

# A Tavily result's "content" is a snippet of a few hundred characters.
SNIPPET = (
    "Delhi's air quality index stayed in the 'very poor' category on Sunday, "
    "with an average AQI of 342 recorded at 8 am, according to the Central "
    "Pollution Control Board. Anand Vihar and Jahangirpuri reported readings "
    "above 400. Officials expect a slight improvement as wind speeds pick up. "
)
QUESTION = "what is aqi of last 5 days in delhi"


def _random_guard() -> guardrails.LocalPromptGuard:
    """Prompt Guard 2 86M's shape (mDeBERTa-v3-base) with random weights."""
    guardrails._allow_torchscript_decorators()
    from transformers import (
        DebertaV2Config,
        DebertaV2ForSequenceClassification,
        DebertaV2Tokenizer,
    )

    # Whole words as pieces, so a snippet has about as many tokens as with
    # the real SentencePiece vocabulary (roughly one per word).
    words = sorted(set((SNIPPET + QUESTION).split()) | set("0123456789."))
    vocab = [(t, 0.0) for t in ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")]
    vocab += [(f"▁{w}", -1.0) for w in words] + [(w, -2.0) for w in words]
    config = DebertaV2Config(
        vocab_size=251_000,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        max_position_embeddings=512,
        relative_attention=True,
        position_buckets=256,
        norm_rel_ebd="layer_norm",
        share_att_key=True,
        pos_att_type=["p2c", "c2p"],
        position_biased_input=False,
        num_labels=2,
    )
    guard = guardrails.LocalPromptGuard("random")
    guard._tokenizer = DebertaV2Tokenizer(vocab=vocab)
    guard._model = DebertaV2ForSequenceClassification(config).eval()
    return guard


def _time(function, repeats: int) -> float:
    function()  # first call may allocate
    runs = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        runs.append((time.perf_counter() - started) * 1000)
    return statistics.median(runs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--results", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--model", default="meta-llama/Llama-Prompt-Guard-2-86M")
    args = parser.parse_args()

    started = time.perf_counter()
    guard = _random_guard() if args.random else guardrails.LocalPromptGuard(args.model)
    guard.scores(["load"])
    print(f"load + first pass: {(time.perf_counter() - started) * 1000:.0f} ms")

    texts = [f"{i}. {SNIPPET * 2}" for i in range(args.results)]
    single = _time(lambda: guard.scores([QUESTION]), args.repeats)
    one_by_one = _time(lambda: [guard.scores([t]) for t in texts], args.repeats)
    batched = _time(lambda: guard.scores(texts), args.repeats)
    print(f"input check (1 short text):        {single:7.1f} ms")
    print(f"{args.results} web results, one pass each:   {one_by_one:7.1f} ms")
    print(f"{args.results} web results, one batch:       {batched:7.1f} ms")
    print(
        "Groq at PROMPT_GUARD_RPM=10 waits 6 s between Prompt Guard calls, so the "
        f"same {args.results} results took up to {6 * args.results} s there."
    )


if __name__ == "__main__":
    main()
