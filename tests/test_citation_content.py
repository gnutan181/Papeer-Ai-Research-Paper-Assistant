"""The citation validator removes invented citations, not ordinary bracketed text."""

from __future__ import annotations

import pytest

from backend.citations.formatter import validate_citations

EVIDENCE = [
    {"document_title": "Attention", "page_number": 3, "citation_id": "S1"},
    {"citation_label": "Web result", "citation_id": "S2"},
]


def clean(answer: str) -> str:
    return validate_citations(answer, EVIDENCE)[0]


@pytest.mark.parametrize(
    "text",
    [
        "Probabilities lie in [0, 1].",
        "Dropout rates in [0.1, 0.3] were tried.",
        "As the paper notes in [12], attention scales quadratically.",
        "References [3, 7] describe earlier work.",
        "x[i] is the i-th token and W[q] the query weights.",
        "Nested indexing a[1][2] and f(x)[0] both work.",
        "The tensor has shape [batch, seq_len, d_model].",
        "[Note: the authors did not release code.]",
        "Use `arr[0]` to read the first element.",
        "```python\nscores = q[0] @ k[0].T\nlabels = [made, up]\n```",
    ],
)
def test_ordinary_bracketed_content_is_kept(text):
    assert clean(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Claim [S9].", "Claim ."),
        ("Claim [S1, S8].", "Claim [S1]."),
        ("Claim [S8; S9].", "Claim ."),
        ("Claim [Fake Paper, p. 12].", "Claim ."),
        ("Claim [Unknown, pp. 4-5].", "Claim ."),
        ("Claim [Smith et al., 2020].", "Claim ."),
    ],
)
def test_invented_citations_are_removed(text, expected):
    assert clean(text) == expected


def test_real_citations_are_kept_and_reported():
    answer = "A [S1]. B [Attention, p. 3]. C [Web result]. D [S2, S1]."
    cleaned, seen = validate_citations(answer, EVIDENCE)
    assert cleaned == answer
    assert seen == ["S1", "Attention, p. 3", "Web result", "S2", "S1"]


def test_mixed_answer():
    answer = (
        "Softmax outputs lie in [0, 1] [S1], unlike [S7]. "
        "See x[i] and `y[j]`; also [Made Up, p. 2]."
    )
    assert clean(answer) == (
        "Softmax outputs lie in [0, 1] [S1], unlike . See x[i] and `y[j]`; also ."
    )


def test_markdown_links_are_untouched():
    text = "See [the code](https://github.com/x/y) and [S1]."
    assert clean(text) == text
