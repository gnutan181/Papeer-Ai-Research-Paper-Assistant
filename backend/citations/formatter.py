"""Citation labels are generated/validated from retrieved metadata only."""

from __future__ import annotations

import re

from backend.ingestion.element_schema import DocumentElement


def citation_label(element: DocumentElement | dict) -> str:
    data = element.model_dump() if isinstance(element, DocumentElement) else element
    title = data.get("document_title") or data.get("source_filename") or "Source"
    label = f"{title}, p. {data.get('page_number', 1)}"
    if data.get("figure_number"):
        label += f", Figure {data['figure_number']}"
    if data.get("table_number"):
        label += f", Table {data['table_number']}"
    return label


_SOURCE_ID = re.compile(r"S\d+")
# A bracket followed by "(" is a markdown link, not a citation.
_BRACKET = re.compile(r"\[([^\]]+)\](?!\()")
# Only bracketed text shaped like a citation can be an invented citation:
# source ids ("S3", "S1, S4"), page-style labels ("Title, p. 4") and
# author-style references ("Smith et al., 2020"). Anything else, such as
# intervals [0, 1], the paper's own reference numbers [12] or notes, is
# ordinary content and is kept.
_CITATION_SHAPED = re.compile(
    r"^(?:S\d+(?:\s*[,;]\s*S\d+)*|.*,\s*p{1,2}\.\s*\d.*|.*\bet al\..*)$",
    re.IGNORECASE,
)
# Fenced blocks and inline code are copied through untouched.
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)


def _accepted_labels(element: DocumentElement | dict) -> set[str]:
    """Every form in which an answer may cite this piece of evidence.

    Retrieved chunks already carry the label shown to the model
    (``citation_label``), and the answer prompt cites sources by position
    (``citation_id`` such as "S1"); both are accepted alongside the label
    rebuilt from title and page.
    """
    data = element.model_dump() if isinstance(element, DocumentElement) else element
    labels = {citation_label(data)}
    for key in ("citation_label", "citation_id"):
        if data.get(key):
            labels.add(str(data[key]))
    return labels


def validate_citations(
    answer: str, evidence: list[DocumentElement | dict]
) -> tuple[str, list[str]]:
    allowed: set[str] = set()
    for item in evidence:
        allowed |= _accepted_labels(item)
    seen: list[str] = []

    def retain(match: re.Match[str]) -> str:
        label = match.group(1).strip()
        start = match.start()
        # x[i], f(x)[0], a[1][2]: indexing, never a citation.
        if start > 0 and (match.string[start - 1].isalnum() or match.string[start - 1] in "_)]"):
            return match.group(0)
        if label in allowed:
            seen.append(label)
            return match.group(0)
        if not _CITATION_SHAPED.match(label):
            return match.group(0)
        # Grouped source ids such as [S1, S3]: keep only the real ones.
        parts = [part.strip() for part in re.split(r"[,;]", label)]
        if len(parts) > 1 and all(_SOURCE_ID.fullmatch(part) for part in parts):
            kept = [part for part in parts if part in allowed]
            seen.extend(kept)
            return f"[{', '.join(kept)}]" if kept else ""
        # A citation-shaped label that matches no retrieved evidence is invented.
        return ""

    pieces: list[str] = []
    position = 0
    for code in _CODE.finditer(answer):
        pieces.append(_BRACKET.sub(retain, answer[position : code.start()]))
        pieces.append(code.group(0))
        position = code.end()
    pieces.append(_BRACKET.sub(retain, answer[position:]))
    return "".join(pieces), seen
