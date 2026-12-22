"""ArXiv papers behind answers: their details and PDF, for the sources panel.

Only arxiv.org is contacted, and only with an id that passed ID_PATTERN, so a
request can never be pointed at another host.
"""

from __future__ import annotations

import logging
import re
import urllib.request
import xml.etree.ElementTree as ET
from functools import lru_cache

from backend.ingestion.asset_store import AssetStore, is_missing
from backend.paper_loader import MAX_ARXIV_BYTES, _arxiv_search, _extract_arxiv_id

logger = logging.getLogger(__name__)

# New-style ids (2007 onwards), as the loader accepts them; a version is allowed.
ID_PATTERN = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$")
_ATOM = "{http://www.w3.org/2005/Atom}"
MAX_FEED_BYTES = 1024 * 1024
TIMEOUT_SECONDS = 20


_URL = re.compile(
    r"^https?://(?:www\.|export\.)?arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?/?$",
    re.IGNORECASE,
)


def arxiv_id_of(url: str | None) -> str | None:
    """The bare ArXiv id of an arxiv.org abstract or PDF link, else None."""
    match = _URL.match((url or "").strip())
    return match.group(1) if match else None


class PaperNotFoundError(Exception):
    """ArXiv has no paper with this id."""


class ArxivUnavailableError(Exception):
    """ArXiv could not be reached or answered something unreadable."""


def check_id(arxiv_id: str) -> str:
    if not ID_PATTERN.match(arxiv_id):
        raise ValueError("That is not an ArXiv id.")
    return arxiv_id


def _fetch(url: str, limit: int) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
            data = response.read(limit + 1)
    except Exception as exc:
        status = getattr(exc, "code", None)
        if status == 404:
            raise PaperNotFoundError from exc
        logger.warning("ArXiv request failed (%s)", type(exc).__name__)
        raise ArxivUnavailableError from exc
    if len(data) > limit:
        raise ArxivUnavailableError("The response is too large.")
    return data


def _text(entry: ET.Element, name: str) -> str:
    return " ".join((entry.findtext(f"{_ATOM}{name}") or "").split())


def parse_feed(xml: bytes, arxiv_id: str) -> dict:
    """The first entry of an ArXiv Atom feed as plain fields."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ArxivUnavailableError from exc
    entry = root.find(f"{_ATOM}entry")
    # For an unknown id ArXiv answers with an entry titled "Error".
    if entry is None or _text(entry, "title") in {"", "Error"}:
        raise PaperNotFoundError
    authors = [
        " ".join((author.findtext(f"{_ATOM}name") or "").split())
        for author in entry.findall(f"{_ATOM}author")
    ]
    bare = re.sub(r"v\d+$", "", arxiv_id)
    return {
        "arxiv_id": bare,
        "title": _text(entry, "title"),
        "authors": [name for name in authors if name],
        "summary": _text(entry, "summary"),
        "published": _text(entry, "published")[:10] or None,
        "abs_url": f"https://arxiv.org/abs/{bare}",
        "pdf_url": f"https://arxiv.org/pdf/{bare}",
    }


@lru_cache(maxsize=256)
def paper_details(arxiv_id: str) -> dict:
    """Title, authors, abstract and links. Failures are not cached."""
    check_id(arxiv_id)
    xml = _fetch(f"https://export.arxiv.org/api/query?id_list={arxiv_id}", MAX_FEED_BYTES)
    return parse_feed(xml, arxiv_id)


def paper_pdf(arxiv_id: str, store: AssetStore) -> bytes:
    """The paper's PDF, kept in the asset store after the first download."""
    check_id(arxiv_id)
    bare = re.sub(r"v\d+$", "", arxiv_id)
    key = f"arxiv/{bare}.pdf"
    try:
        return store.get(key)
    except Exception as exc:  # noqa: BLE001 - any miss means: download it
        if not is_missing(exc):
            logger.warning("Cached ArXiv PDF unreadable (%s)", type(exc).__name__)
    data = _fetch(f"https://arxiv.org/pdf/{arxiv_id}", MAX_ARXIV_BYTES)
    if not data.startswith(b"%PDF"):
        raise ArxivUnavailableError("ArXiv did not return a PDF.")
    try:
        store.put(data, key, "application/pdf")
    except Exception as exc:  # noqa: BLE001 - the preview still works
        logger.warning("Could not keep the ArXiv PDF (%s)", type(exc).__name__)
    return data


@lru_cache(maxsize=256)
def resolve(query: str) -> str:
    """The id of a paper added by title or id, as the loader found it."""
    found = _extract_arxiv_id(query)
    if found:
        return found
    try:
        return _arxiv_search(query)
    except ValueError as exc:
        raise PaperNotFoundError from exc
    except Exception as exc:
        raise ArxivUnavailableError from exc
