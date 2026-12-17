"""Streamlit entry point for the anonymous Papeer v1 experience."""

from __future__ import annotations

import logging
import tempfile
import uuid
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from langchain_core.messages import AIMessage, HumanMessage

from backend.audio.browser_tts import tts_component_html
from backend.audio.transcription import (
    TranscriptionError,
    normalize_chat_input,
    transcribe_audio,
)
from backend.btw_handler import handle_btw
from backend.config import ConfigurationError, load_settings
from backend.guardrails import GuardrailError, UploadBlockedError
from backend.ingestion.indexing import index_uploaded_document
from backend.ingestion.validators import ValidationError, parse_url_list
from backend.ingestion.pipeline import ingest_upload, make_asset_store
from backend.paper_loader import (
    arxiv_document_key,
    load_arxiv,
    load_document,
    load_webpage,
    set_document_title,
)
from backend.rag_graph import build_graph
from backend.retrieval.multimodal_store import MultimodalStore
from backend.vector_store import (
    add_paper,
    delete_expired_documents,
    delete_session_documents,
    document_id_for_bytes,
    list_papers,
)

logger = logging.getLogger(__name__)

st.set_page_config(page_title="Papeer", page_icon="📚", layout="centered")

try:
    load_settings()
except ConfigurationError:
    # Configuration details go only to server logs, never the public UI.
    logger.exception("Papeer configuration validation failed")
    st.error("Papeer is temporarily unavailable. Please try again later.")
    st.stop()


@st.cache_resource
def get_graph():
    return build_graph()


@st.cache_data(ttl=3600, show_spinner=False)
def cleanup_expired_documents() -> bool:
    """Run the shared cleanup at most once per process per hour."""
    settings = load_settings()
    delete_expired_documents()
    # Figure/table vectors and their images carry the same 24-hour promise.
    MultimodalStore(settings).delete_expired(make_asset_store(settings))
    return True


def _initialize_session() -> None:
    # This identifier exists only in this browser's Streamlit session state.
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def _conversation_messages() -> list[HumanMessage | AIMessage]:
    messages: list[HumanMessage | AIMessage] = []
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            messages.append(HumanMessage(content=message["content"]))
        else:
            messages.append(AIMessage(content=message["content"]))
    return messages


def _load_error_message(name: str, exc: Exception) -> str:
    """A user-facing reason for a failed upload, without internal details."""
    if isinstance(exc, UploadBlockedError):
        return f"Not added {name}: {exc}"
    if isinstance(exc, GuardrailError):
        return (
            f"Could not add {name}: the safety scan is busy. "
            "Please try again in a minute."
        )
    return f"Could not process {name}."


def _show_saved_messages(key: str) -> None:
    """Show results saved before the last st.rerun(), which clears the page."""
    for level, text in st.session_state.pop(key, []):
        getattr(st, level)(text)


def _add_documents(
    docs, document_id: str, document_title: str, source_type: str
) -> bool:
    return add_paper(
        docs=docs,
        session_id=st.session_state.session_id,
        document_id=document_id,
        document_title=document_title,
        source_type=source_type,
    )


_initialize_session()
try:
    cleanup_expired_documents()
except Exception:
    # An unsuccessful cleanup must not prevent a user from deleting their own data.
    logger.exception("Document expiry cleanup failed")

graph = get_graph()
session_id = st.session_state.session_id
settings = load_settings()

with st.sidebar:
    st.session_state.accuracy_stt = st.toggle(
        "Use accuracy-focused transcription",
        value=st.session_state.get("accuracy_stt", False),
        help="Uses Groq whisper-large-v3 instead of the faster turbo model.",
    )
    if st.button("Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    if st.button("Delete my documents", use_container_width=True, type="secondary"):
        try:
            delete_session_documents(session_id)
            MultimodalStore(settings).delete_session(
                session_id, make_asset_store(settings)
            )
            st.session_state.chat_history = []
            # A fresh ID prevents any late request from reusing deleted vectors.
            st.session_state.session_id = str(uuid.uuid4())
            st.success("Your uploaded documents were deleted.")
        except Exception:
            logger.exception("Unable to delete session documents")
            st.error("We could not delete your documents right now. Please try again.")

    st.divider()
    st.markdown("## 📄 Documents")
    st.caption("Anonymous uploads are automatically deleted after 24 hours.")

    st.markdown("**Upload Files**")
    uploaded_files = st.file_uploader(
        "PDF, TXT, or Markdown",
        type=["pdf", "txt", "md", "markdown"],
        # One source of truth: MAX_FILE_SIZE_MB, also enforced by validate_upload.
        max_upload_size=settings.max_file_size_mb,
        accept_multiple_files=True,
        key="uploader",
        label_visibility="collapsed",
    )
    # Results are kept across the rerun below so errors stay visible.
    _show_saved_messages("file_load_messages")
    if st.button("Add Files", use_container_width=True, key="btn_add_files"):
        if not uploaded_files:
            st.warning("No files selected.")
        else:
            file_messages: list[tuple[str, str]] = []
            with st.spinner("Processing files…"):
                for uploaded_file in uploaded_files:
                    file_bytes = uploaded_file.getvalue()
                    suffix = Path(uploaded_file.name).suffix.lower()
                    temp_path: str | None = None
                    try:
                        result = ingest_upload(
                            uploaded_file.name, file_bytes, session_id, settings
                        )
                        with tempfile.NamedTemporaryFile(
                            delete=False, suffix=suffix
                        ) as temporary_file:
                            temporary_file.write(file_bytes)
                            temp_path = temporary_file.name
                        docs = load_document(temp_path)
                        title = Path(uploaded_file.name).stem
                        set_document_title(docs, title)
                        inserted, multimodal_warning = index_uploaded_document(
                            docs=docs,
                            elements=result.elements,
                            asset_store=make_asset_store(settings),
                            session_id=st.session_state.session_id,
                            document_id=document_id_for_bytes(file_bytes),
                            document_title=title,
                            source_type=suffix.removeprefix("."),
                            settings=settings,
                        )
                        if inserted:
                            counts: dict[str, int] = {}
                            for element in result.elements:
                                counts[element.content_type] = (
                                    counts.get(element.content_type, 0) + 1
                                )
                            file_messages.append(
                                (
                                    "success",
                                    f"Added: {uploaded_file.name} ({', '.join(f'{kind}: {count}' for kind, count in counts.items())})",
                                )
                            )
                            file_messages.extend(
                                ("warning", warning) for warning in result.warnings
                            )
                            if multimodal_warning:
                                file_messages.append(("warning", multimodal_warning))
                        else:
                            file_messages.append(
                                ("info", f"Already loaded: {uploaded_file.name}")
                            )
                    except Exception as exc:
                        logger.exception(
                            "Upload processing failed for %s", uploaded_file.name
                        )
                        file_messages.append(
                            ("error", _load_error_message(uploaded_file.name, exc))
                        )
                    finally:
                        if temp_path:
                            Path(temp_path).unlink(missing_ok=True)
            st.session_state.file_load_messages = file_messages
            st.rerun()

    st.markdown("**Web Pages**")
    url_input = st.text_area(
        "URLs (one per line)",
        key="url_area",
        height=80,
        label_visibility="collapsed",
        placeholder="https://example.com/paper",
    )
    # Results are kept across the rerun below so blocked URLs stay visible.
    _show_saved_messages("url_load_messages")
    if st.button("Load URLs", use_container_width=True, key="btn_load_urls"):
        try:
            urls = parse_url_list(url_input, settings)
        except ValidationError as exc:
            st.error(str(exc))
            urls = []
        else:
            if not urls:
                st.warning("Enter at least one URL.")
        if urls:
            messages: list[tuple[str, str]] = []
            with st.spinner("Loading web pages…"):
                for url in urls:
                    try:
                        docs = load_webpage(url)
                        inserted = _add_documents(
                            docs,
                            document_id_for_bytes(url.encode()),
                            docs[0].metadata.get("title", url) if docs else url,
                            "web",
                        )
                        verb = "Loaded" if inserted else "Already loaded"
                        messages.append(("success", f"{verb}: {url[:60]}"))
                    except ValidationError as exc:
                        logger.warning("Blocked URL load: %s", exc)
                        messages.append(("error", f"Blocked {url[:60]}: {exc}"))
                    except Exception as exc:
                        logger.exception("Web page loading failed")
                        messages.append(("error", _load_error_message(url[:60], exc)))
            st.session_state.url_load_messages = messages
            st.rerun()

    st.markdown("**ArXiv Papers**")
    arxiv_query = st.text_input(
        "Paper title or ArXiv ID",
        key="arxiv_input",
        label_visibility="collapsed",
        placeholder="1706.03762 or Attention Is All You Need",
    )
    # Results are kept across the rerun below so errors stay visible.
    _show_saved_messages("arxiv_load_messages")
    if st.button("Load ArXiv Paper", use_container_width=True, key="btn_load_arxiv"):
        if not arxiv_query.strip():
            st.warning("Enter a paper title or ArXiv ID.")
        else:
            arxiv_messages: list[tuple[str, str]] = []
            with st.spinner("Loading from ArXiv…"):
                try:
                    docs = load_arxiv(arxiv_query.strip())
                    title = (
                        docs[0].metadata.get("title", arxiv_query.strip())
                        if docs
                        else arxiv_query.strip()
                    )
                    inserted = _add_documents(
                        docs,
                        document_id_for_bytes(
                            arxiv_document_key(docs, arxiv_query)
                        ),
                        title,
                        "pdf",
                    )
                    arxiv_messages.append(
                        ("success", f"{'Loaded' if inserted else 'Already loaded'}: {title}")
                    )
                except Exception as exc:
                    logger.exception("ArXiv loading failed")
                    arxiv_messages.append(
                        (
                            "error",
                            _load_error_message("that ArXiv paper", exc)
                            if isinstance(exc, (GuardrailError, UploadBlockedError))
                            else "Could not load that ArXiv paper. Check the title or ID and try again.",
                        )
                    )
            st.session_state.arxiv_load_messages = arxiv_messages
            st.rerun()

    st.divider()
    st.markdown("### Loaded Documents")
    try:
        document_titles = list_papers(session_id)
    except Exception:
        logger.exception("Document listing failed")
        document_titles = None
    if document_titles is None:
        st.caption("Document list is temporarily unavailable.")
    elif document_titles:
        for title in document_titles:
            st.markdown(f"- {title}")
    else:
        st.caption("No documents loaded yet.")

st.title("📚 Papeer — Research Paper Assistant")
st.markdown(
    "Ask questions about your uploaded papers, verify claims against current "
    "literature, or search the web."
)
st.caption(
    "Chat history is kept only for this browser session and is not retained after a restart."
)
st.divider()

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and settings.enable_browser_tts:
            components.html(tts_component_html(message["content"]), height=70)

if st.session_state.get("pending_transcript"):
    st.info("Review the recording transcript before sending it.")
    edited = st.text_area(
        "Speech transcript", value=st.session_state.pending_transcript
    )
    send, cancel = st.columns(2)
    if send.button("Send transcript", use_container_width=True):
        st.session_state.pending_prompt = edited.strip()
        del st.session_state.pending_transcript
        st.rerun()
    if cancel.button("Cancel recording", use_container_width=True):
        del st.session_state.pending_transcript
        st.rerun()

def _read_chat_input() -> str | None:
    """Return the submitted question, transcribing recorded audio first.

    This calls st.chat_input directly. Replacing st.chat_input with a wrapper
    wrapped the previous wrapper on every rerun (Streamlit re-executes this
    script), so the call chain grew until Python's recursion limit crashed the
    app for every user of the process.
    """
    value = st.chat_input(
        "Type or record your question",
        accept_audio=settings.enable_audio_input,
        audio_sample_rate=16000,
        submit_mode="disable",
    )
    if value is None:
        return st.session_state.pop("pending_prompt", None)
    typed, audio = normalize_chat_input(value)
    if audio is None:
        return typed
    try:
        transcript = transcribe_audio(
            audio.getvalue(),
            getattr(audio, "name", "recording.webm"),
            getattr(audio, "type", None),
            settings,
            st.session_state.get("accuracy_stt", False),
        )
        st.session_state.pending_transcript = transcript.text
        st.rerun()
    except (TranscriptionError, ValueError) as exc:
        st.error(str(exc))
    return None


if prompt := _read_chat_input():
    is_btw = prompt.strip().lower().startswith("/btw")
    if is_btw:
        query = prompt.strip()[4:].strip()
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            if not query:
                st.markdown("Please add a question after `/btw`.")
            else:
                placeholder = st.empty()
                answer = ""
                try:
                    # With guardrails on, the answer arrives in one piece after
                    # the output check, so show progress while it is generated.
                    with st.spinner("Thinking…"):
                        for chunk in handle_btw(query):
                            answer += chunk
                            placeholder.markdown(answer + "▌")
                    placeholder.markdown(answer)
                except Exception:
                    logger.exception("Side-channel response failed")
                    placeholder.error(
                        "I could not answer that right now. Please try again."
                    )
    else:
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("assistant"):
            placeholder = st.empty()
            try:
                input_state = {
                    "messages": _conversation_messages(),
                    "session_id": session_id,
                    "query": prompt,
                    "route": None,
                    "retrieved_docs": [],
                    "retrieval_attempts": 0,
                    "claim_verdict": None,
                    "claim_source": None,
                    "superseding_papers": [],
                    "answer": None,
                    "is_relevant": None,
                    "rewrite_count": 0,
                    "search_filters": {},
                    "search_queries": [],
                    "web_fallback_attempted": False,
                }
                result = graph.invoke(input_state)
                answer = result.get("answer") or "No response generated."
                placeholder.markdown(answer)
            except Exception:
                logger.exception("Grounded response failed")
                answer = "I could not answer that right now. Please try again."
                placeholder.error(answer)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
