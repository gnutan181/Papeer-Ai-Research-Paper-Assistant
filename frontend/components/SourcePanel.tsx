"use client";

// The side panel beside the chat: where an answer came from. It lists the
// answer's sources and shows the chosen one: the passage the answer used,
// and a preview of the original, an uploaded PDF at the cited page, an ArXiv
// paper with its authors, abstract and PDF, or the web page's link.

import { useEffect, useRef, useState } from "react";
import { api, type ArxivPaper, type Source, type SourceDocument } from "@/lib/api";

type Props = {
  sources: Source[];
  activeId: string;
  onSelect: (sourceId: string) => void;
  onClose: () => void;
};

type Loaded<T> = { state: "loading" } | { state: "ready"; value: T } | { state: "failed"; error: string };

const MAX_TEXT_CHARS = 200_000;
const SHOWN_AUTHORS = 6;

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));
const isWebLink = (url: string | null | undefined): url is string =>
  Boolean(url && /^https?:\/\//i.test(url));

function kindOf(source: Source, document: SourceDocument | null, arxivId: string | null): string {
  if (arxivId) return "ArXiv paper";
  if (document?.source_type === "upload") {
    return document.media_type === "application/pdf" ? "Uploaded PDF" : "Uploaded file";
  }
  if (document?.source_type === "url" || source.source_type === "web") return "Web page";
  return source.source_type ? source.source_type.toUpperCase() : "Source";
}

/** Files fetched for this panel, kept while it is open so switching between
 *  sources of the same paper does not download it again. */
function useFiles() {
  const files = useRef(new Map<string, Promise<Blob>>());
  const urls = useRef<string[]>([]);
  useEffect(
    () => () => {
      urls.current.forEach((url) => URL.revokeObjectURL(url));
    },
    [],
  );
  return {
    blob(path: string): Promise<Blob> {
      let found = files.current.get(path);
      if (!found) {
        found = api.file(path);
        files.current.set(path, found);
        found.catch(() => files.current.delete(path)); // a failure may be retried
      }
      return found;
    },
    url(blob: Blob): string {
      const url = URL.createObjectURL(blob);
      urls.current.push(url);
      return url;
    },
  };
}

export function SourcePanel({ sources, activeId, onSelect, onClose }: Props) {
  const source = sources.find((item) => item.id === activeId) ?? sources[0];
  const files = useFiles();
  const [info, setInfo] = useState<Loaded<SourceDocument | null>>({ state: "loading" });
  const [paper, setPaper] = useState<Loaded<ArxivPaper> | null>(null);
  const [preview, setPreview] = useState<Loaded<{ url: string; text: string | null }> | null>(null);
  const [abstractOpen, setAbstractOpen] = useState(false);
  const [attempt, setAttempt] = useState(0);

  // What the document behind the source is.
  useEffect(() => {
    let current = true;
    setInfo({ state: "loading" });
    if (!source?.document_id) {
      setInfo({ state: "ready", value: null });
      return;
    }
    api.sourceDocument(source.document_id).then(
      (value) => current && setInfo({ state: "ready", value }),
      (error) => current && setInfo({ state: "failed", error: message(error) }),
    );
    return () => {
      current = false;
    };
  }, [source?.document_id, attempt]);

  const known = info.state === "ready" ? info.value : null;
  const arxivId = source?.arxiv_id ?? known?.arxiv_id ?? null;
  const isPdf = Boolean(arxivId) || known?.media_type === "application/pdf";
  const original = arxivId ? `/api/arxiv/${arxivId}/pdf` : (known?.file_url ?? null);
  // A PDF opens with the passage the answer used highlighted on its page.
  const highlighted = isPdf && source ? api.passagePdfPath(source, arxivId) : null;
  const filePath = highlighted ?? original;
  const webUrl = isWebLink(source?.url) ? source.url : isWebLink(known?.web_url) ? known.web_url : null;

  // An ArXiv paper's title, authors and abstract.
  useEffect(() => {
    let current = true;
    setAbstractOpen(false);
    if (!arxivId) {
      setPaper(null);
      return;
    }
    setPaper({ state: "loading" });
    api.arxivPaper(arxivId).then(
      (value) => current && setPaper({ state: "ready", value }),
      (error) => current && setPaper({ state: "failed", error: message(error) }),
    );
    return () => {
      current = false;
    };
  }, [arxivId, attempt]);

  // The original file, for the preview.
  useEffect(() => {
    let current = true;
    if (!filePath) {
      setPreview(null);
      return;
    }
    setPreview({ state: "loading" });
    files.blob(filePath).then(
      async (blob) => {
        const text = isPdf ? null : (await blob.text()).slice(0, MAX_TEXT_CHARS);
        if (current) setPreview({ state: "ready", value: { url: files.url(blob), text } });
      },
      (error) => current && setPreview({ state: "failed", error: message(error) }),
    );
    return () => {
      current = false;
    };
    // files is the same object for the panel's whole life.
  }, [filePath, isPdf, attempt]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  if (!source) return null;
  const page = source.page;
  const pdfUrl =
    preview?.state === "ready" && isPdf ? `${preview.value.url}${page ? `#page=${page}` : ""}` : null;
  const details = [kindOf(source, known, arxivId), page ? `Page ${page}` : null]
    .filter(Boolean)
    .join(" · ");
  const retry = () => setAttempt((value) => value + 1);

  return (
    <aside className="source-panel" aria-label="Sources of the answer">
      <div className="source-panel-header">
        <h2>Sources</h2>
        <button type="button" className="button secondary icon" aria-label="Close sources" onClick={onClose}>
          ✕
        </button>
      </div>

      <div className="source-tabs" role="tablist">
        {sources.map((item) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={item.id === source.id}
            className={`source-tab ${item.id === source.id ? "active" : ""}`}
            title={item.label}
            onClick={() => onSelect(item.id)}
          >
            {item.id}
          </button>
        ))}
      </div>

      <section className="source-body">
        <p className="source-kind caption">{details}</p>
        <h3 className="source-title">
          {paper?.state === "ready" ? paper.value.title : (known?.title ?? source.title)}
        </h3>

        {paper?.state === "ready" && (
          <div className="paper-meta">
            {paper.value.authors.length > 0 && (
              <p className="caption">
                {paper.value.authors.slice(0, SHOWN_AUTHORS).join(", ")}
                {paper.value.authors.length > SHOWN_AUTHORS ? " et al." : ""}
              </p>
            )}
            <p className="caption">
              arXiv:{paper.value.arxiv_id}
              {paper.value.published ? ` · ${paper.value.published}` : ""}
            </p>
            {paper.value.summary && (
              <>
                <p className={`paper-abstract ${abstractOpen ? "open" : ""}`}>{paper.value.summary}</p>
                <button type="button" className="link-button" onClick={() => setAbstractOpen(!abstractOpen)}>
                  {abstractOpen ? "Show less" : "Show the whole abstract"}
                </button>
              </>
            )}
          </div>
        )}
        {paper?.state === "loading" && <p className="caption">Loading the paper's details…</p>}
        {paper?.state === "failed" && <p className="caption">{paper.error}</p>}

        <div className="source-actions">
          {paper?.state === "ready" && (
            <a className="button" href={paper.value.abs_url} target="_blank" rel="noopener noreferrer">
              Open on arXiv
            </a>
          )}
          {pdfUrl && (
            <a className="button" href={pdfUrl} target="_blank" rel="noopener noreferrer">
              Open PDF{page ? ` at page ${page}` : ""}
            </a>
          )}
          {!arxivId && webUrl && (
            <a className="button" href={webUrl} target="_blank" rel="noopener noreferrer">
              Open page
            </a>
          )}
        </div>

        {/* With a PDF, the passage is shown highlighted in it, below. */}
        {!(highlighted && preview?.state !== "failed") && (
          <>
            <h4>Passage used in the answer</h4>
            {source.excerpt ? (
              <blockquote className="source-excerpt">{source.excerpt}</blockquote>
            ) : (
              <p className="caption">No passage was kept for this source.</p>
            )}
          </>
        )}

        {info.state === "failed" && (
          <p className="notice notice-warning">
            {info.error}{" "}
            <button type="button" className="link-button" onClick={retry}>
              Try again
            </button>
          </p>
        )}

        {filePath && (
          <>
            <h4>
              {highlighted
                ? `Passage used in the answer, highlighted on page ${page}`
                : isPdf
                  ? "Original"
                  : "Original file"}
            </h4>
            {preview?.state === "loading" && <p className="caption">Loading the preview…</p>}
            {preview?.state === "failed" && (
              <p className="notice notice-warning">
                {preview.error}{" "}
                <button type="button" className="link-button" onClick={retry}>
                  Try again
                </button>
              </p>
            )}
            {pdfUrl && (
              // A new key reloads the viewer, so it opens at the new page.
              <iframe key={pdfUrl} className="source-preview" src={pdfUrl} title={`Preview of ${source.title}`} />
            )}
            {preview?.state === "ready" && preview.value.text !== null && (
              <pre className="source-text">{preview.value.text}</pre>
            )}
          </>
        )}
        {!filePath && info.state === "ready" && !webUrl && (
          <p className="caption">There is no original to preview for this source.</p>
        )}
      </section>
    </aside>
  );
}
