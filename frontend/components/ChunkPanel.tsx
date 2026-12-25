"use client";

// The side panel that shows how a document was split for search: every chunk
// a question can find, grouped by the page it came from, with its type (text,
// table, chart or image), what each page still waits for, a search box and,
// for PDFs, links that open the PDF with every chunk highlighted and numbered.

import { Fragment, useEffect, useMemo, useState } from "react";
import { api, describeParts, pageWaiting, type Chunk, type DocumentChunks, type Parts } from "@/lib/api";
import { CloseIcon, SearchIcon } from "./Icons";

type Props = { documentId: string; title: string; parts: Parts | null; onClose: () => void };

const KIND_NAMES = { table: "Table", chart: "Chart", image: "Image" } as const;

type Loaded<T> = { state: "loading" } | { state: "ready"; value: T } | { state: "failed"; error: string };

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));

/** The text with every match of the query marked. */
function Highlighted({ text, query }: { text: string; query: string }) {
  if (!query) return <>{text}</>;
  const pattern = new RegExp(`(${query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})`, "gi");
  return (
    <>
      {text.split(pattern).map((part, index) =>
        index % 2 ? <mark key={index}>{part}</mark> : <Fragment key={index}>{part}</Fragment>,
      )}
    </>
  );
}

/** The PDF as a blob: URL, so a chunk can open it at its page: an upload with
 *  its chunks highlighted and numbered, or an ArXiv paper as it is. */
function useOriginalPdf(chunks: DocumentChunks | null): string | null {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    let current = true;
    let made: string | null = null;
    setUrl(null);
    if (!chunks || !chunks.chunks.some((chunk) => chunk.page)) return;
    api
      .sourceDocument(`${chunks.document_id}:${chunks.version}`)
      .then((info) => {
        const map = api.chunkMapPath(`${chunks.document_id}:${chunks.version}`);
        const path = info.arxiv_id ? `/api/arxiv/${info.arxiv_id}/pdf` : info.file_url && map;
        const isPdf = Boolean(info.arxiv_id) || info.media_type === "application/pdf";
        return path && isPdf ? api.file(path) : null;
      })
      .then((blob) => {
        if (blob && current) setUrl((made = URL.createObjectURL(blob)));
      })
      .catch(() => undefined); // the chunks are still shown, without the link
    return () => {
      current = false;
      if (made) URL.revokeObjectURL(made);
    };
  }, [chunks]);
  return url;
}

export function ChunkPanel({ documentId, title, parts, onClose }: Props) {
  const [loaded, setLoaded] = useState<Loaded<DocumentChunks>>({ state: "loading" });
  const [query, setQuery] = useState("");
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let current = true;
    setLoaded({ state: "loading" });
    setQuery("");
    api.documentChunks(documentId).then(
      (value) => current && setLoaded({ state: "ready", value }),
      (error) => current && setLoaded({ state: "failed", error: message(error) }),
    );
    return () => {
      current = false;
    };
  }, [documentId, attempt]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const data = loaded.state === "ready" ? loaded.value : null;
  const pdfUrl = useOriginalPdf(data);
  const needle = query.trim();

  const shown = useMemo(() => {
    const all = data?.chunks ?? [];
    const lower = needle.toLowerCase();
    return lower ? all.filter((chunk) => chunk.text.toLowerCase().includes(lower)) : all;
  }, [data, needle]);

  // Consecutive chunks of the same page share one heading.
  const groups = useMemo(() => {
    const result: { page: number | null; chunks: Chunk[] }[] = [];
    for (const chunk of shown) {
      const last = result[result.length - 1];
      if (last && last.page === chunk.page) last.chunks.push(chunk);
      else result.push({ page: chunk.page, chunks: [chunk] });
    }
    return result;
  }, [shown]);

  const pages = new Set(data?.chunks.map((chunk) => chunk.page).filter(Boolean)).size;
  // Pages still waiting for work that has no chunk to show yet.
  const shownPages = new Set(groups.map((group) => String(group.page)));
  const elsewhere = Object.entries(parts?.waiting ?? {}).filter(([page]) => !shownPages.has(page));

  return (
    <aside className="source-panel chunk-panel" aria-label={`Chunks of ${title}`}>
      <div className="source-panel-header">
        <h2>Chunks</h2>
        <button type="button" className="button secondary icon" aria-label="Close chunks" onClick={onClose}>
          <CloseIcon size={16} />
        </button>
      </div>

      <section className="source-body">
        <h3 className="source-title">{data?.title ?? title}</h3>
        {data && (
          <p className="caption">
            {data.chunks.length} chunks{pages ? ` from ${pages} pages` : ""} · version {data.version}. These are
            the exact pieces the assistant searches when you ask a question.
          </p>
        )}
        {parts && parts.pages > 0 && <p className="caption doc-parts">{describeParts(parts)}</p>}
        {!needle && elsewhere.length > 0 && (
          <ul className="caption chunk-waiting-list">
            {elsewhere.map(([page, kinds]) => (
              <li key={page}>
                Page {page}: {pageWaiting(kinds)}
              </li>
            ))}
          </ul>
        )}

        {data && data.chunks.length > 0 && (
          <label className="chunk-search">
            <SearchIcon size={15} />
            <input
              type="search"
              value={query}
              placeholder="Search in the chunks"
              aria-label="Search in the chunks"
              onChange={(event) => setQuery(event.target.value)}
            />
          </label>
        )}
        {needle && data && (
          <p className="caption">
            {shown.length} of {data.chunks.length} chunks contain “{needle}”.
          </p>
        )}

        {loaded.state === "loading" && <p className="caption">Loading the chunks…</p>}
        {loaded.state === "failed" && (
          <p className="notice notice-warning">
            {loaded.error}{" "}
            <button type="button" className="link-button" onClick={() => setAttempt((value) => value + 1)}>
              Try again
            </button>
          </p>
        )}
        {data && data.chunks.length === 0 && <p className="caption">This document has no stored chunks.</p>}

        <div className="chunk-list">
          {groups.map((group, position) => (
            <section key={`${group.page}-${position}`} className="chunk-group">
              <div className="chunk-page">
                <span>
                  {group.page ? `Page ${group.page}` : "Text"}
                  {group.page && pageWaiting(parts?.waiting[String(group.page)]) && (
                    <span className="chunk-waiting"> · {pageWaiting(parts?.waiting[String(group.page)])}</span>
                  )}
                </span>
                {pdfUrl && group.page && (
                  <a
                    className="link-button"
                    href={`${pdfUrl}#page=${group.page}`}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    Open page {group.page}
                  </a>
                )}
              </div>
              {group.chunks.map((chunk) => {
                const kind = chunk.type && chunk.type !== "text" ? chunk.type : null;
                const index = chunk.index ?? 0;
                return (
                  <article
                    key={chunk.index ?? chunk.text.slice(0, 40)}
                    className={`chunk-card ${kind ? `chunk-${kind}` : ""}`}
                  >
                    <div className="chunk-meta">
                      <span className="chunk-id">#{index + 1}</span>
                      {kind && <span className="chunk-kind">{KIND_NAMES[kind]}</span>}
                      {chunk.section && <span className="chunk-section">{chunk.section}</span>}
                    </div>
                    <p className="chunk-text">
                      <Highlighted text={chunk.text} query={needle} />
                    </p>
                    {pdfUrl && chunk.page && (
                      <a
                        className="link-button"
                        href={`${pdfUrl}#page=${chunk.page}`}
                        target="_blank"
                        rel="noopener noreferrer"
                        title={`Opens the PDF at page ${chunk.page}, where this chunk is highlighted as #${index + 1}`}
                      >
                        Show in PDF
                      </a>
                    )}
                  </article>
                );
              })}
            </section>
          ))}
        </div>
      </section>
    </aside>
  );
}
