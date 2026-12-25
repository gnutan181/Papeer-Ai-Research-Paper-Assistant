"use client";

// The user's documents, with the state of each background job.

import { useState } from "react";
import { api, canRetry, describeParts, isBusy, isTextReady, type Document, type Job, type Stage } from "@/lib/api";
import { FileIcon } from "./Icons";
import { Notices } from "./Notices";

const STAGES: Record<Stage, string> = {
  DOWNLOADING: "Downloading",
  PARSING: "Reading",
  DESCRIBING: "Describing figures",
  CHUNKING: "Splitting",
  EMBEDDING: "Embedding and checking",
  INDEXING: "Saving",
  FINALIZING: "Finishing",
};

function label({ status, current_stage, progress }: Job): string {
  switch (status) {
    case "PROCESSING": {
      const name = current_stage ? STAGES[current_stage] : "Starting";
      // Pages (or parts of a text without pages), stored and searchable in batches.
      return progress ? `${name} ${progress.done}/${progress.total}` : name;
    }
    case "COMPLETED":
      return "Ready";
    case "RETRYING":
      return "Trying again soon";
    case "FAILED":
    case "DEAD_LETTERED":
      return "Failed";
    case "CANCELLED":
      return "Cancelled";
    default:
      return "Queued";
  }
}

type Props = {
  documents: Document[] | null;
  onChanged: () => void;
  onViewChunks: (document: Document) => void;
};

export function DocumentList({ documents, onChanged, onViewChunks }: Props) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function act(action: () => Promise<unknown>) {
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : String(problem));
    } finally {
      setBusy(false);
      onChanged();
    }
  }

  if (documents === null) {
    return <p className="caption">Document list is temporarily unavailable.</p>;
  }
  if (!documents.length) return <p className="caption">No documents loaded yet.</p>;

  return (
    <>
      <ul className="doc-list">
        {documents.map((doc) => {
          const answerable = isBusy(doc) && isTextReady(doc);
          return (
          <li key={doc.document_id} className="doc-item">
            <div className="doc-row">
              <span className="doc-icon" aria-hidden>
                <FileIcon size={15} />
              </span>
              <span className="doc-title" title={doc.title}>
                {doc.title}
              </span>
              <span
                className={`status status-${answerable ? "completed" : doc.job.status.toLowerCase()}`}
              >
                {answerable ? "Ready" : label(doc.job)}
              </span>
            </div>
            {doc.job.error_message && <p className="caption">{doc.job.error_message}</p>}
            {doc.searchable_version !== null && doc.searchable_version !== doc.version && (
              <p className="caption">Questions still use the previous version.</p>
            )}
            {doc.job.parts && doc.job.parts.pages > 0 && (
              <p className="caption doc-parts">{describeParts(doc.job.parts)}</p>
            )}
            {isBusy(doc) && doc.searchable_version === doc.version && (
              <p className="caption">
                {answerable
                  ? "You can ask about it now. Tables and figures are still being added."
                  : "You can ask about it now. Answers use the pages saved so far; the rest is still being added."}
              </p>
            )}
            {doc.warnings.map((warning) => (
              <p key={warning} className="caption">
                {warning}
              </p>
            ))}
            <div className="doc-actions">
              {doc.searchable_version !== null && (
                <button
                  className="button secondary"
                  aria-label={`Show the chunks of ${doc.title}`}
                  title="See how this document was split for search, page by page"
                  onClick={() => onViewChunks(doc)}
                >
                  Chunks
                </button>
              )}
              {isBusy(doc) && (
                <button
                  className="button secondary"
                  disabled={busy}
                  onClick={() => void act(() => api.cancelJob(doc.job.job_id))}
                >
                  Cancel
                </button>
              )}
              {canRetry(doc) && (
                <button
                  className="button secondary"
                  disabled={busy}
                  onClick={() => void act(() => api.retryJob(doc.job.job_id))}
                >
                  Retry
                </button>
              )}
              {doc.source_type === "upload" && (
                <label className="button secondary replace">
                  Replace
                  <input
                    type="file"
                    accept=".pdf,.txt,.md,.markdown"
                    disabled={busy}
                    aria-label={`Replace ${doc.title}`}
                    onChange={(event) => {
                      const file = event.target.files?.[0];
                      event.target.value = "";
                      if (file) void act(() => api.replaceDocument(doc.document_id, file));
                    }}
                  />
                </label>
              )}
              <button
                className="button secondary"
                disabled={busy}
                aria-label={`Delete ${doc.title}`}
                onClick={() => void act(() => api.deleteDocument(doc.document_id))}
              >
                Delete
              </button>
            </div>
          </li>
          );
        })}
      </ul>
      {error && <Notices items={[{ level: "error", text: error }]} />}
    </>
  );
}
