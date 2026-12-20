"use client";

// The user's documents, with the state of each background job.

import { useState } from "react";
import { api, type Document, type Status } from "@/lib/api";
import { Notices } from "./Notices";

const LABELS: Record<Status, string> = {
  QUEUED: "Queued",
  PROCESSING: "Processing",
  READY: "Ready",
  FAILED: "Failed",
};

type Props = { documents: Document[] | null; onChanged: () => void };

export function DocumentList({ documents, onChanged }: Props) {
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
        {documents.map((doc) => (
          <li key={doc.id}>
            <div className="doc-row">
              <span className="doc-title" title={doc.title}>
                {doc.title}
              </span>
              <span className={`status status-${doc.status.toLowerCase()}`}>
                {LABELS[doc.status]}
              </span>
            </div>
            {doc.status === "FAILED" && doc.error_message && (
              <p className="caption">{doc.error_message}</p>
            )}
            {doc.warnings.map((warning) => (
              <p key={warning} className="caption">
                {warning}
              </p>
            ))}
            <div className="doc-actions">
              {doc.status === "FAILED" && (
                <button
                  className="button secondary"
                  disabled={busy}
                  onClick={() => void act(() => api.retryDocument(doc.id))}
                >
                  Retry
                </button>
              )}
              <button
                className="button secondary"
                disabled={busy}
                aria-label={`Delete ${doc.title}`}
                onClick={() => void act(() => api.deleteDocument(doc.id))}
              >
                Delete
              </button>
            </div>
          </li>
        ))}
      </ul>
      {error && <Notices items={[{ level: "error", text: error }]} />}
    </>
  );
}
