"use client";

// The Loaded Documents list. Local documents are plain titles; cloud ones
// show where the worker is with them, and can be retried or deleted.

import { useState } from "react";
import type { Api, DocumentEntry, Notice, Status } from "@/lib/api";
import { Notices } from "./Notices";

const LABELS: Record<Status, string> = {
  PENDING_UPLOAD: "Waiting for upload",
  QUEUED: "Queued",
  PROCESSING: "Processing",
  READY: "Ready",
  FAILED: "Failed",
  CANCELLED: "Cancelled",
};

type Props = {
  api: Api;
  documents: DocumentEntry[] | null;
  onChanged: () => void;
  onError: (error: unknown) => boolean;
};

export function DocumentList({ api, documents, onChanged, onError }: Props) {
  const [busy, setBusy] = useState<string | null>(null);
  const [notices, setNotices] = useState<Notice[]>([]);

  async function act(id: string, action: () => Promise<unknown>) {
    setBusy(id);
    setNotices([]);
    try {
      await action();
    } catch (error) {
      if (!onError(error)) {
        setNotices([{ level: "error", text: error instanceof Error ? error.message : String(error) }]);
      }
    } finally {
      setBusy(null);
      onChanged();
    }
  }

  if (documents === null) {
    return <p className="caption">Document list is temporarily unavailable.</p>;
  }
  if (!documents.length) return <p className="caption">No documents loaded yet.</p>;
  if (!api.cloud) {
    return (
      <ul className="doc-list">
        {documents.map((doc) => (
          <li key={doc.id}>{doc.title}</li>
        ))}
      </ul>
    );
  }

  return (
    <>
      <ul className="doc-list cloud">
        {documents.map((doc) => (
          <li key={doc.id}>
            <div className="doc-row">
              <span className="doc-title" title={doc.title}>
                {doc.title}
              </span>
              {doc.status && (
                <span className={`status status-${doc.status.toLowerCase()}`}>
                  {LABELS[doc.status]}
                </span>
              )}
            </div>
            {doc.status === "FAILED" && doc.errorMessage && (
              <p className="caption">{doc.errorMessage}</p>
            )}
            {doc.warnings?.map((warning) => (
              <p key={warning} className="caption">
                {warning}
              </p>
            ))}
            <div className="doc-actions">
              {doc.status === "FAILED" && (
                <button
                  className="button secondary"
                  disabled={busy !== null}
                  onClick={() => void act(doc.id, () => api.retryDocument(doc.id))}
                >
                  {busy === doc.id ? "Retrying…" : "Retry"}
                </button>
              )}
              <button
                className="button secondary"
                disabled={busy !== null}
                aria-label={`Delete ${doc.title}`}
                onClick={() => void act(doc.id, () => api.deleteDocument(doc.id))}
              >
                Delete
              </button>
            </div>
          </li>
        ))}
      </ul>
      <Notices items={notices} />
    </>
  );
}
