"use client";

// The left panel: transcription toggle,
// Clear chat, Delete my documents, Upload Files, Web Pages, ArXiv Papers,
// and the Loaded Documents list (with status, retry and delete in the cloud).

import { useRef, useState } from "react";
import type { Api, AppConfig, DocumentEntry, Notice } from "@/lib/api";
import { DocumentList } from "./DocumentList";
import { Notices } from "./Notices";

type Props = {
  api: Api;
  config: AppConfig;
  documents: DocumentEntry[] | null;
  accuracyStt: boolean;
  onAccuracyChange: (value: boolean) => void;
  onClearChat: () => void;
  onDocumentsChanged: () => void;
  onDocumentsDeleted: () => void;
  /** True when it handled the error (an expired session). */
  onError: (error: unknown) => boolean;
};

const failed = (error: unknown): Notice[] => [
  { level: "error", text: error instanceof Error ? error.message : String(error) },
];

export function Sidebar(props: Props) {
  const { api, config } = props;
  const [busy, setBusy] = useState<string | null>(null);
  const [deleteNotices, setDeleteNotices] = useState<Notice[]>([]);
  const [fileNotices, setFileNotices] = useState<Notice[]>([]);
  const [urlNotices, setUrlNotices] = useState<Notice[]>([]);
  const [arxivNotices, setArxivNotices] = useState<Notice[]>([]);
  const [files, setFiles] = useState<File[]>([]);
  const [urlText, setUrlText] = useState("");
  const [arxivQuery, setArxivQuery] = useState("");
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const urlCount = urlText.split("\n").filter((line) => line.trim()).length;

  async function run(name: string, action: () => Promise<Notice[]>, show: (n: Notice[]) => void) {
    setBusy(name);
    try {
      show(await action());
    } catch (error) {
      if (!props.onError(error)) show(failed(error));
    } finally {
      setBusy(null);
      props.onDocumentsChanged();
    }
  }

  function chooseFiles(list: FileList | null) {
    const limit = config.max_file_size_mb * 1024 * 1024;
    const chosen = Array.from(list ?? []);
    const tooBig = chosen.filter((file) => file.size > limit);
    setFiles(chosen.filter((file) => file.size <= limit));
    setFileNotices(
      tooBig.map((file) => ({
        level: "error",
        text: `${file.name} is larger than ${config.max_file_size_mb} MB.`,
      })),
    );
  }

  return (
    <aside className="sidebar">
      <label className="toggle">
        <input
          type="checkbox"
          checked={props.accuracyStt}
          onChange={(event) => props.onAccuracyChange(event.target.checked)}
        />
        <span>Use accuracy-focused transcription</span>
      </label>
      <p className="caption">Uses Groq whisper-large-v3 instead of the faster turbo model.</p>

      <button className="button" onClick={props.onClearChat}>
        Clear chat
      </button>
      <button
        className="button secondary"
        disabled={busy !== null}
        onClick={async () => {
          setBusy("delete");
          try {
            const result = await api.deleteDocuments();
            setDeleteNotices([{ level: "success", text: result.message }]);
            props.onDocumentsDeleted();
          } catch (error) {
            if (!props.onError(error)) setDeleteNotices(failed(error));
          } finally {
            setBusy(null);
          }
        }}
      >
        {busy === "delete" ? "Deleting…" : "Delete my documents"}
      </button>
      <Notices items={deleteNotices} />

      <hr />
      <h2>📄 Documents</h2>
      <p className="caption">
        {api.cloud
          ? "Your documents are private to your account and kept until you delete them."
          : "Anonymous uploads are automatically deleted after 24 hours."}
      </p>

      <h3>Upload Files</h3>
      <label
        className={`dropzone ${dragging ? "dragging" : ""}`}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          chooseFiles(event.dataTransfer.files);
        }}
      >
        <input
          ref={fileInput}
          type="file"
          multiple
          accept=".pdf,.txt,.md,.markdown"
          onChange={(event) => chooseFiles(event.target.files)}
          aria-label="PDF, TXT, or Markdown"
        />
        <span className="dropzone-icon" aria-hidden>
          ⬆
        </span>
        <span className="dropzone-title">Choose files</span>
        <span className="caption">or drag and drop here</span>
        <span className="caption">PDF, TXT, Markdown · up to {config.max_file_size_mb} MB each</span>
      </label>
      {files.length > 0 && (
        <ul className="file-chips">
          {files.map((file) => (
            <li key={file.name + file.size}>
              <span className="chip-name">📄 {file.name}</span>
              <span className="chip-size">{(file.size / 1024 / 1024).toFixed(1)} MB</span>
              <button
                type="button"
                className="chip-remove"
                aria-label={`Remove ${file.name}`}
                onClick={() => setFiles((list) => list.filter((item) => item !== file))}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      )}
      <button
        className="button"
        disabled={busy !== null}
        onClick={() => {
          if (!files.length) {
            setFileNotices([{ level: "warning", text: "No files selected." }]);
            return;
          }
          void run("files", async () => (await api.uploadFiles(files)).notices, (notices) => {
            setFileNotices(notices);
            setFiles([]);
            if (fileInput.current) fileInput.current.value = "";
          });
        }}
      >
        {busy === "files" ? (api.cloud ? "Uploading files…" : "Processing files…") : "Add Files"}
      </button>
      {busy === "files" && !api.cloud && (
        <p className="caption">Large PDFs can take a few minutes to parse. You can keep chatting meanwhile.</p>
      )}
      <Notices items={fileNotices} />

      <h3>Web Pages</h3>
      <div className="url-box">
        <span className="url-icon" aria-hidden>
          🔗
        </span>
        <textarea
          rows={3}
          value={urlText}
          onChange={(event) => setUrlText(event.target.value)}
          placeholder={"https://example.com/paper\nhttps://another.org/article"}
          aria-label="URLs (one per line)"
        />
      </div>
      <p className="caption">
        One URL per line · up to {config.max_urls_per_request} at a time
        {urlCount > 0 && (
          <span className={urlCount > config.max_urls_per_request ? "over-limit" : ""}>
            {" "}
            · {urlCount} entered
          </span>
        )}
      </p>
      <button
        className="button"
        disabled={busy !== null}
        onClick={() =>
          void run("urls", async () => (await api.loadUrls(urlText)).notices, setUrlNotices)
        }
      >
        {busy === "urls" ? "Loading web pages…" : "Load URLs"}
      </button>
      <Notices items={urlNotices} />

      <h3>ArXiv Papers</h3>
      <input
        type="text"
        value={arxivQuery}
        onChange={(event) => setArxivQuery(event.target.value)}
        placeholder="1706.03762 or Attention Is All You Need"
        aria-label="Paper title or ArXiv ID"
      />
      <button
        className="button"
        disabled={busy !== null}
        onClick={() =>
          void run(
            "arxiv",
            async () => (await api.loadArxiv(arxivQuery)).notices,
            setArxivNotices,
          )
        }
      >
        {busy === "arxiv" ? "Loading from ArXiv…" : "Load ArXiv Paper"}
      </button>
      <Notices items={arxivNotices} />

      <hr />
      <h3>Loaded Documents</h3>
      <DocumentList
        api={api}
        documents={props.documents}
        onChanged={props.onDocumentsChanged}
        onError={props.onError}
      />
    </aside>
  );
}
