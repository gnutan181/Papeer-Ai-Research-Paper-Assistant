"use client";

// The left panel (a drawer on small screens): add sources (Files, Web Pages,
// ArXiv Papers), the document list with the progress of each background job,
// and settings (transcription, Clear chat, Delete my documents).

import { useRef, useState } from "react";
import { api, type AppConfig, type Document, type Notice } from "@/lib/api";
import { DocumentList } from "./DocumentList";
import { CloseIcon, FileIcon, LinkIcon, ResetIcon, SearchIcon, TrashIcon, UploadIcon } from "./Icons";
import { Notices } from "./Notices";

type Props = {
  config: AppConfig;
  documents: Document[] | null;
  accuracyStt: boolean;
  onAccuracyChange: (value: boolean) => void;
  onClose: () => void;
  onClearChat: () => void;
  onDocumentsChanged: () => void;
  onViewChunks: (document: Document) => void;
  onDocumentsDeleted: () => void;
};

type SourceTab = "files" | "urls" | "arxiv";
const TABS: { value: SourceTab; label: string; icon: typeof FileIcon }[] = [
  { value: "files", label: "Files", icon: UploadIcon },
  { value: "urls", label: "Web", icon: LinkIcon },
  { value: "arxiv", label: "ArXiv", icon: SearchIcon },
];

const failed = (error: unknown): Notice[] => [
  { level: "error", text: error instanceof Error ? error.message : String(error) },
];

export function Sidebar(props: Props) {
  const { config } = props;
  const [busy, setBusy] = useState<string | null>(null);
  const [deleteNotices, setDeleteNotices] = useState<Notice[]>([]);
  const [fileNotices, setFileNotices] = useState<Notice[]>([]);
  const [urlNotices, setUrlNotices] = useState<Notice[]>([]);
  const [arxivNotices, setArxivNotices] = useState<Notice[]>([]);
  const [files, setFiles] = useState<File[]>([]);
  const [urlText, setUrlText] = useState("");
  const [arxivQuery, setArxivQuery] = useState("");
  const [dragging, setDragging] = useState(false);
  const [tab, setTab] = useState<SourceTab>("files");
  const fileInput = useRef<HTMLInputElement>(null);
  const urlCount = urlText.split("\n").filter((line) => line.trim()).length;

  async function run(name: string, action: () => Promise<Notice[]>, show: (n: Notice[]) => void) {
    setBusy(name);
    try {
      show(await action());
    } catch (error) {
      show(failed(error));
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
    <aside className="sidebar" aria-label="Documents and settings">
      <div className="sidebar-header">
        <div>
          <h2>Library</h2>
          <p className="caption">Private to your account and kept until you delete them.</p>
        </div>
        <button
          type="button"
          className="icon-button sidebar-close"
          onClick={props.onClose}
          aria-label="Close the menu"
        >
          <CloseIcon />
        </button>
      </div>

      <section className="card">
        <h3>Add sources</h3>
        <div className="tabs" role="tablist" aria-label="Source type">
          {TABS.map(({ value, label, icon: Icon }) => (
            <button
              key={value}
              type="button"
              role="tab"
              aria-selected={tab === value}
              className={tab === value ? "active" : ""}
              onClick={() => setTab(value)}
            >
              <Icon size={15} />
              {label}
            </button>
          ))}
        </div>

        <div className="tab-panel" role="tabpanel" hidden={tab !== "files"}>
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
              <UploadIcon size={20} />
            </span>
            <span className="dropzone-title">Choose files</span>
            <span className="caption">or drag and drop here</span>
            <span className="caption">PDF, TXT, Markdown · up to {config.max_file_size_mb} MB each</span>
          </label>
          {files.length > 0 && (
            <ul className="file-chips">
              {files.map((file) => (
                <li key={file.name + file.size}>
                  <FileIcon size={14} />
                  <span className="chip-name">{file.name}</span>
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
            className="button primary block"
            disabled={busy !== null}
            onClick={() => {
              if (!files.length) {
                setFileNotices([{ level: "warning", text: "No files selected." }]);
                return;
              }
              void run("files", () => api.uploadFiles(files), (notices) => {
                setFileNotices(notices);
                setFiles([]);
                if (fileInput.current) fileInput.current.value = "";
              });
            }}
          >
            {busy === "files" ? "Uploading files…" : "Add Files"}
          </button>
          <p className="caption">
            Large PDFs take a few minutes to process. You can keep chatting meanwhile.
          </p>
          <Notices items={fileNotices} />
        </div>

        <div className="tab-panel" role="tabpanel" hidden={tab !== "urls"}>
          <div className="field url-box">
            <span className="field-icon" aria-hidden>
              <LinkIcon size={16} />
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
            className="button primary block"
            disabled={busy !== null}
            onClick={() => void run("urls", () => api.loadUrls(urlText), setUrlNotices)}
          >
            {busy === "urls" ? "Adding web pages…" : "Load URLs"}
          </button>
          <Notices items={urlNotices} />
        </div>

        <div className="tab-panel" role="tabpanel" hidden={tab !== "arxiv"}>
          <div className="field">
            <span className="field-icon" aria-hidden>
              <SearchIcon size={16} />
            </span>
            <input
              type="text"
              value={arxivQuery}
              onChange={(event) => setArxivQuery(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && busy === null && arxivQuery.trim()) {
                  void run("arxiv", () => api.loadArxiv(arxivQuery), setArxivNotices);
                }
              }}
              placeholder="1706.03762 or Attention Is All You Need"
              aria-label="Paper title or ArXiv ID"
            />
          </div>
          <p className="caption">Search by title or paste an ArXiv ID.</p>
          <button
            className="button primary block"
            disabled={busy !== null}
            onClick={() => void run("arxiv", () => api.loadArxiv(arxivQuery), setArxivNotices)}
          >
            {busy === "arxiv" ? "Adding paper…" : "Load ArXiv Paper"}
          </button>
          <Notices items={arxivNotices} />
        </div>
      </section>

      <section className="card">
        <h3>Your documents</h3>
        <DocumentList
          documents={props.documents}
          onChanged={props.onDocumentsChanged}
          onViewChunks={props.onViewChunks}
        />
      </section>

      <section className="card">
        <h3>Settings</h3>
        <label className="switch">
          <input
            type="checkbox"
            checked={props.accuracyStt}
            onChange={(event) => props.onAccuracyChange(event.target.checked)}
          />
          <span className="switch-track" aria-hidden />
          <span className="switch-text">
            Accuracy-focused transcription
            <span className="caption">Uses Groq whisper-large-v3 instead of the faster turbo model.</span>
          </span>
        </label>
        <div className="settings-actions">
          <button className="button" onClick={props.onClearChat}>
            <ResetIcon size={16} /> Clear chat
          </button>
          <button
            className="button danger"
            disabled={busy !== null}
            onClick={async () => {
              setBusy("delete");
              try {
                const result = await api.deleteDocuments();
                setDeleteNotices([{ level: "success", text: `Documents deleted: ${result.deleted}.` }]);
                props.onDocumentsDeleted();
              } catch (error) {
                setDeleteNotices(failed(error));
              } finally {
                setBusy(null);
              }
            }}
          >
            <TrashIcon size={16} /> {busy === "delete" ? "Deleting…" : "Delete my documents"}
          </button>
        </div>
        <Notices items={deleteNotices} />
      </section>
    </aside>
  );
}
