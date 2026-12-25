// Thin client for the Python API (backend/api.py).
// Every call goes to /api/* on this same origin; next.config.mjs forwards it.

export type Level = "success" | "info" | "warning" | "error";
export type Notice = { level: Level; text: string };
export type Role = "user" | "assistant";
export type ChatMessage = {
  role: Role;
  content: string;
  sideNote?: boolean;
  /** Where a grounded answer came from: one entry per [S1], [S2], ... */
  sources?: Source[];
};

/** One numbered source of an answer, as the API returns it. */
export type Source = {
  id: string;
  label: string;
  title: string;
  page: number | null;
  /** "pdf", "txt", "md", "web" as indexed; the document says upload or ArXiv. */
  source_type: string | null;
  url: string | null;
  /** "<document id>:<version>" of one of the user's documents. */
  document_id: string | null;
  arxiv_id: string | null;
  excerpt: string;
  /** What was cited: text, a table, a chart or an image. */
  content_type?: ChunkType | null;
  /** Where it sits on its page: [left, top, right, bottom] in PDF points. */
  box?: number[] | null;
  /** The boxes of its blocks, highlighted in the PDF beside the answer. */
  boxes?: number[][] | null;
};

/** What the API knows about the document behind a source. */
export type SourceDocument = {
  document_id: string;
  version: number;
  title: string;
  source_type: "upload" | "url" | "arxiv";
  media_type: string | null;
  file_url: string | null;
  web_url: string | null;
  arxiv_id: string | null;
};

export type ChunkType = "text" | "table" | "chart" | "image";

/** One piece a document was split into for search, and where it came from. */
export type Chunk = {
  index: number | null;
  page: number | null;
  text: string;
  type?: ChunkType;
  /** [left, top, right, bottom] in PDF points: the region it covers. */
  box?: number[] | null;
  /** The heading it is under. */
  section?: string | null;
};

export type DocumentChunks = {
  document_id: string;
  version: number;
  title: string;
  chunks: Chunk[];
};

export type ArxivPaper = {
  arxiv_id: string;
  title: string;
  authors: string[];
  summary: string;
  published: string | null;
  abs_url: string;
  pdf_url: string;
};

export type AppConfig = {
  supabase_url: string;
  supabase_publishable_key: string;
  enable_audio_input: boolean;
  max_file_size_mb: number;
  max_audio_size_mb: number;
  max_urls_per_request: number;
};

export type Status =
  | "PENDING"
  | "QUEUED"
  | "PROCESSING"
  | "RETRYING"
  | "COMPLETED"
  | "FAILED"
  | "CANCELLED"
  | "DEAD_LETTERED";
export type Stage =
  | "DOWNLOADING"
  | "PARSING"
  | "DESCRIBING"
  | "CHUNKING"
  | "EMBEDDING"
  | "INDEXING"
  | "FINALIZING";

export type Job = {
  job_id: string;
  status: Status;
  current_stage: Stage | null;
  /** Real units of the current stage, when it has any. */
  progress: { done: number; total: number } | null;
  /** What is ready, and what each page still waits for. */
  parts?: Parts | null;
  error_message: string | null;
};

/** Kinds of work a page may still wait for: "text", "scan" (OCR),
 *  "tables", and one "figure" per chart or image. */
export type Parts = {
  pages: number;
  text_ready: number;
  ready: Partial<Record<"table" | "chart" | "image", number>>;
  waiting: Record<string, string[]>;
};

const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? "" : "s"}`;

/** "Text ready · 2 tables · 3 figures still processing", for the list. */
export function describeParts(parts: Parts): string {
  const kinds = Object.values(parts.waiting).flat();
  const count = (kind: string) => kinds.filter((value) => value === kind).length;
  const said = [
    parts.text_ready >= parts.pages
      ? "Text ready"
      : `Text ${parts.text_ready}/${parts.pages} pages`,
  ];
  const tables = parts.ready.table ?? 0;
  const figures = (parts.ready.chart ?? 0) + (parts.ready.image ?? 0);
  if (tables) said.push(plural(tables, "table"));
  if (figures) said.push(plural(figures, "figure"));
  if (count("figure")) said.push(`${plural(count("figure"), "figure")} still processing`);
  if (count("scan")) said.push(`${plural(count("scan"), "scanned page")} still processing`);
  if (count("tables")) said.push("looking for tables");
  return said.join(" · ");
}

/** Questions can use all of the document's text; tables and figures may follow. */
export function isTextReady(doc: Document): boolean {
  const parts = doc.job.parts;
  return (
    doc.searchable_version === doc.version &&
    !!parts && parts.pages > 0 && parts.text_ready >= parts.pages
  );
}

/** What one page still waits for, or null when it is complete. */
export function pageWaiting(kinds: string[] | undefined): string | null {
  if (!kinds?.length) return null;
  const figures = kinds.filter((kind) => kind === "figure").length;
  const said = [];
  if (kinds.includes("scan")) said.push("scanned page being read");
  else if (kinds.includes("text")) said.push("text being added");
  if (kinds.includes("tables")) said.push("tables being read");
  if (figures) said.push(`${plural(figures, "figure")} still processing`);
  return said.join(", ");
}

export type Document = {
  document_id: string;
  title: string;
  source_type: "upload" | "url" | "arxiv";
  version: number;
  searchable_version: number | null;
  warnings: string[];
  job: Job;
};

type Added = { title: string; status: Status; created: boolean };

export const isBusy = ({ job }: Document) =>
  ["PENDING", "QUEUED", "PROCESSING", "RETRYING"].includes(job.status);
export const canRetry = ({ job }: Document) =>
  ["FAILED", "CANCELLED", "DEAD_LETTERED"].includes(job.status);

const UNAVAILABLE = "Papeer is temporarily unavailable. Please try again later.";

type Session = {
  /** The current access token, refreshed when needed. */
  token: () => Promise<string | null>;
  /** Called when the API no longer accepts the token. */
  expired: () => void;
};
let session: Session | null = null;

export function setSession(value: Session): void {
  session = value;
}

async function send(path: string, init: RequestInit = {}): Promise<Response> {
  const token = await session?.token();
  const response = await fetch(path, {
    ...init,
    headers: {
      ...(init.headers as Record<string, string>),
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
  });
  if (response.status === 401) session?.expired();
  return response;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await send(path, init);
  if (!response.ok) {
    let detail = UNAVAILABLE;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      // Non-JSON error body: keep the generic message.
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

function postJson<T>(path: string, body: unknown): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

function addedNotice({ title, status, created }: Added, name = title): Notice {
  if (created) return { level: "success", text: `Added ${name}. Processing in the background.` };
  if (["FAILED", "CANCELLED", "DEAD_LETTERED"].includes(status)) {
    return { level: "warning", text: `${name} was added before. Use Retry in the list.` };
  }
  return { level: "info", text: `${name} is already in your documents.` };
}

/** Uploads one file. The key makes a repeated request return the same job, so
 *  trying again after a lost connection is safe. */
async function uploadFile(path: string, file: File): Promise<Added> {
  const headers = { "Idempotency-Key": crypto.randomUUID() };
  const attempt = () => {
    const form = new FormData();
    form.append("file", file);
    return request<Added>(path, { method: "POST", body: form, headers });
  };
  try {
    return await attempt();
  } catch (error) {
    if (!(error instanceof TypeError)) throw error; // the server answered
    return attempt();
  }
}

export const api = {
  config: () => request<AppConfig>("/api/config"),

  documents: () => request<Document[]>("/api/documents"),

  /** The chunks questions search, for the version questions use. */
  documentChunks: (id: string) =>
    request<DocumentChunks>(`/api/documents/${encodeURIComponent(id)}/chunks`),

  /** Uploads the files one by one. A worker then processes them, and the
   *  document list shows its progress. */
  async uploadFiles(files: File[]): Promise<Notice[]> {
    const notices: Notice[] = [];
    for (const file of files) {
      try {
        notices.push(addedNotice(await uploadFile("/api/documents", file), file.name));
      } catch (error) {
        const reason = error instanceof Error ? error.message : String(error);
        notices.push({ level: "error", text: `${file.name}: ${reason}` });
      }
    }
    return notices;
  },

  loadUrls: async (text: string): Promise<Notice[]> =>
    (await postJson<Added[]>("/api/documents/urls", { text })).map((item) => addedNotice(item)),

  loadArxiv: async (query: string): Promise<Notice[]> => [
    addedNotice(await postJson<Added>("/api/documents/arxiv", { query })),
  ],

  replaceDocument: (id: string, file: File) =>
    uploadFile(`/api/documents/${encodeURIComponent(id)}/versions`, file),

  cancelJob: (id: string) =>
    request<Job>(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" }),

  retryJob: (id: string) =>
    request<Job>(`/api/jobs/${encodeURIComponent(id)}/retry`, { method: "POST" }),

  deleteDocument: (id: string) =>
    request<{ deleted: number }>(`/api/documents/${encodeURIComponent(id)}`, { method: "DELETE" }),

  deleteDocuments: () => request<{ deleted: number }>("/api/documents", { method: "DELETE" }),

  chat: (message: string, history: ChatMessage[], conversationId: string) =>
    postJson<{ answer: string; error: boolean; sources?: Source[] }>("/api/chat", {
      message,
      // Side-channel (/btw) exchanges never enter the grounded conversation.
      history: history
        .filter((item) => !item.sideNote)
        .map(({ role, content }) => ({ role, content })),
      conversation_id: conversationId,
    }),

  /** The document behind a source; its id is "<document id>:<version>". */
  sourceDocument(documentId: string): Promise<SourceDocument> {
    const split = documentId.lastIndexOf(":");
    const id = documentId.slice(0, split);
    const version = documentId.slice(split + 1);
    if (split < 1 || !/^\d+$/.test(version)) {
      return Promise.reject(new Error("This source has no document to show."));
    }
    return request<SourceDocument>(
      `/api/documents/${encodeURIComponent(id)}/versions/${version}/source`,
    );
  },

  /** An uploaded PDF with every chunk highlighted and numbered as in the
   *  chunk list; the document id is "<document id>:<version>". */
  chunkMapPath(documentId: string): string | null {
    const split = documentId.lastIndexOf(":");
    const version = documentId.slice(split + 1);
    if (split < 1 || !/^\d+$/.test(version)) return null;
    return `/api/documents/${encodeURIComponent(documentId.slice(0, split))}/versions/${version}/highlighted`;
  },

  /** The PDF behind a source, with the passage the answer used highlighted:
   *  by its boxes when they are known, else by its words. */
  passagePdfPath(source: Source, arxivId: string | null): string | null {
    if (!source.page) return null;
    const query = new URLSearchParams({ page: String(source.page) });
    const boxes = source.boxes ?? (source.box ? [source.box] : null);
    if (boxes?.length) query.set("boxes", boxes.map((box) => box.map((v) => v.toFixed(1)).join(",")).join(";"));
    else if (source.excerpt) query.set("quote", source.excerpt.slice(0, 1600));
    if (arxivId) {
      query.delete("boxes");
      if (source.excerpt) query.set("quote", source.excerpt.slice(0, 1600));
      return `/api/arxiv/${encodeURIComponent(arxivId)}/pdf?${query}`;
    }
    const base = source.document_id ? api.chunkMapPath(source.document_id) : null;
    return base ? `${base}?${query}` : null;
  },

  arxivPaper: (arxivId: string) =>
    request<ArxivPaper>(`/api/arxiv/${encodeURIComponent(arxivId)}`),

  /** A file the API serves for the signed-in user (an upload or ArXiv PDF).
   *  Fetched with the access token, so it can be shown from a blob: URL. */
  async file(path: string): Promise<Blob> {
    if (!path.startsWith("/api/")) throw new Error("This file cannot be shown.");
    const response = await send(path);
    if (!response.ok) {
      let detail = "The original could not be loaded. Please try again.";
      try {
        const body = await response.json();
        if (typeof body?.detail === "string") detail = body.detail;
      } catch {
        // Keep the generic message.
      }
      throw new Error(detail);
    }
    return response.blob();
  },

  /** Streams the /btw answer, calling onText with the text received so far. */
  async btw(
    query: string,
    conversationId: string,
    onText: (text: string) => void,
  ): Promise<string> {
    const response = await send("/api/btw", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, conversation_id: conversationId }),
    });
    if (!response.ok || !response.body) throw new Error(UNAVAILABLE);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let text = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      text += decoder.decode(value, { stream: true });
      onText(text);
    }
    return text + decoder.decode();
  },

  transcribe(audio: Blob, accuracy: boolean) {
    const form = new FormData();
    form.append("audio", audio, "recording.webm");
    form.append("accuracy", String(accuracy));
    return request<{ text: string }>("/api/transcribe", { method: "POST", body: form });
  },
};
