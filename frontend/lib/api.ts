// Thin client for the Python API (backend/api.py).
// Every call goes to /api/* on this same origin; next.config.mjs forwards it.

export type Level = "success" | "info" | "warning" | "error";
export type Notice = { level: Level; text: string };
export type Role = "user" | "assistant";
export type ChatMessage = { role: Role; content: string; sideNote?: boolean };

export type AppConfig = {
  supabase_url: string;
  supabase_publishable_key: string;
  enable_audio_input: boolean;
  max_file_size_mb: number;
  max_audio_size_mb: number;
  max_urls_per_request: number;
};

export type Status = "QUEUED" | "PROCESSING" | "READY" | "FAILED";

export type Document = {
  id: string;
  title: string;
  source_type: "upload" | "url" | "arxiv";
  status: Status;
  error_message: string | null;
  warnings: string[];
};

type Added = { document: Document; created: boolean };

export const isBusy = (doc: Document) => doc.status === "QUEUED" || doc.status === "PROCESSING";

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
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

function postJson<T>(path: string, body: unknown): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

function addedNotice({ document, created }: Added, name = document.title): Notice {
  if (created) return { level: "success", text: `Added ${name}. Processing in the background.` };
  if (document.status === "FAILED") {
    return { level: "warning", text: `${name} was added before and failed. Use Retry in the list.` };
  }
  return { level: "info", text: `${name} is already in your documents.` };
}

export const api = {
  config: () => request<AppConfig>("/api/config"),

  documents: () => request<Document[]>("/api/documents"),

  /** Uploads the files one by one. A worker then processes them, and the
   *  document list shows its progress. */
  async uploadFiles(files: File[]): Promise<Notice[]> {
    const notices: Notice[] = [];
    for (const file of files) {
      const form = new FormData();
      form.append("file", file);
      try {
        const added = await request<Added>("/api/documents/files", { method: "POST", body: form });
        notices.push(addedNotice(added, file.name));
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

  retryDocument: (id: string) =>
    request<Document>(`/api/documents/${encodeURIComponent(id)}/retry`, { method: "POST" }),

  deleteDocument: (id: string) =>
    request<void>(`/api/documents/${encodeURIComponent(id)}`, { method: "DELETE" }),

  deleteDocuments: () => request<{ deleted: number }>("/api/documents", { method: "DELETE" }),

  chat: (message: string, history: ChatMessage[]) =>
    postJson<{ answer: string; error: boolean }>("/api/chat", {
      message,
      // Side-channel (/btw) exchanges never enter the grounded conversation.
      history: history
        .filter((item) => !item.sideNote)
        .map(({ role, content }) => ({ role, content })),
    }),

  /** Streams the /btw answer, calling onText with the text received so far. */
  async btw(query: string, onText: (text: string) => void): Promise<string> {
    const response = await send("/api/btw", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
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
