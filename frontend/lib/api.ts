// Thin client for the Python API. Every call goes to /api/* on this same
// origin; next.config.mjs forwards it.
//
// Two backends answer there, and /api/config says which one:
//   local (backend/api.py): anonymous, a session cookie, uploads go through
//     the API and are parsed while the browser polls a job.
//   cloud (backend/cloud/app.py): signed-in users (see lib/auth.ts), files go
//     straight to S3 through a pre-signed URL and a worker processes them.

import { Auth, type AuthConfig, SignInRequired } from "./auth";

export type Level = "success" | "info" | "warning" | "error";
export type Notice = { level: Level; text: string };
export type Role = "user" | "assistant";
export type ChatMessage = { role: Role; content: string; sideNote?: boolean };

export type AppConfig = {
  mode?: "local" | "cloud"; // the local API does not send it
  auth?: AuthConfig;
  enable_audio_input: boolean;
  max_file_size_mb: number;
  max_audio_size_mb: number;
  max_urls_per_request: number;
};

export type Status = "PENDING_UPLOAD" | "QUEUED" | "PROCESSING" | "READY" | "FAILED" | "CANCELLED";

/** One row of the document list. Local documents only have a title. */
export type DocumentEntry = {
  id: string;
  title: string;
  status?: Status;
  version?: number;
  errorMessage?: string | null;
  warnings?: string[];
};

type CloudDocument = {
  id: string;
  title: string;
  source_type: string;
  version: number;
  active_version: number | null;
  status: Status;
  attempts: number;
  error_message: string | null;
  warnings: string[];
};

type Submitted = {
  document: CloudDocument;
  created: boolean;
  upload: { method: "PUT"; url: string; headers: Record<string, string>; expires_in: number } | null;
};

export const UNAVAILABLE = "Papeer is temporarily unavailable. Please try again later.";
const UPLOAD_FAILED = "The upload did not finish. Please try again.";
export { SignInRequired };

let auth: Auth | null = null;

/** Call once /api/config has answered. Cloud mode needs an Auth. */
export function setAuth(value: Auth | null): void {
  auth = value;
}

export const isCloud = (config: AppConfig) => config.mode === "cloud";
export const isBusy = (status?: Status) =>
  status === "PENDING_UPLOAD" || status === "QUEUED" || status === "PROCESSING";

async function authHeaders(): Promise<Record<string, string>> {
  return auth ? auth.headers() : {};
}

function expired(): never {
  auth?.forget();
  throw new SignInRequired("Your session has expired. Please sign in again.");
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(path, {
    credentials: "same-origin",
    ...init,
    headers: { ...(init.headers as Record<string, string>), ...(await authHeaders()) },
  });
  if (response.status === 401 && auth) expired();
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

async function sha256Hex(file: Blob): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", await file.arrayBuffer());
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

const toEntry = (doc: CloudDocument): DocumentEntry => ({
  id: doc.id,
  title: doc.title,
  status: doc.status,
  version: doc.version,
  errorMessage: doc.error_message,
  warnings: doc.warnings,
});

function submittedNotice(item: Submitted, label = item.document.title): Notice {
  if (item.created) {
    return { level: "success", text: `Added ${label}. It can be searched once processing finishes.` };
  }
  // The API recognised the same source and returned the existing document.
  const status = item.document.status;
  if (status === "READY") return { level: "info", text: `${label} is already in your documents.` };
  if (status === "FAILED") {
    return { level: "warning", text: `${label} was added before and failed. Use Retry in the list.` };
  }
  return { level: "info", text: `${label} is already being processed.` };
}

/** Register the file, upload it straight to S3, then ask the API to queue it. */
async function uploadToCloud(file: File): Promise<Notice> {
  const body = { filename: file.name, size_bytes: file.size, sha256: await sha256Hex(file) };
  const item = await postJson<Submitted>("/api/v1/documents", body);
  if (!item.upload) return submittedNotice(item, file.name);
  let stored: Response;
  try {
    stored = await fetch(item.upload.url, {
      method: "PUT",
      headers: item.upload.headers,
      // A Blob with no type, so the browser adds no Content-Type header and
      // the bucket's CORS rule only has to allow the checksum header.
      body: new Blob([file]),
    });
  } catch {
    throw new Error(UPLOAD_FAILED);
  }
  if (!stored.ok) throw new Error(UPLOAD_FAILED);
  const done = await request<CloudDocument>(
    `/api/v1/documents/${item.document.id}/versions/${item.document.version}/complete`,
    { method: "POST" },
  );
  return submittedNotice({ ...item, document: done }, file.name);
}

const failed = (label: string, error: unknown): Notice => ({
  level: "error",
  text: `${label}: ${error instanceof Error ? error.message : String(error)}`,
});

export function createApi(config: AppConfig) {
  const cloud = isCloud(config);
  return {
    cloud,

    async documents(): Promise<DocumentEntry[]> {
      if (cloud) return (await request<CloudDocument[]>("/api/v1/documents")).map(toEntry);
      const { titles } = await request<{ titles: string[] | null }>("/api/documents");
      if (titles === null) throw new Error(UNAVAILABLE);
      return titles.map((title) => ({ id: title, title }));
    },

    /**
     * Local: uploads the files, then polls the parsing job, because a large
     * PDF can take minutes. Cloud: each file goes to S3 on its own, and the
     * document list shows the worker's progress.
     */
    async uploadFiles(files: File[]): Promise<{ notices: Notice[] }> {
      if (cloud) {
        const notices: Notice[] = [];
        for (const file of files) {
          try {
            notices.push(await uploadToCloud(file));
          } catch (error) {
            if (error instanceof SignInRequired) throw error;
            notices.push(failed(file.name, error));
          }
        }
        return { notices };
      }
      const form = new FormData();
      files.forEach((file) => form.append("files", file));
      const { job_id } = await request<{ job_id: string }>("/api/documents/files", {
        method: "POST",
        body: form,
      });
      for (;;) {
        await new Promise((resolve) => setTimeout(resolve, 2000));
        const job = await request<{ done: boolean; notices: Notice[] }>(
          `/api/documents/jobs/${encodeURIComponent(job_id)}`,
        );
        if (job.done) return { notices: job.notices };
      }
    },

    async loadUrls(text: string): Promise<{ notices: Notice[] }> {
      if (!cloud) return postJson("/api/documents/urls", { text });
      const items = await postJson<Submitted[]>("/api/v1/documents/urls", { text });
      return { notices: items.map((item) => submittedNotice(item)) };
    },

    async loadArxiv(query: string): Promise<{ notices: Notice[] }> {
      if (!cloud) return postJson("/api/documents/arxiv", { query });
      const item = await postJson<Submitted>("/api/v1/documents/arxiv", { query });
      return { notices: [submittedNotice(item)] };
    },

    async deleteDocuments(): Promise<{ message: string }> {
      if (!cloud) return request("/api/documents", { method: "DELETE" });
      const { deleted } = await request<{ deleted: number }>("/api/v1/documents", {
        method: "DELETE",
      });
      return {
        message: deleted === 1 ? "1 document was deleted." : `${deleted} documents were deleted.`,
      };
    },

    /** Cloud only. */
    deleteDocument: (id: string) =>
      request<void>(`/api/v1/documents/${encodeURIComponent(id)}`, { method: "DELETE" }),

    /** Cloud only. */
    retryDocument: (id: string) =>
      request<CloudDocument>(`/api/v1/documents/${encodeURIComponent(id)}/retry`, {
        method: "POST",
      }).then(toEntry),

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
      const response = await fetch("/api/btw", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json", ...(await authHeaders()) },
        body: JSON.stringify({ query }),
      });
      if (response.status === 401 && auth) expired();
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
}

export type Api = ReturnType<typeof createApi>;

export const loadConfig = () => request<AppConfig>("/api/config");
