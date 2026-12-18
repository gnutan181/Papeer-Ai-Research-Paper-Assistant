// Thin client for the Python API (backend/api.py).
// Every call goes to /api/* on this same origin; next.config.mjs forwards it.

export type Level = "success" | "info" | "warning" | "error";
export type Notice = { level: Level; text: string };
export type Role = "user" | "assistant";
export type ChatMessage = { role: Role; content: string; sideNote?: boolean };

export type AppConfig = {
  enable_audio_input: boolean;
  enable_browser_tts: boolean;
  max_file_size_mb: number;
  max_audio_size_mb: number;
  max_urls_per_request: number;
};

const UNAVAILABLE = "Papeer is temporarily unavailable. Please try again later.";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, { credentials: "same-origin", ...init });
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

function postJson<T>(path: string, body: unknown, method = "POST"): Promise<T> {
  return request<T>(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export const api = {
  config: () => request<AppConfig>("/api/config"),

  documents: () => request<{ titles: string[] | null }>("/api/documents"),

  /**
   * Uploads files, then waits for the server to finish parsing them.
   * Parsing a large PDF can take minutes, so the server answers at once with a
   * job id and we poll it, instead of holding one long request open.
   */
  async uploadFiles(files: File[]): Promise<{ notices: Notice[] }> {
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

  loadUrls: (text: string) =>
    postJson<{ notices: Notice[] }>("/api/documents/urls", { text }),

  loadArxiv: (query: string) =>
    postJson<{ notices: Notice[] }>("/api/documents/arxiv", { query }),

  deleteDocuments: () =>
    request<{ message: string }>("/api/documents", { method: "DELETE" }),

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
