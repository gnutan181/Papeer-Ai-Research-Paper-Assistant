"use client";

// The app for a signed-in user: sidebar on the left, chat in the middle, and
// the sources of an answer on the right once one of them is opened.
// Normal questions go through the grounded RAG graph (/api/chat).
// Messages starting with "/btw" go to the quick side channel (/api/btw),
// which streams its answer and is never added to the grounded history.

import { useCallback, useEffect, useRef, useState } from "react";
import { api, isBusy, type AppConfig, type ChatMessage, type Document } from "@/lib/api";
import { ChatInput } from "./ChatInput";
import { Message } from "./Message";
import { Sidebar } from "./Sidebar";
import { SourcePanel } from "./SourcePanel";

const CHAT_ERROR = "I could not answer that right now. Please try again.";

// How often the document list is refreshed while a worker is busy.
const POLL_MS = 3000;

type Shown = ChatMessage & { error?: boolean };
type Props = { config: AppConfig; email: string; onSignOut: () => void };

export function Workspace({ config, email, onSignOut }: Props) {
  const [documents, setDocuments] = useState<Document[] | null>([]);
  const [messages, setMessages] = useState<Shown[]>([]);
  const [thinking, setThinking] = useState(false);
  const [streamingIndex, setStreamingIndex] = useState<number | null>(null);
  const [accuracyStt, setAccuracyStt] = useState(false);
  // The answer whose sources are shown, and the one chosen.
  const [shown, setShown] = useState<{ message: number; source: string } | null>(null);
  // Groups the questions of one chat in the traces; a cleared chat starts a new one.
  const conversation = useRef<string | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  const refreshDocuments = useCallback(async () => {
    try {
      setDocuments(await api.documents());
    } catch {
      setDocuments(null);
    }
  }, []);

  useEffect(() => {
    void refreshDocuments();
  }, [refreshDocuments]);

  // Documents are processed in the background: follow them until they settle.
  // Also keep asking while the list is unavailable.
  const follow = documents === null || documents.some(isBusy);
  useEffect(() => {
    if (!follow) return;
    const timer = setInterval(() => void refreshDocuments(), POLL_MS);
    return () => clearInterval(timer);
  }, [follow, refreshDocuments]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, thinking]);

  function clearChat() {
    setMessages([]);
    setShown(null);
    conversation.current = null;
  }

  // Documents that questions cannot search yet: the first version is still
  // being processed. (A replaced document keeps its old version meanwhile.)
  const pending = (documents ?? []).filter(
    (document) => isBusy(document) && document.searchable_version === null,
  );

  const closeSources = useCallback(() => setShown(null), []);

  async function send(prompt: string) {
    const conversationId = (conversation.current ??= crypto.randomUUID());
    const isBtw = prompt.trim().toLowerCase().startsWith("/btw");
    if (isBtw) {
      const query = prompt.trim().slice(4).trim();
      const start = messages.length;
      setMessages((list) => [
        ...list,
        { role: "user", content: prompt, sideNote: true },
        { role: "assistant", content: query ? "" : "Please add a question after `/btw`.", sideNote: true },
      ]);
      if (!query) return;
      const answerIndex = start + 1;
      const update = (content: string, error = false) =>
        setMessages((list) =>
          list.map((item, i) => (i === answerIndex ? { ...item, content, error } : item)),
        );
      setThinking(true);
      setStreamingIndex(answerIndex);
      try {
        await api.btw(query, conversationId, (text) => update(text));
      } catch {
        update(CHAT_ERROR, true);
      } finally {
        setThinking(false);
        setStreamingIndex(null);
      }
      return;
    }

    const history = messages;
    setMessages((list) => [...list, { role: "user", content: prompt }]);
    setThinking(true);
    try {
      const result = await api.chat(prompt, history, conversationId);
      setMessages((list) => [
        ...list,
        {
          role: "assistant",
          content: result.answer || "No response generated.",
          error: result.error,
          sources: result.error ? [] : (result.sources ?? []),
        },
      ]);
    } catch {
      setMessages((list) => [...list, { role: "assistant", content: CHAT_ERROR, error: true }]);
    } finally {
      setThinking(false);
    }
  }

  return (
    <div className="layout">
      <Sidebar
        config={config}
        documents={documents}
        accuracyStt={accuracyStt}
        onAccuracyChange={setAccuracyStt}
        onClearChat={clearChat}
        onDocumentsChanged={refreshDocuments}
        onDocumentsDeleted={() => {
          clearChat();
          void refreshDocuments();
        }}
      />
      <main className="main">
        <div className="account">
          <span className="caption">{email}</span>
          <button className="button secondary" onClick={onSignOut}>
            Sign out
          </button>
        </div>
        <h1>📚 Papeer — Research Paper Assistant</h1>
        <p>
          Ask questions about your uploaded papers, verify claims against current literature, or
          search the web.
        </p>
        <p className="caption">
          Chat history is kept only for this browser session and is not retained after a restart.
        </p>
        <hr />

        <div className="messages">
          {messages.map((message, index) => (
            <Message
              key={index}
              message={message}
              error={message.error}
              streaming={index === streamingIndex}
              activeSource={shown?.message === index ? shown.source : null}
              onOpenSource={(source) => setShown({ message: index, source })}
            />
          ))}
          {thinking && streamingIndex === null && <p className="caption thinking">Thinking…</p>}
          <div ref={bottom} />
        </div>

        {pending.length > 0 && (
          <p className="notice notice-info pending-note">
            {pending.length === 1 ? `${pending[0].title} is` : `${pending.length} documents are`}{" "}
            still being processed. Answers can use{" "}
            {pending.length === 1 ? "it" : "them"} and cite{" "}
            {pending.length === 1 ? "it" : "them"} once the list shows Ready.
          </p>
        )}
        <ChatInput
          disabled={thinking}
          audioEnabled={config.enable_audio_input}
          maxAudioMb={config.max_audio_size_mb}
          accuracyStt={accuracyStt}
          onSend={send}
        />
      </main>
      {shown && (messages[shown.message]?.sources?.length ?? 0) > 0 && (
        <SourcePanel
          sources={messages[shown.message].sources ?? []}
          activeId={shown.source}
          onSelect={(source) => setShown({ ...shown, source })}
          onClose={closeSources}
        />
      )}
    </div>
  );
}
