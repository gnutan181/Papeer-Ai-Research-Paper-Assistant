"use client";

// The app for a signed-in user: sidebar on the left, chat in the middle, and
// the sources of an answer on the right once one of them is opened.
// Normal questions go through the grounded RAG graph (/api/chat).
// Messages starting with "/btw" go to the quick side channel (/api/btw),
// which streams its answer and is never added to the grounded history.

import { useCallback, useEffect, useRef, useState } from "react";
import { api, isBusy, type AppConfig, type ChatMessage, type Document } from "@/lib/api";
import { ChatInput } from "./ChatInput";
import { CloseIcon, FileIcon, GlobeIcon, Logo, LogoutIcon, MenuIcon, QuoteIcon, SparkIcon } from "./Icons";
import { Message } from "./Message";
import { Sidebar } from "./Sidebar";
import { ChunkPanel } from "./ChunkPanel";
import { SourcePanel } from "./SourcePanel";
import { ThemeSwitcher } from "./ThemeSwitcher";

const CHAT_ERROR = "I could not answer that right now. Please try again.";

// How often the document list is refreshed while a worker is busy.
const POLL_MS = 3000;

// Starting points shown before the first question; each one is sent as it is.
const SUGGESTIONS = [
  { icon: FileIcon, title: "Summarize my papers", prompt: "Summarize the key contributions of my uploaded papers." },
  { icon: SparkIcon, title: "Explain a method", prompt: "Explain the main method of my papers step by step." },
  { icon: QuoteIcon, title: "Verify a claim", prompt: "Verify this claim against current literature: " },
  { icon: GlobeIcon, title: "Quick side question", prompt: "/btw What is the latest version of PyTorch?" },
];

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
  // The document whose chunks are shown; it shares the right panel with sources.
  const [chunksOf, setChunksOf] = useState<{ id: string; title: string } | null>(null);
  // The sidebar is a drawer on small screens.
  const [navOpen, setNavOpen] = useState(false);
  const [draft, setDraft] = useState<string | null>(null);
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

  useEffect(() => {
    if (!navOpen) return;
    const close = (event: KeyboardEvent) => event.key === "Escape" && setNavOpen(false);
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [navOpen]);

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
  const closeChunks = useCallback(() => setChunksOf(null), []);

  // A deleted document's chunks are gone too.
  useEffect(() => {
    if (chunksOf && documents && !documents.some((doc) => doc.document_id === chunksOf.id)) {
      setChunksOf(null);
    }
  }, [documents, chunksOf]);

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

  const initial = email.trim().charAt(0).toUpperCase() || "?";

  return (
    <div className={`layout ${navOpen ? "nav-open" : ""}`}>
      <div className="nav-backdrop" onClick={() => setNavOpen(false)} aria-hidden />
      <Sidebar
        config={config}
        documents={documents}
        accuracyStt={accuracyStt}
        onAccuracyChange={setAccuracyStt}
        onClose={() => setNavOpen(false)}
        onClearChat={() => {
          clearChat();
          setNavOpen(false);
        }}
        onDocumentsChanged={refreshDocuments}
        onViewChunks={(doc) => {
          setShown(null);
          setChunksOf({ id: doc.document_id, title: doc.title });
          setNavOpen(false);
        }}
        onDocumentsDeleted={() => {
          clearChat();
          void refreshDocuments();
        }}
      />
      <main className="main">
        <header className="topbar">
          <button
            type="button"
            className="icon-button nav-toggle"
            aria-label={navOpen ? "Close the menu" : "Open the menu"}
            aria-expanded={navOpen}
            onClick={() => setNavOpen(!navOpen)}
          >
            {navOpen ? <CloseIcon /> : <MenuIcon />}
          </button>
          <div className="brand">
            <Logo size={30} />
            <span className="brand-name">Papeer</span>
          </div>
          <div className="topbar-actions">
            <ThemeSwitcher />
            <div className="account" title={email}>
              <span className="account-avatar" aria-hidden>
                {initial}
              </span>
              <span className="account-email">{email}</span>
              <button type="button" className="icon-button" onClick={onSignOut} aria-label="Sign out" title="Sign out">
                <LogoutIcon />
              </button>
            </div>
          </div>
        </header>

        <div className="chat">
          {messages.length === 0 ? (
            <section className="welcome">
              <Logo size={56} />
              <h1>Research Paper Assistant</h1>
              <p className="welcome-lead">
                Ask questions about your uploaded papers, verify claims against current literature, or
                search the web.
              </p>
              <div className="suggestions">
                {SUGGESTIONS.map(({ icon: Icon, title, prompt }) => (
                  <button
                    key={title}
                    type="button"
                    className="suggestion"
                    disabled={thinking}
                    onClick={() => (prompt.endsWith(": ") ? setDraft(prompt) : void send(prompt))}
                  >
                    <span className="suggestion-icon">
                      <Icon size={18} />
                    </span>
                    <span className="suggestion-title">{title}</span>
                    <span className="suggestion-text">{prompt}</span>
                  </button>
                ))}
              </div>
              <p className="caption">
                Chat history is kept only for this browser session and is not retained after a restart.
              </p>
            </section>
          ) : (
            <div className="messages">
              {messages.map((message, index) => (
                <Message
                  key={index}
                  message={message}
                  error={message.error}
                  streaming={index === streamingIndex}
                  activeSource={shown?.message === index ? shown.source : null}
                  onOpenSource={(source) => {
                    setChunksOf(null);
                    setShown({ message: index, source });
                  }}
                />
              ))}
              {thinking && streamingIndex === null && (
                <div className="thinking" role="status" aria-label="Thinking">
                  <span />
                  <span />
                  <span />
                </div>
              )}
              <div ref={bottom} />
            </div>
          )}
        </div>

        <div className="composer-dock">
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
            draft={draft}
            onDraftTaken={() => setDraft(null)}
            onSend={send}
          />
        </div>
      </main>
      {shown && (messages[shown.message]?.sources?.length ?? 0) > 0 && (
        <SourcePanel
          sources={messages[shown.message].sources ?? []}
          activeId={shown.source}
          onSelect={(source) => setShown({ ...shown, source })}
          onClose={closeSources}
        />
      )}
      {chunksOf && (
        <ChunkPanel
          documentId={chunksOf.id}
          title={chunksOf.title}
          parts={documents?.find((doc) => doc.document_id === chunksOf.id)?.job.parts ?? null}
          onClose={closeChunks}
        />
      )}
    </div>
  );
}
