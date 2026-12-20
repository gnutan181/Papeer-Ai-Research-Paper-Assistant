"use client";

// The main page: sidebar on the left, chat on the right.
// Normal questions go through the grounded RAG graph (/api/chat).
// Messages starting with "/btw" go to the quick side channel (/api/btw),
// which streams its answer and is never added to the grounded history.
// Against the cloud API the page first asks the user to sign in.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  createApi,
  isBusy,
  loadConfig,
  setAuth,
  SignInRequired,
  type AppConfig,
  type ChatMessage,
  type DocumentEntry,
} from "@/lib/api";
import { Auth } from "@/lib/auth";
import { ChatInput } from "@/components/ChatInput";
import { Message } from "@/components/Message";
import { Notices } from "@/components/Notices";
import { Sidebar } from "@/components/Sidebar";
import { SignIn } from "@/components/SignIn";

const CHAT_ERROR = "I could not answer that right now. Please try again.";
// How often the cloud document list is refreshed while a worker is busy.
const POLL_MS = 4000;

type Shown = ChatMessage & { error?: boolean };

export default function Home() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [configError, setConfigError] = useState<string | null>(null);
  const [auth, setAuthState] = useState<Auth | null>(null);
  const [signedIn, setSignedIn] = useState(false);
  const [signInMessage, setSignInMessage] = useState<string | null>(null);
  const [documents, setDocuments] = useState<DocumentEntry[] | null>([]);
  const [messages, setMessages] = useState<Shown[]>([]);
  const [thinking, setThinking] = useState(false);
  const [streamingIndex, setStreamingIndex] = useState<number | null>(null);
  const [accuracyStt, setAccuracyStt] = useState(false);
  const bottom = useRef<HTMLDivElement>(null);

  const api = useMemo(() => (config ? createApi(config) : null), [config]);

  /** Any call can find the session expired; then show the sign-in page. */
  const needsSignIn = useCallback((error: unknown) => {
    if (!(error instanceof SignInRequired)) return false;
    setSignedIn(false);
    setSignInMessage(error.message);
    setMessages([]);
    return true;
  }, []);

  const refreshDocuments = useCallback(async () => {
    if (!api) return;
    try {
      setDocuments(await api.documents());
    } catch (error) {
      if (!needsSignIn(error)) setDocuments(null);
    }
  }, [api, needsSignIn]);

  useEffect(() => {
    (async () => {
      let loaded: AppConfig;
      try {
        loaded = await loadConfig();
      } catch (error) {
        setConfigError(error instanceof Error ? error.message : String(error));
        return;
      }
      if (loaded.mode === "cloud" && loaded.auth) {
        const created = new Auth(loaded.auth);
        setAuth(created);
        setAuthState(created);
        setSignInMessage(await created.completeSignIn());
        setSignedIn(created.signedIn);
      } else {
        setSignedIn(true); // the local API is anonymous
      }
      setConfig(loaded);
    })();
  }, []);

  useEffect(() => {
    if (signedIn) void refreshDocuments();
  }, [signedIn, refreshDocuments]);

  // Cloud documents are processed by a worker: follow them until they settle.
  const working = documents?.some((doc) => isBusy(doc.status)) ?? false;
  useEffect(() => {
    if (!signedIn || !working) return;
    const timer = setInterval(() => void refreshDocuments(), POLL_MS);
    return () => clearInterval(timer);
  }, [signedIn, working, refreshDocuments]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, thinking]);

  async function send(prompt: string) {
    if (!api) return;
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
        await api.btw(query, (text) => update(text));
      } catch (error) {
        if (!needsSignIn(error)) update(CHAT_ERROR, true);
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
      const result = await api.chat(prompt, history);
      setMessages((list) => [
        ...list,
        { role: "assistant", content: result.answer || "No response generated.", error: result.error },
      ]);
    } catch (error) {
      if (!needsSignIn(error)) {
        setMessages((list) => [...list, { role: "assistant", content: CHAT_ERROR, error: true }]);
      }
    } finally {
      setThinking(false);
    }
  }

  if (configError) {
    return (
      <main className="main">
        <Notices items={[{ level: "error", text: configError }]} />
      </main>
    );
  }
  if (!config || !api) return <main className="main loading">Loading…</main>;
  if (auth && !signedIn) {
    return (
      <SignIn
        auth={auth}
        message={signInMessage}
        onSignedIn={() => {
          setSignInMessage(null);
          setSignedIn(true);
        }}
      />
    );
  }

  return (
    <div className="layout">
      <Sidebar
        api={api}
        config={config}
        documents={documents}
        accuracyStt={accuracyStt}
        onAccuracyChange={setAccuracyStt}
        onClearChat={() => setMessages([])}
        onDocumentsChanged={refreshDocuments}
        onDocumentsDeleted={() => {
          setMessages([]);
          void refreshDocuments();
        }}
        onError={needsSignIn}
      />
      <main className="main">
        {auth && (
          <div className="account">
            <span className="caption">Signed in as {auth.displayName ?? "you"}</span>
            <button
              className="button secondary"
              onClick={() => {
                auth.signOut(); // leaves the page with Cognito
                setMessages([]);
                setSignedIn(false);
              }}
            >
              Sign out
            </button>
          </div>
        )}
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
            />
          ))}
          {thinking && streamingIndex === null && <p className="caption thinking">Thinking…</p>}
          <div ref={bottom} />
        </div>

        <ChatInput
          api={api}
          disabled={thinking}
          audioEnabled={config.enable_audio_input}
          maxAudioMb={config.max_audio_size_mb}
          accuracyStt={accuracyStt}
          onSend={send}
        />
      </main>
    </div>
  );
}
