"use client";

// The main page: sidebar on the left, chat on the right.
// Normal questions go through the grounded RAG graph (/api/chat).
// Messages starting with "/btw" go to the quick side channel (/api/btw),
// which streams its answer and is never added to the grounded history.

import { useCallback, useEffect, useRef, useState } from "react";
import { api, type AppConfig, type ChatMessage } from "@/lib/api";
import { ChatInput } from "@/components/ChatInput";
import { Message } from "@/components/Message";
import { Notices } from "@/components/Notices";
import { Sidebar } from "@/components/Sidebar";

const CHAT_ERROR = "I could not answer that right now. Please try again.";

type Shown = ChatMessage & { error?: boolean };

export default function Home() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [configError, setConfigError] = useState<string | null>(null);
  const [titles, setTitles] = useState<string[] | null>([]);
  const [messages, setMessages] = useState<Shown[]>([]);
  const [thinking, setThinking] = useState(false);
  const [streamingIndex, setStreamingIndex] = useState<number | null>(null);
  const [accuracyStt, setAccuracyStt] = useState(false);
  const bottom = useRef<HTMLDivElement>(null);

  const refreshDocuments = useCallback(async () => {
    try {
      setTitles((await api.documents()).titles);
    } catch {
      setTitles(null);
    }
  }, []);

  useEffect(() => {
    api.config().then(setConfig, (error: Error) => setConfigError(error.message));
    void refreshDocuments();
  }, [refreshDocuments]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, thinking]);

  async function send(prompt: string) {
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
      const result = await api.chat(prompt, history);
      setMessages((list) => [
        ...list,
        { role: "assistant", content: result.answer || "No response generated.", error: result.error },
      ]);
    } catch {
      setMessages((list) => [...list, { role: "assistant", content: CHAT_ERROR, error: true }]);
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
  if (!config) return <main className="main loading">Loading…</main>;

  return (
    <div className="layout">
      <Sidebar
        config={config}
        titles={titles}
        accuracyStt={accuracyStt}
        onAccuracyChange={setAccuracyStt}
        onClearChat={() => setMessages([])}
        onDocumentsChanged={refreshDocuments}
        onDocumentsDeleted={() => {
          setMessages([]);
          void refreshDocuments();
        }}
      />
      <main className="main">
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
