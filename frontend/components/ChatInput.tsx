"use client";

// The message box at the bottom of the page. Like Streamlit's chat_input with
// accept_audio: type a question, or record one. A recording is transcribed on
// the server and shown for review (Send transcript / Cancel recording) before
// anything is sent.

import { useRef, useState } from "react";
import { api, type Notice } from "@/lib/api";
import { Notices } from "./Notices";

type Props = {
  disabled: boolean;
  audioEnabled: boolean;
  maxAudioMb: number;
  accuracyStt: boolean;
  onSend: (text: string) => void;
};

export function ChatInput({ disabled, audioEnabled, maxAudioMb, accuracyStt, onSend }: Props) {
  const [text, setText] = useState("");
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [transcript, setTranscript] = useState<string | null>(null);
  const [notices, setNotices] = useState<Notice[]>([]);
  const recorder = useRef<MediaRecorder | null>(null);

  function submit() {
    const value = text.trim();
    if (!value || disabled) return;
    setText("");
    onSend(value);
  }

  async function startRecording() {
    setNotices([]);
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      setNotices([{ level: "error", text: "Microphone access was not allowed." }]);
      return;
    }
    const chunks: Blob[] = [];
    const rec = new MediaRecorder(stream);
    rec.ondataavailable = (event) => chunks.push(event.data);
    rec.onstop = async () => {
      stream.getTracks().forEach((track) => track.stop());
      const audio = new Blob(chunks, { type: rec.mimeType || "audio/webm" });
      if (audio.size > maxAudioMb * 1024 * 1024) {
        setNotices([{ level: "error", text: `Recording is larger than ${maxAudioMb} MB.` }]);
        return;
      }
      setTranscribing(true);
      try {
        const result = await api.transcribe(audio, accuracyStt);
        setTranscript(result.text);
      } catch (error) {
        setNotices([{ level: "error", text: error instanceof Error ? error.message : String(error) }]);
      } finally {
        setTranscribing(false);
      }
    };
    recorder.current = rec;
    rec.start();
    setRecording(true);
  }

  function stopRecording() {
    recorder.current?.stop();
    recorder.current = null;
    setRecording(false);
  }

  if (transcript !== null) {
    return (
      <div className="chat-input review">
        <Notices items={[{ level: "info", text: "Review the recording transcript before sending it." }]} />
        <textarea
          rows={3}
          value={transcript}
          onChange={(event) => setTranscript(event.target.value)}
          aria-label="Speech transcript"
        />
        <div className="row">
          <button
            className="button"
            disabled={disabled || !transcript.trim()}
            onClick={() => {
              onSend(transcript.trim());
              setTranscript(null);
            }}
          >
            Send transcript
          </button>
          <button className="button secondary" onClick={() => setTranscript(null)}>
            Cancel recording
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="chat-input">
      <Notices items={notices} />
      <div className="row">
        <input
          type="text"
          value={text}
          disabled={disabled || recording || transcribing}
          placeholder={transcribing ? "Transcribing…" : "Type or record your question"}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") submit();
          }}
          aria-label="Ask about your papers, verify a claim, or search the web"
        />
        {audioEnabled && (
          <button
            className={`button icon ${recording ? "recording" : ""}`}
            disabled={disabled || transcribing}
            onClick={recording ? stopRecording : startRecording}
            aria-label={recording ? "Stop recording" : "Record a question"}
            title={recording ? "Stop recording" : "Record a question"}
          >
            {recording ? "⏹" : "🎤"}
          </button>
        )}
        <button className="button" disabled={disabled || !text.trim()} onClick={submit}>
          Send
        </button>
      </div>
    </div>
  );
}
