"use client";

// The message box at the bottom of the page: type a question, or record one. A recording is transcribed on
// the server and shown for review (Send transcript / Cancel recording) before
// anything is sent.

import { useEffect, useRef, useState } from "react";
import { api, type Notice } from "@/lib/api";
import { MicIcon, SendIcon, StopIcon } from "./Icons";
import { Notices } from "./Notices";

const MAX_INPUT_PX = 200;

type Props = {
  disabled: boolean;
  audioEnabled: boolean;
  maxAudioMb: number;
  accuracyStt: boolean;
  /** Text to put in the box for the user to finish (from a suggestion). */
  draft?: string | null;
  onDraftTaken?: () => void;
  onSend: (text: string) => void;
};

export function ChatInput({
  disabled,
  audioEnabled,
  maxAudioMb,
  accuracyStt,
  draft = null,
  onDraftTaken,
  onSend,
}: Props) {
  const [text, setText] = useState("");
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [transcript, setTranscript] = useState<string | null>(null);
  const [notices, setNotices] = useState<Notice[]>([]);
  const recorder = useRef<MediaRecorder | null>(null);
  const box = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (draft === null) return;
    setText(draft);
    onDraftTaken?.();
    const field = box.current;
    if (field) {
      field.focus();
      field.setSelectionRange(draft.length, draft.length);
    }
  }, [draft, onDraftTaken]);

  // The box grows with its text, up to a limit.
  useEffect(() => {
    const field = box.current;
    if (!field) return;
    field.style.height = "auto";
    field.style.height = `${Math.min(field.scrollHeight, MAX_INPUT_PX)}px`;
  }, [text]);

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
          className="transcript"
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
      <div className={`composer ${recording ? "is-recording" : ""}`}>
        <textarea
          ref={box}
          rows={1}
          value={text}
          disabled={disabled || recording || transcribing}
          placeholder={
            recording ? "Listening…" : transcribing ? "Transcribing…" : "Ask a question about your papers…"
          }
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              submit();
            }
          }}
          aria-label="Ask about your papers, verify a claim, or search the web"
        />
        <div className="composer-actions">
          {audioEnabled && (
            <button
              type="button"
              className={`icon-button ${recording ? "recording" : ""}`}
              disabled={disabled || transcribing}
              onClick={recording ? stopRecording : startRecording}
              aria-label={recording ? "Stop recording" : "Record a question"}
              title={recording ? "Stop recording" : "Record a question"}
            >
              {recording ? <StopIcon /> : <MicIcon />}
            </button>
          )}
          <button
            type="button"
            className="send-button"
            disabled={disabled || !text.trim()}
            onClick={submit}
            aria-label="Send"
            title="Send (Enter)"
          >
            <SendIcon size={17} />
          </button>
        </div>
      </div>
      <p className="composer-hint">Enter to send · Shift + Enter for a new line · Start with /btw for a quick side question</p>
    </div>
  );
}
