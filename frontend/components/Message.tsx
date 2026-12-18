// One chat bubble. Answers are markdown (headings, lists, tables, code),
// rendered the same way Streamlit's st.markdown shows them.

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ChatMessage } from "@/lib/api";

type Props = {
  message: ChatMessage;
  /** True while a /btw answer is still arriving: shows a typing cursor. */
  streaming?: boolean;
  error?: boolean;
};

export function Message({ message, streaming = false, error = false }: Props) {
  const isUser = message.role === "user";
  return (
    <div className={`message ${isUser ? "message-user" : "message-assistant"}`}>
      <div className="avatar" aria-hidden>
        {isUser ? "🧑" : "🤖"}
      </div>
      <div className={`bubble ${error ? "notice notice-error" : ""}`}>
        <ReactMarkdown remarkPlugins={[remarkGfm]}>
          {message.content + (streaming ? " ▌" : "")}
        </ReactMarkdown>
      </div>
    </div>
  );
}
