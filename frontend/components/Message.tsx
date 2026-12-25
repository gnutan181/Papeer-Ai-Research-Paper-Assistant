// One chat bubble. Answers are markdown (headings, lists, tables, code) with
// LaTeX math, rendered by KaTeX so formulas look as they do in the paper.
// A grounded answer's [S1], [S2], ... and the chips under it open the
// sources panel at that source.

import type { ComponentProps } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import type { ChatMessage, Source } from "@/lib/api";
import { SparkIcon } from "./Icons";

type Props = {
  message: ChatMessage;
  /** True while a /btw answer is still arriving: shows a typing cursor. */
  streaming?: boolean;
  error?: boolean;
  /** The source shown in the panel, when it belongs to this message. */
  activeSource?: string | null;
  onOpenSource?: (sourceId: string) => void;
};

const SOURCE_LINK = "#source-";
// "[S1]" or "[S1, S3]", but not a markdown link "[S1](...)".
const CITATION = /\[((?:S|P)\d+(?:\s*,\s*(?:S|P)\d+)*)\](?!\()/g;
const CODE = /(```[\s\S]*?```|`[^`\n]*`)/;

// "\[ ... \]" on its own and "\( ... \)" in a sentence, as the model writes
// math. Markdown would read "\[" as an escaped bracket and drop the backslash.
const DISPLAY_MATH = /\\\[([\s\S]+?)\\\]/g;
const INLINE_MATH = /\\\(([\s\S]+?)\\\)/g;
// Single dollars stay text: "$5 and $10" is money, not math.
const MATH_OPTIONS = { singleDollarTextMath: false };
// A formula KaTeX cannot read is shown as its source, never breaks the answer.
const KATEX_OPTIONS = { throwOnError: false, strict: "ignore" as const };

/** LaTeX delimiters as remark-math reads them: "$$" on their own lines for a
 *  displayed formula, "$$" around an inline one. Code is left as it is. */
export function withMath(text: string): string {
  return text
    .split(CODE)
    .map((part, index) =>
      index % 2 === 1
        ? part
        : part
            .replace(DISPLAY_MATH, (_whole, formula: string) => `\n\n$$\n${formula.trim()}\n$$\n\n`)
            .replace(INLINE_MATH, (_whole, formula: string) => `$$${formula.trim()}$$`),
    )
    .join("");
}

/** The answer without the plain "Sources" list the API appends: the chips
 *  under the bubble show the same list and can be opened. */
export function answerText(content: string, sources: Source[]): string {
  if (!sources.length) return content;
  const at = content.lastIndexOf("\n\n**Sources**\n");
  return at >= 0 ? content.slice(0, at) : content;
}

/** Turns citations of known sources into links the bubble can open.
 *  Code is left as it is. */
export function linkCitations(text: string, sources: Source[]): string {
  const known = new Set(sources.map((source) => source.id));
  if (!known.size) return text;
  return text
    .split(CODE)
    .map((part, index) =>
      index % 2 === 1
        ? part
        : part.replace(CITATION, (whole, ids: string) => {
            const parts = ids.split(",").map((id) => id.trim());
            if (!parts.every((id) => known.has(id))) return whole;
            return parts.map((id) => `[${id}](${SOURCE_LINK}${id})`).join(" ");
          }),
    )
    .join("");
}

export function Message({
  message,
  streaming = false,
  error = false,
  activeSource = null,
  onOpenSource,
}: Props) {
  const isUser = message.role === "user";
  const sources = message.sources ?? [];
  const text = withMath(linkCitations(answerText(message.content, sources), sources));

  function Link({ href, children, node: _node, ...rest }: ComponentProps<"a"> & { node?: unknown }) {
    if (href?.startsWith(SOURCE_LINK) && onOpenSource) {
      const id = href.slice(SOURCE_LINK.length);
      return (
        <button
          type="button"
          className={`citation ${activeSource === id ? "active" : ""}`}
          aria-label={`Show source ${id}`}
          onClick={() => onOpenSource(id)}
        >
          {id}
        </button>
      );
    }
    // Leaving the page would lose the chat, which lives only in this tab.
    return (
      <a href={href} target="_blank" rel="noopener noreferrer" {...rest}>
        {children}
      </a>
    );
  }

  return (
    <div
      className={`message ${isUser ? "message-user" : "message-assistant"} ${message.sideNote ? "side-note" : ""}`}
    >
      {!isUser && (
        <div className="avatar" aria-hidden>
          <SparkIcon size={16} />
        </div>
      )}
      <div className={`bubble ${error ? "notice notice-error" : ""}`}>
        <ReactMarkdown
          remarkPlugins={[remarkGfm, [remarkMath, MATH_OPTIONS]]}
          rehypePlugins={[[rehypeKatex, KATEX_OPTIONS]]}
          components={{ a: Link }}
        >
          {text + (streaming ? " ▌" : "")}
        </ReactMarkdown>
        {sources.length > 0 && onOpenSource && (
          <div className="source-chips" aria-label="Sources">
            {sources.map((source) => (
              <button
                key={source.id}
                type="button"
                className={`source-chip ${activeSource === source.id ? "active" : ""}`}
                title={source.label}
                onClick={() => onOpenSource(source.id)}
              >
                <span className="source-chip-id">{source.id}</span>
                <span className="source-chip-label">{source.label}</span>
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
