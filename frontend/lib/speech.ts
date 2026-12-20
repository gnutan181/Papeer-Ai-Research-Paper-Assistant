// Same rules as markdown_to_speech in backend/audio/browser_tts.py:
// keep link text, drop citation markers, drop markdown symbols, squash spaces.
export function markdownToSpeech(text: string): string {
  return text
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/\[(?:S\d+|[^\]]+, p\. ?\d+(?:, (?:Figure|Table) \d+)?)\]/g, "")
    .replace(/[`*_#>]+/g, "")
    .replace(/\s+/g, " ")
    .trim();
}
