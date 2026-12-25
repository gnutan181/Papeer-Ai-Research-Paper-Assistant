import type { Metadata, Viewport } from "next";
import { THEME_SCRIPT } from "@/lib/theme";
import "katex/dist/katex.min.css"; // formulas in answers
import "./globals.css";

export const metadata: Metadata = {
  title: "Papeer — Research Paper Assistant",
  description: "Ask questions about your research papers, with cited answers.",
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  // The page no longer follows the device setting, so one colour: the default theme's.
  themeColor: "#f5f6fb",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    // The theme script sets data-theme before React loads.
    <html lang="en" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body>{children}</body>
    </html>
  );
}
