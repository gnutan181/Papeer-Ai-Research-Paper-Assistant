import { dirname } from "node:path";
import { fileURLToPath } from "node:url";

/** @type {import('next').NextConfig} */

// The browser only ever talks to this Next.js server; /api/* is forwarded to
// the Python API, so the session cookie stays same-origin.
const apiUrl = (process.env.PAPEER_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

const nextConfig = {
  reactStrictMode: true,
  // The Docker image runs Next.js's self-contained server (frontend/Dockerfile).
  output: process.env.NEXT_OUTPUT === "standalone" ? "standalone" : undefined,
  // Pin the project root: a package-lock.json higher up the folder tree
  // otherwise makes Next.js build from the wrong directory.
  outputFileTracingRoot: dirname(fileURLToPath(import.meta.url)),
  experimental: {
    // Grounded answers can take minutes: retrieval, rewrites, and safety checks
    // that are throttled to Groq's free-tier rate limit.
    proxyTimeout: 600_000,
  },
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${apiUrl}/api/:path*` }];
  },
};

export default nextConfig;
