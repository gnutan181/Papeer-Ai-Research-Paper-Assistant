"use client";

// Shown by the cloud app until someone signs in. With Cognito the button
// leaves for the managed login page; in local dev mode it only picks a name.

import { useState } from "react";
import type { Auth } from "@/lib/auth";
import { Notices } from "./Notices";

type Props = { auth: Auth; message: string | null; onSignedIn: () => void };

export function SignIn({ auth, message, onSignedIn }: Props) {
  const [devUser, setDevUser] = useState("local-user");
  const [error, setError] = useState<string | null>(null);
  const [leaving, setLeaving] = useState(false);
  const dev = auth.config.mode === "dev";

  async function start() {
    setError(null);
    try {
      if (!dev) setLeaving(true);
      await auth.signIn(devUser);
      if (dev) onSignedIn();
    } catch (problem) {
      setLeaving(false);
      setError(problem instanceof Error ? problem.message : String(problem));
    }
  }

  const notices = [message, error]
    .filter((text): text is string => Boolean(text))
    .map((text) => ({ level: "error" as const, text }));

  return (
    <main className="main sign-in">
      <h1>📚 Papeer — Research Paper Assistant</h1>
      <p>Sign in to upload papers and ask questions about them. Your documents are private to your account.</p>
      <Notices items={notices} />
      {dev && (
        <label className="dev-user">
          <span className="caption">Development user (local only)</span>
          <input
            type="text"
            value={devUser}
            onChange={(event) => setDevUser(event.target.value)}
            aria-label="Development user"
          />
        </label>
      )}
      <button className="button" disabled={leaving} onClick={() => void start()}>
        {leaving ? "Opening sign-in…" : "Sign in"}
      </button>
    </main>
  );
}
