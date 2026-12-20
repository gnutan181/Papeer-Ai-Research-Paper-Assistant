"use client";

// Shown after someone opens the link in a password reset email.

import { useState, type FormEvent } from "react";
import type { SupabaseClient } from "@supabase/supabase-js";
import { Notices } from "./Notices";
import { MIN_PASSWORD } from "./SignIn";

type Props = { supabase: SupabaseClient; onDone: () => void };

export function NewPassword({ supabase, onDone }: Props) {
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    const result = await supabase.auth.updateUser({ password });
    setBusy(false);
    if (result.error) setError(result.error.message);
    else onDone();
  }

  return (
    <main className="auth-page">
      <div className="auth-card">
        <h1>📚 Papeer</h1>
        <h2>Choose a new password</h2>
        <form onSubmit={submit}>
          <label>
            New password
            <input
              type="password"
              autoComplete="new-password"
              required
              minLength={MIN_PASSWORD}
              value={password}
              onChange={(event) => setPassword(event.target.value)}
            />
            <span className="caption">At least {MIN_PASSWORD} characters</span>
          </label>
          {error && <Notices items={[{ level: "error", text: error }]} />}
          <button className="button" type="submit" disabled={busy}>
            {busy ? "Saving…" : "Save password"}
          </button>
        </form>
      </div>
    </main>
  );
}
