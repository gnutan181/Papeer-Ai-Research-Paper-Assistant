"use client";

// Shown after someone opens the link in a password reset email.

import { useState, type FormEvent } from "react";
import type { SupabaseClient } from "@supabase/supabase-js";
import { Notices } from "./Notices";
import { Logo } from "./Icons";
import { MIN_PASSWORD } from "./SignIn";
import { ThemeSwitcher } from "./ThemeSwitcher";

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
    <main className="auth-page single">
      <section className="auth-side">
        <div className="auth-toolbar">
          <ThemeSwitcher />
        </div>
      <div className="auth-card">
        <div className="auth-brand">
          <Logo size={40} />
          <div>
            <h1>Papeer</h1>
            <p className="caption">Research Paper Assistant</p>
          </div>
        </div>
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
          <button className="button primary block" type="submit" disabled={busy}>
            {busy ? "Saving…" : "Save password"}
          </button>
        </form>
      </div>
      </section>
    </main>
  );
}
