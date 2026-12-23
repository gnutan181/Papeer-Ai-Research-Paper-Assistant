"use client";

// Sign in, create an account, or ask for a password reset email.

import { useEffect, useState, type FormEvent } from "react";
import type { SupabaseClient } from "@supabase/supabase-js";
import type { AppConfig, Notice } from "@/lib/api";
import {
  loadSignInOptions,
  returnUrl,
  type Provider,
  type SignInOptions,
} from "@/lib/supabase";
import { CheckIcon, Logo } from "./Icons";
import { Notices } from "./Notices";
import { ThemeSwitcher } from "./ThemeSwitcher";

type Mode = "signIn" | "signUp" | "forgot";

const TEXT: Record<Mode, { title: string; button: string }> = {
  signIn: { title: "Welcome back", button: "Sign in" },
  signUp: { title: "Create your account", button: "Create account" },
  forgot: { title: "Reset your password", button: "Send reset link" },
};
const PROVIDERS: Record<Provider, string> = { google: "Google", github: "GitHub" };
export const MIN_PASSWORD = 8;

type Props = { supabase: SupabaseClient; config: AppConfig; message: string | null };

export function SignIn({ supabase, config, message }: Props) {
  const [mode, setMode] = useState<Mode>("signIn");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<Notice | null>(
    message ? { level: "error", text: message } : null,
  );
  const [options, setOptions] = useState<SignInOptions>({ providers: [], signUpAllowed: true });

  useEffect(() => {
    void loadSignInOptions(config.supabase_url, config.supabase_publishable_key).then(setOptions);
  }, [config]);

  function switchTo(next: Mode) {
    setMode(next);
    setPassword("");
    setNotice(null);
  }

  async function attempt(action: () => Promise<Notice | null>) {
    setBusy(true);
    setNotice(null);
    try {
      setNotice(await action());
    } catch (error) {
      setNotice({ level: "error", text: error instanceof Error ? error.message : String(error) });
    } finally {
      setBusy(false);
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    const address = email.trim();
    void attempt(async () => {
      if (mode === "signIn") {
        const { error } = await supabase.auth.signInWithPassword({ email: address, password });
        if (error) throw error;
        return null; // the page reacts to the new session
      }
      if (mode === "signUp") {
        const { data, error } = await supabase.auth.signUp({
          email: address,
          password,
          options: { emailRedirectTo: returnUrl() },
        });
        if (error) throw error;
        if (data.session) return null; // email confirmation is switched off
        setPassword("");
        return {
          level: "success",
          text: `Check ${address} for a confirmation link. If you already have an account, sign in instead.`,
        };
      }
      const { error } = await supabase.auth.resetPasswordForEmail(address, {
        redirectTo: returnUrl(),
      });
      if (error) throw error;
      return {
        level: "success",
        text: `If ${address} has an account, a reset link is on its way. Open it in this browser.`,
      };
    });
  }

  return (
    <main className="auth-page">
      <section className="auth-hero" aria-hidden>
        <div className="auth-hero-inner">
          <Logo size={48} />
          <h2>Read less. Understand more.</h2>
          <p>Ask questions about your research papers and get answers with citations to the exact page.</p>
          <ul>
            <li>
              <CheckIcon size={16} /> Upload PDFs, web pages and ArXiv papers
            </li>
            <li>
              <CheckIcon size={16} /> Every answer cites its sources
            </li>
            <li>
              <CheckIcon size={16} /> Verify claims against current literature
            </li>
          </ul>
        </div>
      </section>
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
        <h2>{TEXT[mode].title}</h2>

        {mode !== "forgot" && options.providers.length > 0 && (
          <>
            {options.providers.map((provider) => (
              <button
                key={provider}
                type="button"
                className="button block"
                disabled={busy}
                onClick={() =>
                  void attempt(async () => {
                    const { error } = await supabase.auth.signInWithOAuth({
                      provider,
                      options: { redirectTo: returnUrl() },
                    });
                    if (error) throw error;
                    return null;
                  })
                }
              >
                Continue with {PROVIDERS[provider]}
              </button>
            ))}
            <p className="auth-divider">or</p>
          </>
        )}

        <form onSubmit={submit}>
          <label>
            Email
            <input
              type="email"
              autoComplete="email"
              required
              value={email}
              onChange={(event) => setEmail(event.target.value)}
            />
          </label>
          {mode !== "forgot" && (
            <label>
              Password
              <input
                type="password"
                autoComplete={mode === "signUp" ? "new-password" : "current-password"}
                required
                minLength={mode === "signUp" ? MIN_PASSWORD : undefined}
                value={password}
                onChange={(event) => setPassword(event.target.value)}
              />
              {mode === "signUp" && (
                <span className="caption">At least {MIN_PASSWORD} characters</span>
              )}
            </label>
          )}
          {notice && <Notices items={[notice]} />}
          <button className="button primary block" type="submit" disabled={busy}>
            {busy ? "Please wait…" : TEXT[mode].button}
          </button>
        </form>

        <div className="auth-links">
          {mode === "signIn" ? (
            <>
              {options.signUpAllowed && (
                <button type="button" onClick={() => switchTo("signUp")}>
                  Create an account
                </button>
              )}
              <button type="button" onClick={() => switchTo("forgot")}>
                Forgot password?
              </button>
            </>
          ) : (
            <button type="button" onClick={() => switchTo("signIn")}>
              Back to sign in
            </button>
          )}
        </div>
      </div>
      </section>
    </main>
  );
}
