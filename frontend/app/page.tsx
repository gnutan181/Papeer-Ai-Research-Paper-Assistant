"use client";

// Decides what to show: the sign-in page, the new-password page, or the app.

import { useEffect, useState } from "react";
import type { SupabaseClient, User } from "@supabase/supabase-js";
import { NewPassword } from "@/components/NewPassword";
import { Notices } from "@/components/Notices";
import { SignIn } from "@/components/SignIn";
import { Workspace } from "@/components/Workspace";
import { api, setSession, type AppConfig } from "@/lib/api";
import { getSupabase, takeLinkError } from "@/lib/supabase";

export default function Home() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [supabase, setSupabase] = useState<SupabaseClient | null>(null);
  const [user, setUser] = useState<User | null | undefined>(undefined); // undefined: loading
  const [newPassword, setNewPassword] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [failure, setFailure] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    let unsubscribe = () => {};
    void (async () => {
      let loaded: AppConfig;
      try {
        loaded = await api.config();
      } catch (error) {
        if (!cancelled) setFailure(error instanceof Error ? error.message : String(error));
        return;
      }
      if (cancelled) return;

      const linkError = takeLinkError();
      const openedLink = new URLSearchParams(window.location.search).has("code");
      const client = getSupabase(loaded.supabase_url, loaded.supabase_publishable_key);
      setSession({
        token: async () => (await client.auth.getSession()).data.session?.access_token ?? null,
        expired: () => {
          setMessage("Your session has expired. Please sign in again.");
          void client.auth.signOut({ scope: "local" });
        },
      });
      // Only set state here: calling Supabase inside this callback can deadlock.
      const { data } = client.auth.onAuthStateChange((event, current) => {
        if (event === "PASSWORD_RECOVERY") setNewPassword(true);
        if (event === "SIGNED_OUT") setNewPassword(false);
        if (current) setMessage(null);
        else if (event === "INITIAL_SESSION" && linkError) setMessage(linkError);
        else if (event === "INITIAL_SESSION" && openedLink) {
          // The link only signs in the browser that asked for it.
          setMessage("This link has expired or was opened in another browser. Please sign in.");
        }
        setUser(current?.user ?? null);
      });
      unsubscribe = () => data.subscription.unsubscribe();
      setConfig(loaded);
      setSupabase(client);
    })();
    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, []);

  if (failure) {
    return (
      <main className="loading-screen">
        <Notices items={[{ level: "error", text: failure }]} />
      </main>
    );
  }
  if (!config || !supabase || user === undefined) {
    return (
      <main className="loading-screen" aria-busy="true">
        <span className="spinner" aria-hidden />
        <span className="caption">Loading Papeer…</span>
      </main>
    );
  }
  if (!user) return <SignIn supabase={supabase} config={config} message={message} />;
  if (newPassword) {
    return <NewPassword supabase={supabase} onDone={() => setNewPassword(false)} />;
  }
  return (
    <Workspace
      key={user.id} // another user never sees this one's chat
      config={config}
      email={user.email ?? "Signed in"}
      onSignOut={() => void supabase.auth.signOut({ scope: "local" })}
    />
  );
}
