// The Supabase client: sign-up, sign-in, and keeping the session fresh.
//
// The API sends the project URL and publishable key (/api/config), so they are
// configured in one place. Both are public; the API checks every access token.

import { createClient, type SupabaseClient } from "@supabase/supabase-js";

let client: SupabaseClient | null = null;

/** One client per page, because each one refreshes the same stored session. */
export function getSupabase(url: string, publishableKey: string): SupabaseClient {
  client ??= createClient(url, publishableKey, {
    auth: { flowType: "pkce", detectSessionInUrl: true, persistSession: true },
  });
  return client;
}

export type Provider = "google" | "github";
export type SignInOptions = { providers: Provider[]; signUpAllowed: boolean };

/** Which sign-in methods are switched on in the Supabase dashboard. */
export async function loadSignInOptions(url: string, key: string): Promise<SignInOptions> {
  try {
    const response = await fetch(`${url}/auth/v1/settings`, { headers: { apikey: key } });
    const body = await response.json();
    return {
      providers: (["google", "github"] as const).filter((name) => body.external?.[name]),
      signUpAllowed: body.disable_signup !== true,
    };
  } catch {
    return { providers: [], signUpAllowed: true };
  }
}

/** Where Supabase's emails and OAuth return to. Must be an allowed redirect URL. */
export const returnUrl = () => `${window.location.origin}/`;

/** Reads, then removes, the error Supabase adds to the address of a bad link. */
export function takeLinkError(): string | null {
  const url = new URL(window.location.href);
  const hash = new URLSearchParams(url.hash.replace(/^#/, ""));
  const text = url.searchParams.get("error_description") ?? hash.get("error_description");
  if (text) window.history.replaceState(null, "", url.pathname);
  return text;
}
