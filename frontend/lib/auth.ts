// Sign-in for the cloud API (backend/cloud/app.py).
//
// cognito: Cognito managed login with the authorization-code flow and PKCE.
//   The app client is public (no secret), so PKCE is what stops a stolen code
//   from being exchanged by anyone else. Tokens live in sessionStorage: they
//   survive a reload but not closing the tab, and are never put in a cookie
//   the API would have to trust.
// dev: PAPEER_ENV=local only. The API trusts an X-Dev-User header, so the
//   "sign-in" is just choosing a name.

export type AuthConfig = {
  mode: "cognito" | "dev";
  domain: string;
  client_id: string;
};

type Tokens = { access: string; refresh: string | null; expiresAt: number };

const TOKENS = "papeer.tokens";
const PENDING = "papeer.pkce";
const DEV_USER = "papeer.devUser";
const SCOPES = "openid email";
// Refresh a little early, so a request never leaves with a token about to expire.
const EARLY_MS = 60_000;

export class SignInRequired extends Error {
  constructor(message = "Please sign in.") {
    super(message);
    this.name = "SignInRequired";
  }
}

function redirectUri(): string {
  // Must be listed exactly as an allowed callback URL on the app client.
  return `${window.location.origin}/`;
}

function base64Url(bytes: ArrayBuffer | Uint8Array): string {
  const data = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let text = "";
  data.forEach((byte) => (text += String.fromCharCode(byte)));
  return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function randomString(bytes = 32): string {
  return base64Url(crypto.getRandomValues(new Uint8Array(bytes)));
}

function loadTokens(): Tokens | null {
  try {
    const raw = sessionStorage.getItem(TOKENS);
    return raw ? (JSON.parse(raw) as Tokens) : null;
  } catch {
    return null;
  }
}

function saveTokens(body: { access_token: string; refresh_token?: string; expires_in: number }, keepRefresh?: string | null) {
  const tokens: Tokens = {
    access: body.access_token,
    // Cognito does not return a new refresh token when refreshing.
    refresh: body.refresh_token ?? keepRefresh ?? null,
    expiresAt: Date.now() + body.expires_in * 1000,
  };
  sessionStorage.setItem(TOKENS, JSON.stringify(tokens));
}

async function tokenRequest(config: AuthConfig, params: Record<string, string>) {
  const response = await fetch(`${config.domain.replace(/\/$/, "")}/oauth2/token`, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ client_id: config.client_id, ...params }),
  });
  if (!response.ok) throw new SignInRequired("Your session has expired. Please sign in again.");
  return response.json() as Promise<{
    access_token: string;
    refresh_token?: string;
    expires_in: number;
  }>;
}

export class Auth {
  private refreshing: Promise<string> | null = null;

  constructor(readonly config: AuthConfig) {}

  /** True when the page can call the API without signing in first. */
  get signedIn(): boolean {
    if (this.config.mode === "dev") return Boolean(localStorage.getItem(DEV_USER));
    return loadTokens() !== null;
  }

  /** Who is signed in, for display only. The API never trusts this value. */
  get displayName(): string | null {
    if (this.config.mode === "dev") return localStorage.getItem(DEV_USER);
    const tokens = loadTokens();
    if (!tokens) return null;
    try {
      const payload = tokens.access.split(".")[1].replace(/-/g, "+").replace(/_/g, "/");
      const claims = JSON.parse(atob(payload)) as { username?: string; sub?: string };
      return claims.username ?? claims.sub ?? null;
    } catch {
      return null;
    }
  }

  /** Starts sign-in. In cognito mode this leaves the page. */
  async signIn(devUser?: string): Promise<void> {
    if (this.config.mode === "dev") {
      const name = (devUser ?? "").trim();
      if (!/^[A-Za-z0-9-]{1,128}$/.test(name)) {
        throw new Error("Use letters, digits and dashes only.");
      }
      localStorage.setItem(DEV_USER, name);
      return;
    }
    const verifier = randomString(48);
    const state = randomString(16);
    const challenge = base64Url(
      await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier)),
    );
    sessionStorage.setItem(PENDING, JSON.stringify({ verifier, state }));
    const query = new URLSearchParams({
      response_type: "code",
      client_id: this.config.client_id,
      redirect_uri: redirectUri(),
      scope: SCOPES,
      state,
      code_challenge_method: "S256",
      code_challenge: challenge,
    });
    window.location.assign(`${this.config.domain.replace(/\/$/, "")}/oauth2/authorize?${query}`);
  }

  /**
   * Finishes sign-in when Cognito sends the browser back with ?code=…&state=….
   * Returns an error message to show, or null.
   */
  async completeSignIn(): Promise<string | null> {
    if (this.config.mode !== "cognito") return null;
    const url = new URL(window.location.href);
    const code = url.searchParams.get("code");
    const error = url.searchParams.get("error");
    if (!code && !error) return null;
    // Remove the code from the address bar and history before anything else.
    window.history.replaceState(null, "", url.pathname);
    const pending = sessionStorage.getItem(PENDING);
    sessionStorage.removeItem(PENDING);
    if (error) return "Sign-in was cancelled or failed. Please try again.";
    let saved: { verifier: string; state: string } | null = null;
    try {
      saved = pending ? JSON.parse(pending) : null;
    } catch {
      saved = null;
    }
    if (!saved || saved.state !== url.searchParams.get("state")) {
      return "Sign-in could not be verified. Please try again.";
    }
    try {
      saveTokens(
        await tokenRequest(this.config, {
          grant_type: "authorization_code",
          code: code!,
          redirect_uri: redirectUri(),
          code_verifier: saved.verifier,
        }),
      );
    } catch {
      return "Sign-in failed. Please try again.";
    }
    return null;
  }

  /** Headers for an API call. Throws SignInRequired when there is no session. */
  async headers(): Promise<Record<string, string>> {
    if (this.config.mode === "dev") {
      const user = localStorage.getItem(DEV_USER);
      if (!user) throw new SignInRequired();
      return { "X-Dev-User": user };
    }
    return { Authorization: `Bearer ${await this.accessToken()}` };
  }

  private async accessToken(): Promise<string> {
    const tokens = loadTokens();
    if (!tokens) throw new SignInRequired();
    if (tokens.expiresAt - EARLY_MS > Date.now()) return tokens.access;
    if (!tokens.refresh) {
      this.forget();
      throw new SignInRequired("Your session has expired. Please sign in again.");
    }
    // One refresh at a time, however many requests are waiting for it.
    this.refreshing ??= tokenRequest(this.config, {
      grant_type: "refresh_token",
      refresh_token: tokens.refresh,
    })
      .then((body) => {
        saveTokens(body, tokens.refresh);
        return body.access_token;
      })
      .catch((error) => {
        this.forget();
        throw error;
      })
      .finally(() => {
        this.refreshing = null;
      });
    return this.refreshing;
  }

  /** Drops the local session without leaving the page. */
  forget(): void {
    sessionStorage.removeItem(TOKENS);
    localStorage.removeItem(DEV_USER);
  }

  /** Signs out here and, in cognito mode, of the managed login too. */
  signOut(): void {
    this.forget();
    if (this.config.mode === "cognito") {
      const query = new URLSearchParams({
        client_id: this.config.client_id,
        // Must be listed exactly as an allowed sign-out URL on the app client.
        logout_uri: redirectUri(),
      });
      window.location.assign(`${this.config.domain.replace(/\/$/, "")}/logout?${query}`);
    }
  }
}
