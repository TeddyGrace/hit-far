import { FormEvent, useEffect, useState } from "react";
import { api, ApiError, Me } from "../api";
import AuthShell, { sentence } from "../components/AuthShell";

/** The invite link's token, from `/join#<token>`. It lives in the fragment so it never reaches a
 * server or proxy log; the page sends it in a request body instead. On /join with no token this
 * returns "" so the page can say the link is incomplete rather than show the sign-in form. */
export function inviteToken(): string | null {
  if (window.location.pathname !== "/join") return null;
  return window.location.hash.replace(/^#/, "").trim();
}

function leaveJoinPage() {
  window.history.replaceState(null, "", "/");
}

// Mirrors the server's rules (auth.username_problem / password_problem) so mistakes show while typing.
const USERNAME_RE = /^[a-z0-9][a-z0-9._-]{0,49}$/;
const MIN_PASSWORD = 8;

function usernameHint(raw: string): string | null {
  const name = raw.trim().toLowerCase();
  if (!name) return null;
  if (name.length > 50) return "Use 50 characters or fewer.";
  if (/^[._-]/.test(name)) return "Start with a letter or number.";
  if (!USERNAME_RE.test(name)) return "Use only letters, numbers, dots, dashes or underscores (no spaces).";
  return null;
}

/** Sign-up from an invite: pick a username and password, then you're signed in. */
export default function Join({ token, me, onJoined, onLogout }: {
  token: string;
  me: Me | null;
  onJoined: (me: Me) => void;
  onLogout: () => Promise<void>;
}) {
  const [state, setState] = useState<"checking" | "ok" | "bad">(token ? "checking" : "bad");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [usernameError, setUsernameError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!token || me) return;
    api.checkInvite(token).then(() => setState("ok"), () => setState("bad"));
  }, [token, me]);

  const nameHint = usernameHint(username);
  const shortPassword = password.length > 0 && password.length < MIN_PASSWORD;

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (nameHint || password.length < MIN_PASSWORD) return;
    setBusy(true);
    setError(null);
    setUsernameError(null);
    try {
      const joined = await api.acceptInvite(token, username.trim(), password);
      leaveJoinPage();
      onJoined(joined);
    } catch (err) {
      const status = err instanceof ApiError ? err.status : 0;
      if (status === 409) setUsernameError("That username is taken. Try another one.");
      else if (status === 404) setState("bad");
      else setError(sentence((err as Error).message));
    } finally {
      setBusy(false);
    }
  }

  if (me) {
    return (
      <AuthShell>
        <h1>You're already signed in</h1>
        <p>
          You're signed in as <strong>{me.username}</strong>. This invite link is for someone new to make their own
          account.
        </p>
        <p className="muted small">To use it yourself on this device, sign out first.</p>
        <div className="auth-actions">
          <button className="primary" onClick={() => { leaveJoinPage(); onJoined(me); }}>
            Go to my sessions
          </button>
          <button onClick={onLogout}>Sign out and use this invite</button>
        </div>
      </AuthShell>
    );
  }

  if (state === "checking") {
    return (
      <AuthShell>
        <p className="muted" aria-live="polite">Checking your invite link…</p>
      </AuthShell>
    );
  }

  if (state === "bad") {
    return (
      <AuthShell>
        <h1>This invite link doesn't work</h1>
        <p>
          {token
            ? "It may have been used already, cancelled, or it expired (links last 7 days)."
            : "The link looks incomplete. Make sure you copied all of it."}
        </p>
        <p className="muted small">Ask the person who sent it for a new one.</p>
        <div className="auth-actions">
          <a className="button" href="/" onClick={leaveJoinPage}>Go to sign in</a>
        </div>
      </AuthShell>
    );
  }

  return (
    <AuthShell>
      <form onSubmit={submit} className="auth-form" noValidate>
        <h1>Create your account</h1>
        <p className="muted">
          You've been invited to hit-far. Upload videos of your swing, tag where each shot went, and it learns what
          in your swing causes your misses. Your swings are private to you.
        </p>

        <label className="field">
          <span className="field-label">Username</span>
          <input autoFocus autoCapitalize="none" autoCorrect="off" spellCheck={false} autoComplete="username"
            value={username} aria-invalid={!!(nameHint || usernameError)}
            onChange={(e) => { setUsername(e.target.value); setUsernameError(null); }} />
          <span className={`field-hint ${nameHint || usernameError ? "error" : ""}`}>
            {usernameError ?? nameHint ?? "You'll sign in with this. Letters, numbers, dots, dashes or underscores."}
          </span>
        </label>

        <label className="field">
          <span className="field-label">Password</span>
          <span className="password-row">
            <input type={showPassword ? "text" : "password"} autoComplete="new-password" value={password}
              aria-invalid={shortPassword} onChange={(e) => setPassword(e.target.value)} />
            <button type="button" className="show-password" aria-pressed={showPassword}
              onClick={() => setShowPassword((s) => !s)}>
              {showPassword ? "Hide" : "Show"}
            </button>
          </span>
          <span className={`field-hint ${shortPassword ? "error" : ""}`}>
            {shortPassword
              ? `${MIN_PASSWORD - password.length} more character${MIN_PASSWORD - password.length === 1 ? "" : "s"} needed.`
              : `At least ${MIN_PASSWORD} characters.`}
          </span>
        </label>

        {error && <p className="error" role="alert">{error}</p>}
        <button type="submit" disabled={busy || !username.trim() || !!nameHint || password.length < MIN_PASSWORD}>
          {busy ? "Creating your account…" : "Create account"}
        </button>
        <p className="muted small auth-foot">
          Already have an account? <a href="/" onClick={leaveJoinPage}>Sign in</a>
        </p>
      </form>
    </AuthShell>
  );
}
