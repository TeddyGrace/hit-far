import { FormEvent, useState } from "react";
import { api, ApiError, Me } from "../api";
import AuthShell, { sentence } from "../components/AuthShell";

export default function Login({ onLogin }: { onLogin: (me: Me) => void }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      onLogin(await api.login(username, password));
    } catch (err) {
      setError(err instanceof ApiError && err.status === 401
        ? "That username and password don't match. Usernames aren't case-sensitive."
        : sentence((err as Error).message));
    } finally {
      setBusy(false);
    }
  }

  return (
    <AuthShell>
      <form onSubmit={submit} className="auth-form">
        <h1>Sign in</h1>
        <label className="field">
          <span className="field-label">Username</span>
          <input autoFocus autoCapitalize="none" autoCorrect="off" spellCheck={false} autoComplete="username"
            value={username} onChange={(e) => setUsername(e.target.value)} />
        </label>
        <label className="field">
          <span className="field-label">Password</span>
          <input type="password" autoComplete="current-password" value={password}
            onChange={(e) => setPassword(e.target.value)} />
        </label>
        {error && <p className="error" role="alert">{error}</p>}
        <button type="submit" disabled={busy || !username || !password}>
          {busy ? "Signing in…" : "Sign in"}
        </button>
        <p className="muted small auth-foot">New here? Ask the person who runs hit-far for an invite link.</p>
      </form>
    </AuthShell>
  );
}
