import { FormEvent, useEffect, useState } from "react";
import { api, Me } from "../api";

/** The invite link's token, from `/join#<token>`. It lives in the fragment so it never reaches a
 * server or proxy log; the page sends it in a request body instead. */
export function inviteToken(): string | null {
  if (window.location.pathname !== "/join") return null;
  const t = window.location.hash.replace(/^#/, "").trim();
  return t || null;
}

function leaveJoinPage() {
  window.history.replaceState(null, "", "/");
}

/** Sign-up from an invite: pick a username and password, then you're signed in. */
export default function Join({ token, me, onJoined, onLogout }: {
  token: string;
  me: Me | null;
  onJoined: (me: Me) => void;
  onLogout: () => Promise<void>;
}) {
  const [state, setState] = useState<"checking" | "ok" | "bad">("checking");
  const [error, setError] = useState<string | null>(null);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [again, setAgain] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.checkInvite(token).then(
      () => setState("ok"),
      (e) => {
        setState("bad");
        setError((e as Error).message);
      },
    );
  }, [token]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (password !== again) {
      setError("The two passwords don't match.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const joined = await api.acceptInvite(token, username, password);
      leaveJoinPage();
      onJoined(joined);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  if (me) {
    return (
      <div className="login">
        <div className="card join">
          <h1>hit-far</h1>
          <p>
            You're signed in as <strong>{me.username}</strong>. This invite is for someone new; sign out to create
            another account with it.
          </p>
          <button onClick={onLogout}>Sign out and use this invite</button>
          <button className="link" onClick={() => { leaveJoinPage(); onJoined(me); }}>
            Keep me signed in
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="login">
      <form onSubmit={submit} className="card">
        <h1>hit-far</h1>
        {state === "checking" && <p className="muted">Checking your invite…</p>}
        {state === "bad" && (
          <>
            <p className="error">{error}</p>
            <a href="/">Go to sign in</a>
          </>
        )}
        {state === "ok" && (
          <>
            <p className="muted small">
              You've been invited. Pick a username and password. Your swings are private to you.
            </p>
            <label>
              Username
              <input autoFocus autoCapitalize="none" autoComplete="username" value={username}
                placeholder="letters, digits, . _ -" onChange={(e) => setUsername(e.target.value)} />
            </label>
            <label>
              Password
              <input type="password" autoComplete="new-password" value={password} placeholder="at least 8 characters"
                onChange={(e) => setPassword(e.target.value)} />
            </label>
            <label>
              Password again
              <input type="password" autoComplete="new-password" value={again}
                onChange={(e) => setAgain(e.target.value)} />
            </label>
            {error && <p className="error">{error}</p>}
            <button type="submit" disabled={busy || !username.trim() || password.length < 8 || !again}>
              {busy ? "Creating your account…" : "Create account"}
            </button>
          </>
        )}
      </form>
    </div>
  );
}
