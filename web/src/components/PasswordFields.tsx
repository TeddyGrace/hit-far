import { useState } from "react";

// Mirrors the server's rule (auth.password_problem).
export const MIN_PASSWORD = 8;

export function passwordsReady(password: string, confirm: string): boolean {
  return password.length >= MIN_PASSWORD && password === confirm;
}

/** A new password and its confirmation. The rule shows before you type and ticks off as it's met;
 * the second box says live whether the two match. */
export default function PasswordFields({ password, confirm, onPassword, onConfirm, label = "Password" }: {
  password: string;
  confirm: string;
  onPassword: (v: string) => void;
  onConfirm: (v: string) => void;
  label?: string;
}) {
  const [show, setShow] = useState(false);
  const longEnough = password.length >= MIN_PASSWORD;
  const matchState = !confirm ? "empty" : password === confirm ? "match" : password.startsWith(confirm) ? "typing" : "mismatch";

  return (
    <>
      <label className="field">
        <span className="field-label">{label}</span>
        <span className="password-row">
          <input type={show ? "text" : "password"} autoComplete="new-password" value={password}
            aria-describedby="password-rules" onChange={(e) => onPassword(e.target.value)} />
          <button type="button" className="show-password" aria-pressed={show} onClick={() => setShow((s) => !s)}>
            {show ? "Hide" : "Show"}
          </button>
        </span>
        <ul className="rules" id="password-rules">
          <li className={longEnough ? "met" : ""}>
            <span className="tick" aria-hidden="true">{longEnough ? "✓" : "○"}</span>
            At least {MIN_PASSWORD} characters
            {password.length > 0 && !longEnough && <span className="muted"> ({password.length} so far)</span>}
          </li>
        </ul>
      </label>

      <label className="field">
        <span className="field-label">{label} again</span>
        <input type={show ? "text" : "password"} autoComplete="new-password" value={confirm}
          aria-invalid={matchState === "mismatch"} aria-describedby="password-match"
          onChange={(e) => onConfirm(e.target.value)} />
        <span id="password-match" aria-live="polite"
          className={`field-hint ${matchState === "match" ? "ok" : matchState === "mismatch" ? "error" : ""}`}>
          {matchState === "match"
            ? "✓ Passwords match"
            : matchState === "mismatch"
              ? "✗ Passwords don't match yet"
              : "Type it again to make sure there's no typo."}
        </span>
      </label>
    </>
  );
}
