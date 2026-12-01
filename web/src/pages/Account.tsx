import { FormEvent, useState } from "react";
import { api, Handedness, Me } from "../api";
import { sentence } from "../components/AuthShell";
import PasswordFields, { passwordsReady } from "../components/PasswordFields";
import { useUi } from "../components/ui";

/** Your own account: the hand you swing with, and your password. */
export default function Account({ me, onChange }: { me: Me; onChange: (me: Me) => void }) {
  const ui = useUi();
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [again, setAgain] = useState("");
  const [pwError, setPwError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function pickHand(h: Handedness) {
    if (h === me.handedness) return;
    const ok = await ui.confirm({
      title: `Switch to ${h}-handed?`,
      body: "Events and metrics depend on your lead side, so every one of your swings is re-analysed, then your outcome models retrain. That runs in the background.",
      confirmLabel: "Switch",
    });
    if (!ok) return;
    try {
      const r = await api.setHandedness(h);
      onChange(r);
      ui.toast(r.swings_queued ? `Now ${h}-handed. Re-analysing ${r.swings_queued} swings.` : `Now ${h}-handed.`);
    } catch (e) {
      ui.toast((e as Error).message, "error");
    }
  }

  async function changePassword(e: FormEvent) {
    e.preventDefault();
    if (!passwordsReady(next, again)) return;
    setBusy(true);
    setPwError(null);
    try {
      onChange(await api.changePassword(current, next));
      setCurrent("");
      setNext("");
      setAgain("");
      ui.toast("Password changed. Other browsers signed in as you are now signed out.");
    } catch (err) {
      setPwError(sentence((err as Error).message));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <h1>Account</h1>
      <p className="muted">
        Signed in as <strong>{me.username}</strong>
        {me.is_admin && <span className="chip ok"> admin</span>}
      </p>

      <section className="card">
        <h2>Which hand do you swing with?</h2>
        <p className="small muted">This sets your lead side for events, metrics and your outcome models.</p>
        <div className="controls" role="radiogroup" aria-label="Handedness">
          {(["right", "left"] as const).map((h) => (
            <button key={h} role="radio" aria-checked={me.handedness === h}
              className={`chip outcome ${me.handedness === h ? "on" : ""}`} onClick={() => pickHand(h)}>
              {h === "right" ? "Right-handed" : "Left-handed"}
            </button>
          ))}
        </div>
      </section>

      <form className="card account-form" onSubmit={changePassword}>
        <h2>Change password</h2>
        <label className="field">
          <span className="field-label">Current password</span>
          <input type="password" autoComplete="current-password" value={current}
            onChange={(e) => setCurrent(e.target.value)} />
        </label>
        <PasswordFields label="New password" password={next} confirm={again} onPassword={setNext} onConfirm={setAgain} />
        {pwError && <p className="error">{pwError}</p>}
        <button type="submit" disabled={busy || !current || !passwordsReady(next, again)}>
          {busy ? "Changing…" : "Change password"}
        </button>
      </form>
    </div>
  );
}
