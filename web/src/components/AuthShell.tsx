import { ReactNode } from "react";

/** The frame around the signed-out pages (sign in, invite sign-up): the app's name and what it does,
 * then one card. */
export default function AuthShell({ children }: { children: ReactNode }) {
  return (
    <div className="auth">
      <div className="auth-brand">
        <div className="auth-name">hit-far</div>
        <div className="auth-tagline">Golf swing analysis that learns from your own swings</div>
      </div>
      <div className="card auth-card">{children}</div>
    </div>
  );
}

/** Server messages start lower-case ("the username 'x' is taken"); show them as sentences. */
export function sentence(msg: string): string {
  const s = msg.trim();
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}
