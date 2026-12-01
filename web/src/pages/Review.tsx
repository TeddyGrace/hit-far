import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, ReviewSummary } from "../api";
import { untaggedLine } from "../lib/review";

/** Swings the models weren't sure about, plus today's untagged swings. Outcome tags are never guessed. */
export default function Review({ onChange }: { onChange?: () => void }) {
  const [data, setData] = useState<ReviewSummary | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = () => api.getReview().then(setData, (e) => setError(String(e.message ?? e)));
  useEffect(() => {
    load();
  }, []);

  const acceptAll = async () => {
    setBusy(true);
    try {
      await api.acceptAllReview();
      await load();
      onChange?.();
    } catch (e) {
      setError(String((e as Error).message ?? e));
    } finally {
      setBusy(false);
    }
  };

  if (data === null) return <p className="muted">{error ?? "Loading…"}</p>;
  return (
    <>
      <h1>Review</h1>
      {error && <p className="error">{error}</p>}

      {data.untagged.count > 0 && (
        <section className="card" id="untagged">
          <h2>{untaggedLine(data.untagged)}</h2>
          <p className="muted small">Tag what each ball did. Untagged swings stay out of your outcome models.</p>
          <ul className="review-list">
            {data.untagged.swings.map((s) => (
              <li key={s.swing_id}>
                <Link to={`/swings/${s.swing_id}`}>{s.name}</Link>
                {s.session_name && <span className="muted small"> · {s.session_name}</span>}
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="card">
        <h2>
          {data.count === 0 ? "Nothing to check" : `${data.count} swing${data.count === 1 ? "" : "s"} to check`}
        </h2>
        {data.count === 0 ? (
          <p className="muted small">Everything the models were sure of was accepted automatically.</p>
        ) : (
          <>
            <p className="muted small">
              The models weren't sure about these. Open one to fix it, or accept the rest as the models have them.
            </p>
            <ul className="review-list">
              {data.swings.map((s) => (
                <li key={s.swing_id}>
                  <Link to={`/swings/${s.swing_id}`}>{s.name}</Link>
                  {s.session_name && <span className="muted small"> · {s.session_name}</span>}
                  <div className="muted small">{s.reasons.join(" · ")}</div>
                </li>
              ))}
            </ul>
            <button onClick={acceptAll} disabled={busy}>
              {busy ? "Accepting…" : "Accept the rest"}
            </button>
          </>
        )}
      </section>
    </>
  );
}
