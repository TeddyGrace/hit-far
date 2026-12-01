import { FormEvent, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, ReviewSummary, SessionSummary } from "../api";
import { untaggedLine } from "../lib/review";

function todayLocal(): string {
  const d = new Date();
  d.setMinutes(d.getMinutes() - d.getTimezoneOffset());
  return d.toISOString().slice(0, 10);
}

export default function Sessions() {
  const [sessions, setSessions] = useState<SessionSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [date, setDate] = useState(todayLocal());
  const [name, setName] = useState("");
  const [location, setLocation] = useState("");
  const [club, setClub] = useState("");
  const [notes, setNotes] = useState("");
  const navigate = useNavigate();

  const [untagged, setUntagged] = useState<ReviewSummary["untagged"] | null>(null);

  useEffect(() => {
    api.listSessions().then(setSessions, (e) => setError(e.message));
    api.getReview().then((r) => setUntagged(r.untagged), () => {});
  }, []);

  async function create(e: FormEvent) {
    e.preventDefault();
    try {
      const s = await api.createSession({
        recorded_at: new Date(`${date}T12:00:00`).toISOString(),
        name: name || null,
        location: location || null,
        club_used: club || null,
        notes: notes || null,
      });
      navigate(`/sessions/${s.id}`);
    } catch (err) {
      setError((err as Error).message);
    }
  }

  return (
    <>
      <h1>Sessions</h1>
      {error && <p className="error">{error}</p>}
      {untagged && untagged.count > 0 && (
        <p className="nudge">
          <Link to="/review#untagged">{untaggedLine(untagged)}</Link>
        </p>
      )}
      <form className="card row-form" onSubmit={create}>
        <label>
          Date
          <input type="date" value={date} onChange={(e) => setDate(e.target.value)} required />
        </label>
        <label>
          Name
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Tuesday range" />
        </label>
        <label>
          Location
          <input value={location} onChange={(e) => setLocation(e.target.value)} placeholder="Range, sim, course…" />
        </label>
        <label>
          Club
          <input value={club} onChange={(e) => setClub(e.target.value)} placeholder="7i" />
        </label>
        <label className="grow">
          Notes
          <input value={notes} onChange={(e) => setNotes(e.target.value)} />
        </label>
        <button type="submit">New session</button>
      </form>

      {sessions === null ? (
        <p className="muted">Loading…</p>
      ) : sessions.length === 0 ? (
        <section className="card welcome">
          <h2>Welcome to hit-far</h2>
          <p className="muted small">Three steps to your first analysis:</p>
          <ol>
            <li>
              Check which hand you swing with on your <Link to="/account">Account</Link> page. It starts as
              right-handed.
            </li>
            <li>Make a session above (today's range visit, say), then upload face-on videos of your swings to it.</li>
            <li>
              Tag where each shot went with one tap. After enough tagged swings, hit-far shows what in your swing goes
              with your misses on the Analysis page.
            </li>
          </ol>
        </section>
      ) : (
        <div className="table-wrap"><table className="table stack">
          <thead>
            <tr>
              <th>Date</th>
              <th>Name</th>
              <th>Location</th>
              <th>Club</th>
              <th>Videos</th>
              <th>Swings</th>
              <th>Notes</th>
            </tr>
          </thead>
          <tbody>
            {sessions.map((s) => (
              <tr key={s.id}>
                <td className="stack-title">
                  <Link to={`/sessions/${s.id}`}>{new Date(s.recorded_at).toLocaleDateString()}</Link>
                </td>
                <td data-label="Name">{s.name ?? "—"}</td>
                <td data-label="Location">{s.location ?? "—"}</td>
                <td data-label="Club">{s.club_used ?? "—"}</td>
                <td data-label="Videos">{s.num_videos}</td>
                <td data-label="Swings">{s.num_swings}</td>
                <td className="muted" data-label="Notes">{s.notes}</td>
              </tr>
            ))}
          </tbody>
        </table></div>
      )}
    </>
  );
}
