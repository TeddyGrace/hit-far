import { FormEvent, KeyboardEvent, ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { api, Diagnosis, EventType, FaultInfo, Labeler, ProposedFault, ShotOutcome, Verdict } from "../api";
import { canFollowUp, chatTurns, tagNote } from "../lib/chat";

interface Props {
  swingId: string;
  eventFrames: Partial<Record<EventType, number>>;
  refreshKey: string; // changes when events/metrics change -> refetch (stale flags)
  onSeek: (frame: number) => void;
  /** The swing's current shot tags, to tell whether the chat's tags can still be undone. */
  outcome: ShotOutcome | null;
  /** The chat set or undid shot tags: reload them. */
  onTagsChanged: () => void;
  /** Take the golfer to the tag chips. */
  onEditTags: () => void;
}

const VERDICTS: { value: Verdict; label: string }[] = [
  { value: "confirmed", label: "Confirm" },
  { value: "rejected", label: "Reject" },
  { value: "unsure", label: "Unsure" },
];

const FRAME_REF = /\[frame (\d+)\]/g;

/** Render text with [frame N] turned into seek links. */
function withFrameLinks(text: string, onSeek: (f: number) => void, bad: number[] = []): ReactNode[] {
  const out: ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(FRAME_REF)) {
    const f = Number(m[1]);
    out.push(text.slice(last, m.index));
    out.push(
      bad.includes(f) ? (
        <span key={m.index} className="badge bad-badge" title="Frame is outside this clip">
          frame {f}?
        </span>
      ) : (
        <button key={m.index} className="link small" onClick={() => onSeek(f)}>
          frame {f}
        </button>
      ),
    );
    last = (m.index ?? 0) + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}

/** The swing page's chat: describe the problem, get a diagnosis, ask follow-ups about the same swing. */
export default function SwingChat({ swingId, eventFrames, refreshKey, onSeek, outcome, onTagsChanged, onEditTags }: Props) {
  const [catalog, setCatalog] = useState<FaultInfo[]>([]);
  const [history, setHistory] = useState<Diagnosis[]>([]);
  const [draft, setDraft] = useState("");
  const [pending, setPending] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [labeler, setLabeler] = useState<Labeler>("self");
  const [addFault, setAddFault] = useState("");
  const logRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    api.listFaults().then(setCatalog, () => {});
  }, []);

  useEffect(() => {
    api.listDiagnoses(swingId).then(setHistory, (e) => setError(e.message));
  }, [swingId, refreshKey]);

  const turns = useMemo(() => chatTurns(history), [history]);
  const followUp = canFollowUp(history);
  const titles = useMemo(() => Object.fromEntries(catalog.map((f) => [f.name, f])), [catalog]);
  const lastAnswered = [...turns].reverse().find((t) => t.dx.output)?.dx.id;

  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [turns.length, pending]);

  const replace = (d: Diagnosis) => setHistory((h) => h.map((x) => (x.id === d.id ? d : x)));

  async function send(fresh = false) {
    const text = draft.trim();
    if (pending != null || (!text && followUp && !fresh)) return;
    setPending(text || (fresh ? "Start over: review this swing" : "Review this swing"));
    setError(null);
    try {
      const d = await api.diagnose(swingId, text, fresh);
      setHistory((h) => [d, ...h]);
      setDraft("");
      if (d.outcome_change && Object.keys(d.outcome_change.set).length) onTagsChanged();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setPending(null);
    }
  }

  async function verdict(dx: Diagnosis, fault: string, v: Verdict | null) {
    try {
      replace(await api.setVerdict(dx.id, fault, v, labeler));
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function undoTags(dx: Diagnosis) {
    try {
      replace(await api.undoChatTags(dx.id));
      onTagsChanged();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  const verdictButtons = (dx: Diagnosis, fault: string) => {
    const mine = dx.verdicts[labeler] ?? {};
    return (
      <div className="verdicts">
        {VERDICTS.map((v) => (
          <button
            key={v.value}
            className={`small ${mine[fault] === v.value ? `on ${v.value}` : ""}`}
            onClick={() => verdict(dx, fault, mine[fault] === v.value ? null : v.value)}
          >
            {v.label}
          </button>
        ))}
      </div>
    );
  };

  const faultCard = (dx: Diagnosis, f: ProposedFault) => (
    <div key={f.fault} className="fault-card">
      <div className="fault-head">
        <strong title={titles[f.fault]?.description}>{titles[f.fault]?.title ?? f.fault}</strong>
        <div className="likelihood" title={`likelihood ${(f.likelihood * 100).toFixed(0)}%`}>
          <div style={{ width: `${f.likelihood * 100}%` }} />
        </div>
        <span className="muted small">{(f.likelihood * 100).toFixed(0)}%</span>
      </div>
      <p className="small">{withFrameLinks(f.explanation, onSeek)}</p>
      {f.visual_observation && (
        <p className="small muted">
          <em>Seen in frames:</em> {withFrameLinks(f.visual_observation, onSeek)}
        </p>
      )}
      <div className="chips">
        {f.evidence.map((e, i) => {
          const frame = e.event ? eventFrames[e.event as EventType] : undefined;
          const bad = f.unverified.some((u) => u.startsWith(`${e.metric}@${e.event ?? "swing"}`));
          return (
            <button
              key={i}
              className={`chip ${bad ? "bad" : ""}`}
              title={e.note}
              onClick={() => frame != null && onSeek(frame)}
            >
              {e.metric}
              {e.event ? `@${e.event}` : ""} = {e.value}
              {bad && " (unverified)"}
            </button>
          );
        })}
        {f.frames.map((fr) => (
          <button key={`f${fr}`} className="chip" onClick={() => onSeek(fr)}>
            frame {fr}
          </button>
        ))}
      </div>
      {f.unverified.length > 0 && (
        <p className="small error">Unverified citations: {f.unverified.join("; ")}</p>
      )}
      {verdictButtons(dx, f.fault)}
    </div>
  );

  const tags = (dx: Diagnosis) => {
    const note = tagNote(dx.outcome_change, outcome);
    if (!note) return null;
    return (
      <div className="chat-tags small">
        {note.set.length > 0 && (
          <div className="chat-tags-row">
            <span>
              {note.undone ? "Undid tags: " : "Tagged this shot: "}
              <strong>{note.set.join(" · ")}</strong>
            </span>
            {note.undoable && (
              <button className="small" onClick={() => undoTags(dx)}>
                Undo
              </button>
            )}
            {!note.undone && (
              <button className="small" onClick={onEditTags}>
                Edit
              </button>
            )}
          </div>
        )}
        {note.kept.map((k, i) => (
          <p key={i} className="muted">
            {k}
          </p>
        ))}
      </div>
    );
  };

  const reply = (dx: Diagnosis) => {
    if (dx.error) return <p className="error">Couldn't answer: {dx.error}</p>;
    const out = dx.output;
    if (!out) return null;
    const mine = dx.verdicts[labeler] ?? {};
    const proposed = new Set(out.faults.map((f) => f.fault));
    const extra = Object.keys(mine).filter((f) => !proposed.has(f));
    const paragraphs = out.narrative.split(/\n{2,}/).map((para, i) => (
      <p key={i} className="small">
        {withFrameLinks(para, onSeek, out.narrative_unverified_frames)}
      </p>
    ));
    const latest = dx.id === lastAnswered;
    return (
      <>
        {tags(dx)}
        <p>{withFrameLinks(out.summary, onSeek)}</p>
        {dx.kind === "followup" && paragraphs}
        {out.faults.map((f) => faultCard(dx, f))}
        {dx.kind !== "followup" && out.faults.length === 0 && <p className="muted small">No faults proposed.</p>}
        {extra.length > 0 && (
          <div className="fault-card">
            <strong className="small">Your additions</strong>
            {extra.map((f) => (
              <div key={f} className="fault-head">
                <span>{titles[f]?.title ?? f}</span>
                {verdictButtons(dx, f)}
              </div>
            ))}
          </div>
        )}
        {latest && (
          <div className="controls">
            <select value={addFault} onChange={(e) => setAddFault(e.target.value)}>
              <option value="">Add a fault the model missed…</option>
              {catalog
                .filter((f) => !proposed.has(f.name) && !mine[f.name])
                .map((f) => (
                  <option key={f.name} value={f.name}>
                    {f.title}
                    {f.assessable ? "" : " (not measurable yet)"}
                  </option>
                ))}
            </select>
            <button
              className="small"
              disabled={!addFault}
              onClick={() => {
                verdict(dx, addFault, "confirmed");
                setAddFault("");
              }}
            >
              Add as confirmed
            </button>
          </div>
        )}
        {out.cannot_assess.length > 0 && (
          <>
            <h3>Can't assess from this video</h3>
            <ul className="small">
              {out.cannot_assess.map((c, i) => (
                <li key={i}>
                  <strong>{c.topic}:</strong> {c.reason}
                </li>
              ))}
            </ul>
          </>
        )}
        {out.suggested_checks.length > 0 && (
          <>
            <h3>Suggested checks</h3>
            <ul className="small">
              {out.suggested_checks.map((c, i) => (
                <li key={i}>{c}</li>
              ))}
            </ul>
          </>
        )}
        {dx.kind !== "followup" && out.narrative && (
          <details>
            <summary className="small">Full explanation</summary>
            {paragraphs}
          </details>
        )}
      </>
    );
  };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      send();
    }
  };

  const latestStale = turns.length > 0 && turns[turns.length - 1].dx.stale;

  return (
    <section className="chat-panel" aria-label="Swing chat">
      <div className="chat-head">
        <h2>Ask about this swing</h2>
        <label className="inline small">
          Labeling as
          <select value={labeler} onChange={(e) => setLabeler(e.target.value as Labeler)}>
            <option value="self">me</option>
            <option value="instructor">instructor</option>
          </select>
        </label>
      </div>
      <div className="chat-log" ref={logRef}>
        {turns.length === 0 && pending == null && (
          <p className="muted small chat-empty">
            Tell me what the ball did and what felt off, like "thin duck-hook, wrists felt flippy". I'll look at the
            swing, point to the frames, and tag the shot from what you say.
          </p>
        )}
        {turns.map(({ dx, restart }) => (
          <div key={dx.id} className="chat-turn">
            {restart && <div className="chat-divider small muted">New diagnosis</div>}
            <div className="bubble user">{dx.symptom_text?.trim() || "Review this swing"}</div>
            <div className="bubble assistant">
              {reply(dx)}
              <p className="muted small chat-meta">
                {new Date(dx.created_at).toLocaleString()} · {dx.served_model ?? dx.model?.name}
              </p>
            </div>
          </div>
        ))}
        {pending != null && (
          <div className="chat-turn">
            <div className="bubble user">{pending}</div>
            <div className="bubble assistant muted small">Looking at your swing… (up to a minute)</div>
          </div>
        )}
      </div>
      {latestStale && (
        <p className="chip busy">Events or metrics changed since this chat started. Start over to look again.</p>
      )}
      {error && <p className="error">{error}</p>}
      <form
        className="chat-composer"
        onSubmit={(e: FormEvent) => {
          e.preventDefault();
          send();
        }}
      >
        <textarea
          rows={2}
          placeholder={followUp ? "Ask a follow-up about this swing…" : "What's happening? e.g. thin duck-hook with the driver"}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={onKey}
          maxLength={2000}
          aria-label="Message"
        />
        <div className="controls">
          <button type="submit" className="primary" disabled={pending != null || (followUp && !draft.trim())}>
            {pending != null ? "Thinking…" : followUp ? "Send" : "Diagnose"}
          </button>
          {followUp && (
            <button type="button" className="small" disabled={pending != null} onClick={() => send(true)}
              title="A fresh diagnosis with new key frames; the earlier chat stays above">
              Start over
            </button>
          )}
        </div>
      </form>
      <p className="muted small">Proposals only: your verdicts and tags become training data.</p>
    </section>
  );
}
