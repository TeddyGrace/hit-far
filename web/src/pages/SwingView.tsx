import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  api, ClubFrames, EVENT_LABELS, EVENT_TYPES, EventType, OutcomesSummary, PoseFrames, Prediction, ShotOutcome,
  SwingDetail,
} from "../api";
import EventTimeline, { REVIEW_THRESHOLD } from "../components/EventTimeline";
import MetricsTable from "../components/MetricsTable";
import OutcomeChips from "../components/OutcomeChips";
import SwingChat from "../components/SwingChat";
import Takeaway from "../components/Takeaway";
import VideoOverlay from "../components/VideoOverlay";
import { WhatIfList } from "./Analysis";

const RATES = [1, 0.5, 0.25, 0.1];
const DETAILS_KEY = "hitfar.swingDetailsOpen";

function readDetailsOpen(): boolean {
  try {
    return window.localStorage.getItem(DETAILS_KEY) === "1";
  } catch {
    return false;
  }
}

/** Swing title; double-click to rename (Enter or blur saves, Escape cancels). */
function SwingName({ name, onRename }: { name: string; onRename: (name: string) => Promise<void> }) {
  const [draft, setDraft] = useState<string | null>(null);
  const done = useRef(false);

  const finish = async (save: boolean) => {
    if (done.current || draft == null) return;
    done.current = true;
    const next = draft.trim();
    if (save && next && next !== name) await onRename(next);
    setDraft(null);
  };

  if (draft == null) {
    return (
      <h1
        className="swing-name"
        title="Double-click to rename"
        onDoubleClick={() => {
          done.current = false;
          setDraft(name);
        }}
      >
        {name}
      </h1>
    );
  }
  return (
    <input
      className="swing-name-input"
      autoFocus
      maxLength={300}
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onFocus={(e) => e.target.select()}
      onBlur={() => finish(true)}
      onKeyDown={(e) => {
        if (e.key === "Enter") finish(true);
        else if (e.key === "Escape") finish(false);
      }}
    />
  );
}

/** Jumps to the next swing in this session that has no shape tagged yet. */
function NextUntagged({ sessionId, swingId }: { sessionId: string; swingId: string }) {
  const navigate = useNavigate();
  const [busy, setBusy] = useState(false);
  const [none, setNone] = useState(false);
  async function go() {
    setBusy(true);
    setNone(false);
    try {
      const s = await api.getSession(sessionId);
      const swings = s.videos.filter((v) => v.swing_id);
      const i = swings.findIndex((v) => v.swing_id === swingId);
      const after = [...swings.slice(i + 1), ...swings.slice(0, Math.max(i, 0))];
      const next = after.find((v) => v.swing_id !== swingId && !v.outcome?.shape);
      if (next?.swing_id) navigate(`/swings/${next.swing_id}`);
      else setNone(true);
    } catch {
      setNone(true);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="next-bar">
      <button className="primary" onClick={go} disabled={busy}>Next untagged swing →</button>
      {none && <span className="muted small">No other untagged swings in this session.</span>}
    </div>
  );
}

export default function SwingView() {
  const { id } = useParams<{ id: string }>();
  const [swing, setSwing] = useState<SwingDetail | null>(null);
  const [pose, setPose] = useState<PoseFrames | null>(null);
  const [predictions, setPredictions] = useState<Prediction[] | null>(null);
  const [summary, setSummary] = useState<OutcomesSummary | null>(null);
  const [detailsOpen, setDetailsOpen] = useState(readDetailsOpen);
  const [club, setClub] = useState<ClubFrames | null>(null);
  const [showClub, setShowClub] = useState(true);
  const [picking, setPicking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [frame, setFrame] = useState(0);
  const [rate, setRate] = useState(0.25);
  const [playing, setPlaying] = useState(false);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [saving, setSaving] = useState(false);
  // Bumped when the chat sets or undoes tags, so the tag chips reload from the swing.
  const [tagsRev, setTagsRev] = useState(0);
  const tagsRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  // Presigned URLs change on every response; pin the first one per video so the <video> doesn't reload.
  const [src, setSrc] = useState<{ videoId: string; url: string } | null>(null);

  useEffect(() => {
    if (!id) return;
    api.getSwing(id).then(setSwing, (e) => setError(e.message));
    api.getPose(id).then(setPose, () => setPose(null));
    api.swingPredictions(id).then(setPredictions, () => setPredictions(null));
    api.outcomesSummary().then(setSummary, () => setSummary(null));
    api.getClub(id).then(setClub, () => setClub(null));
  }, [id]);

  // Tagging changes the counts toward the first model; refresh the takeaway.
  const onTagged = useCallback(
    (o?: ShotOutcome | null) => {
      if (o !== undefined) setSwing((s) => (s ? { ...s, outcome: o } : s));
      api.outcomesSummary().then(setSummary, () => {});
      if (id) api.swingPredictions(id).then(setPredictions, () => {});
    },
    [id],
  );

  // The chat tagged the shot (or undid it): reload the tags and show them.
  const onChatTags = useCallback(async () => {
    if (!id) return;
    try {
      const s = await api.getSwing(id);
      setSwing((cur) => (cur ? { ...cur, outcome: s.outcome } : s));
      setTagsRev((n) => n + 1);
      onTagged();
    } catch (e) {
      setError((e as Error).message);
    }
  }, [id, onTagged]);

  const editTags = useCallback(() => {
    const el = tagsRef.current;
    if (!el) return;
    el.scrollIntoView({ behavior: "smooth", block: "center" });
    el.classList.remove("flash");
    void el.offsetWidth; // restart the highlight
    el.classList.add("flash");
  }, []);

  const setShaft = useCallback(
    async (f: number, angle: number | null, clubhead: [number, number] | null = null, confirm = false) => {
      if (!id) return;
      setSaving(true);
      try {
        setSwing(await (confirm ? api.confirmClub(id, f) : api.correctClub(id, f, angle, clubhead)));
        setClub(await api.getClub(id));
      } catch (e) {
        setError((e as Error).message);
      } finally {
        setSaving(false);
        setPicking(false);
      }
    },
    [id],
  );

  useEffect(() => {
    const url = swing?.video.playback_url;
    if (swing && url && src?.videoId !== swing.video.id) setSrc({ videoId: swing.video.id, url });
  }, [swing, src]);

  const fps = swing?.video.fps ?? 30;
  const numFrames = swing?.video.num_frames ?? 1;

  const seek = useCallback(
    (f: number) => {
      const v = videoRef.current;
      if (!v) return;
      const clamped = Math.max(0, Math.min(numFrames - 1, f));
      v.pause();
      v.currentTime = (clamped + 0.5) / fps; // mid-frame: robust to rounding
      setFrame(clamped);
    },
    [fps, numFrames],
  );

  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    v.playbackRate = rate;
    const on = () => setPlaying(true);
    const off = () => setPlaying(false);
    v.addEventListener("play", on);
    v.addEventListener("pause", off);
    return () => {
      v.removeEventListener("play", on);
      v.removeEventListener("pause", off);
    };
  }, [rate, src]);

  const correct = useCallback(
    async (event: EventType, f: number | null) => {
      if (!id) return;
      setSaving(true);
      try {
        setSwing(await api.correctEvent(id, event, f));
      } catch (e) {
        setError((e as Error).message);
      } finally {
        setSaving(false);
      }
    },
    [id],
  );

  const eventFrames = useMemo(() => {
    const m: Partial<Record<EventType, number>> = {};
    swing?.events.forEach((e) => (m[e.event_type] = e.frame_index));
    return m;
  }, [swing]);

  // Keyboard: ←/→ step (shift = 10), space play/pause, 1–8 jump to event, shift+1–8 set event here.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes((e.target as HTMLElement).tagName)) return;
      const v = videoRef.current;
      if (!v) return;
      const step = e.shiftKey ? 10 : 1;
      if (e.key === "ArrowRight" || e.key === ".") {
        e.preventDefault();
        seek(frame + step);
      } else if (e.key === "ArrowLeft" || e.key === ",") {
        e.preventDefault();
        seek(frame - step);
      } else if (e.key === " ") {
        e.preventDefault();
        if (v.paused) v.play();
        else v.pause();
      } else if (/^Digit[1-8]$/.test(e.code)) {
        const et = EVENT_TYPES[Number(e.code.slice(5)) - 1];
        if (e.shiftKey) correct(et, frame);
        else if (eventFrames[et] != null) seek(eventFrames[et]!);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [frame, seek, correct, eventFrames]);

  if (!swing) return error ? <p className="error">{error}</p> : <p className="muted">Loading…</p>;

  const address = eventFrames.address;
  const toReview = swing.events.filter((e) => !e.corrected && (e.confidence ?? 0) < REVIEW_THRESHOLD).length;

  return (
    <>
      <p>
        <Link to={`/sessions/${swing.session_id}`}>← Session</Link>
      </p>
      <div className="swing-header">
        <SwingName
          name={swing.video.original_filename ?? "Untitled swing"}
          onRename={async (name) => {
            try {
              setSwing(await api.updateSwing(swing.id, { name }));
            } catch (e) {
              setError((e as Error).message);
            }
          }}
        />
        <label className="inline">
          <input
            type="checkbox"
            checked={swing.is_reference}
            onChange={async (e) => setSwing(await api.updateSwing(swing.id, { is_reference: e.target.checked }))}
          />
          Reference swing
        </label>
      </div>
      {error && <p className="error">{error}</p>}

      <div className="swing-layout">
        <div className="viewer">
          {src ? (
            <VideoOverlay
              src={src.url}
              fps={fps}
              numFrames={numFrames}
              pose={pose}
              frame={frame}
              showSkeleton={showSkeleton}
              videoRef={videoRef}
              onFrame={setFrame}
              club={club}
              showClub={showClub}
              onPick={
                picking && club?.grip[frame]
                  ? (x, y) => {
                      const g = club.grip[frame]!;
                      setShaft(frame, (Math.atan2(y - g[1], x - g[0]) * 180) / Math.PI, [x, y]);
                    }
                  : null
              }
            />
          ) : (
            <p className="muted">No playback video.</p>
          )}
          <div className="controls">
            <button onClick={() => seek(frame - 1)} title="Previous frame (←)" aria-label="Previous frame">
              ◀
            </button>
            <button
              style={{ minWidth: "4.5rem" }}
              onClick={() => {
                const v = videoRef.current!;
                if (v.paused) v.play();
                else v.pause();
              }}
            >
              {playing ? "Pause" : "Play"}
            </button>
            <button onClick={() => seek(frame + 1)} title="Next frame (→)" aria-label="Next frame">
              ▶
            </button>
            <select value={rate} onChange={(e) => setRate(Number(e.target.value))} title="Playback speed">
              {RATES.map((r) => (
                <option key={r} value={r}>
                  {r}×
                </option>
              ))}
            </select>
            <label className="inline">
              <input type="checkbox" checked={showSkeleton} onChange={(e) => setShowSkeleton(e.target.checked)} />
              Skeleton
            </label>
            {club && (
              <label className="inline">
                <input type="checkbox" checked={showClub} onChange={(e) => setShowClub(e.target.checked)} />
                Shaft
              </label>
            )}
            <span className="frame-info">
              frame {frame} / {numFrames - 1} · {(frame / fps).toFixed(3)} s
              {address != null && ` · ${(((frame - address) / fps) * 1000).toFixed(0)} ms from address`}
            </span>
          </div>
          {club && (
            <div className="club-row">
              <span className="muted">
                Shaft{" "}
                {club.angle_deg[frame] == null
                  ? "not tracked on this frame"
                  : club.confirmed.includes(frame)
                    ? "checked by you"
                    : club.corrected.includes(frame)
                      ? "set by you"
                      : `confidence ${(club.confidence[frame] ?? 0).toFixed(2)}${(club.confidence[frame] ?? 0) < 0.5 ? " (not used for metrics)" : ""}`}
              </span>
              <button className={`small ${picking ? "on" : ""}`} disabled={!club.grip[frame] || saving}
                onClick={() => setPicking((p) => !p)}>
                {picking ? "Click the clubhead…" : "Fix shaft on this frame"}
              </button>
              {club.angle_deg[frame] != null && !club.corrected.includes(frame) && !picking && (
                <button className="small" disabled={saving} onClick={() => setShaft(frame, null, null, true)}
                  title="The shaft line shown on this frame is right. Checked frames train the club detector.">
                  Shaft looks right
                </button>
              )}
              {club.corrected.includes(frame) && (
                <button className="link small" onClick={() => setShaft(frame, null)}>revert</button>
              )}
            </div>
          )}
          <EventTimeline
            numFrames={numFrames}
            frame={frame}
            events={swing.events}
            onSeek={seek}
            onCorrect={(et, f) => correct(et, f)}
          />
          <p className="muted small kbd-hint">
            ←/→ step (shift ×10) · space play/pause · 1–8 jump to event · shift+1–8 set event to current frame · drag
            markers to correct
          </p>
          <Takeaway summary={summary} predictions={predictions} metrics={swing.metrics} eventFrames={eventFrames}
            onSeek={seek}>
            <div ref={tagsRef} className="shot-tags">
              <OutcomeChips key={`${swing.id}:${tagsRev}`} swingId={swing.id} outcome={swing.outcome} full
                suggestion={swing.contact_suggestion} onChange={onTagged} />
            </div>
            <NextUntagged sessionId={swing.session_id} swingId={swing.id} />
          </Takeaway>
        </div>

        <div className="side-col">
          <SwingChat
            swingId={swing.id}
            eventFrames={eventFrames}
            refreshKey={swing.events.map((e) => e.frame_index).join(",")}
            onSeek={seek}
            outcome={swing.outcome}
            onTagsChanged={onChatTags}
            onEditTags={editTags}
          />

          <aside className="side">
            <details className="swing-details" open={detailsOpen}
              onToggle={(e) => {
                const open = e.currentTarget.open;
                setDetailsOpen(open);
                try {
                  window.localStorage.setItem(DETAILS_KEY, open ? "1" : "0");
                } catch {
                  // private mode: the choice just isn't remembered
                }
              }}>
              <summary>Details: model predictions, swing events and metrics</summary>
              <div className="side">
                {predictions && predictions.length > 0 && (
                  <section>
                    <h2>
                      Outcome models <Link className="small" to="/analysis">analysis →</Link>
                    </h2>
                    {predictions.map((p) => (
                      <div key={p.problem} className="prediction">
                        <div className="prediction-head">
                          <span>{p.title}</span>
                          <div className="likelihood" title={`${Math.round(p.probability * 100)}%`}>
                            <div style={{ width: `${p.probability * 100}%` }} />
                          </div>
                          <span className="num small">{Math.round(p.probability * 100)}%</span>
                          {!p.reliable && <span className="chip busy" title="Cross-validated AUC hasn't passed the reliability gate">not reliable yet</span>}
                        </div>
                        {p.reliable && p.what_if.length > 0 && <WhatIfList items={p.what_if} title={p.title} />}
                      </div>
                    ))}
                  </section>
                )}

                <section>
                  <h2>
                    Events {saving && <span className="muted small">saving…</span>}
                    {toReview > 0 && !swing.events_reviewed && <span className="chip busy">{toReview} to review</span>}
                  </h2>
                  <label className="inline small" title="Optional. Reviewed swings are added to the event model's training data">
                    <input
                      type="checkbox"
                      checked={swing.events_reviewed}
                      onChange={async (e) => setSwing(await api.setReviewed(swing.id, e.target.checked))}
                    />
                    All 8 events checked (optional: adds to training data)
                  </label>
                  <div className="table-wrap"><table className="table events">
                    <tbody>
                      {EVENT_TYPES.map((et, i) => {
                        const ev = swing.events.find((e) => e.event_type === et);
                        const low = ev && !ev.corrected && (ev.confidence ?? 0) < REVIEW_THRESHOLD;
                        return (
                          <tr key={et} className={ev?.frame_index === frame ? "current" : ""}>
                            <td className="muted">{i + 1}</td>
                            <td>
                              <button className="link" disabled={!ev} onClick={() => ev && seek(ev.frame_index)}>
                                {EVENT_LABELS[et]}
                              </button>
                            </td>
                            <td className="num">{ev?.frame_index ?? "—"}</td>
                            <td>
                              {ev?.corrected ? (
                                <span className="chip corrected" title={`model said ${ev.predicted_frame_index}`}>
                                  corrected
                                </span>
                              ) : ev?.confidence != null ? (
                                <span className={`chip ${low ? "busy" : ""}`}>{ev.confidence.toFixed(2)}</span>
                              ) : null}
                              {ev?.auto_accepted && (
                                <button className="chip ok" onClick={() => seek(ev.frame_index)}
                                  title="The model was sure, so this was accepted without a check. Go to the frame, then use set here to fix it.">
                                  auto-accepted, tap to fix
                                </button>
                              )}
                            </td>
                            <td className="actions">
                              <button className="link small" onClick={() => correct(et, frame)} title="Set to current frame">
                                set here
                              </button>
                              {ev?.corrected && (
                                <button className="link small" onClick={() => correct(et, null)} title="Revert to model">
                                  revert
                                </button>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table></div>
                </section>

                <section>
                  <h2>Metrics</h2>
                  <MetricsTable metrics={swing.metrics} onJump={seek} eventFrames={eventFrames} />
                  <p className="muted small">
                    pipeline v{swing.pipeline_version}
                    {swing.pose &&
                      ` · pose: ${swing.pose.model.name} (mean visibility ${swing.pose.mean_confidence?.toFixed(2) ?? "—"})`}
                    {swing.events[0]?.model && ` · events: ${swing.events[0].model.name} v${swing.events[0].model.version}`}
                  </p>
                </section>
              </div>
            </details>
          </aside>
        </div>
      </div>
    </>
  );
}
