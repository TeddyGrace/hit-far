import { useUi } from "../components/ui";
import { useCallback, useEffect, useState } from "react";
import { api, ClubTrainingStatus, CONTACTS, EvalResult, ImpactSoundSummary, Me, ModelInfo, TrainingJob } from "../api";

const pct = (r?: EvalResult) => (r && r.pce != null ? `${(r.pce * 100).toFixed(1)}%` : "—");

interface ClubHuman {
  n: number;
  median_err_deg?: number;
  within_10?: number;
}
interface ClubEval {
  human: ClubHuman;
  fixes?: ClubHuman;
  agreement: { n: number; median_diff_deg: number | null };
  coverage: number | null;
}

const pct10 = (h?: ClubHuman) => (h && h.n ? `${((h.within_10 ?? 0) * 100).toFixed(0)}%` : "—");
const clubErr = (h?: ClubHuman) =>
  h && h.n ? `${h.median_err_deg?.toFixed(1)}° median, ${((h.within_10 ?? 0) * 100).toFixed(0)}% within 10°` : "—";

function ClubEvalSummary({ em }: { em: Record<string, unknown> }) {
  const learned = em.learned as ClubEval | undefined;
  const line = em.line as ClubEval | undefined;
  const current = em.current as ClubEval | undefined;
  if (!learned || !line) return <span className="muted small">{JSON.stringify(em)}</span>;
  return (
    <div className="small">
      <div>
        Where you fixed the shaft (n={learned.fixes?.n ?? 0}): <strong>{clubErr(learned.fixes)}</strong> vs line tracker{" "}
        {clubErr(line.fixes)}
      </div>
      <div>
        All your held-out checks (n={learned.human.n}): {pct10(learned.human)} within 10° vs {pct10(line.human)}
        {current && current.human.n > 0 && <> · previous detector {pct10(current.human)}, fixes {clubErr(current.fixes)}</>}
      </div>
      <div className="muted">
        agrees with the line tracker's confident frames to {learned.agreement.median_diff_deg ?? "—"}° (median) ·
        confident on {learned.coverage != null ? `${(learned.coverage * 100).toFixed(0)}%` : "—"} of frames vs{" "}
        {line.coverage != null ? `${(line.coverage * 100).toFixed(0)}%` : "—"} · trained on {String(em.n_train_swings)}{" "}
        swings ({String(em.n_train_pseudo)} tracker frames, {String(em.n_train_human)} of your checks)
        {em.auto_promoted ? " → promoted" : ""}
      </div>
    </div>
  );
}

function RunsTable({ runs }: { runs: TrainingJob[] }) {
  if (!runs.length) return null;
  return (
    <table className="table">
      <tbody>
        {runs.slice(0, 5).map((r) => (
          <tr key={r.id}>
            <td className="small">{new Date(r.updated_at).toLocaleString()}</td>
            <td>
              <span className={`chip ${r.status === "done" ? "ok" : r.status === "failed" ? "bad" : "busy"}`}>
                {r.status}
              </span>
            </td>
            <td className="small">
              {r.stage}
              {r.error && (
                <details className="error-details">
                  <summary className="error">error</summary>
                  <pre>{r.error}</pre>
                </details>
              )}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function EvalSummary({ m }: { m: ModelInfo }) {
  const em = m.eval_metrics as Record<string, EvalResult & number> | null;
  if (!em) return <span className="muted">—</span>;
  if (m.task.startsWith("outcome_")) {
    const o = m.eval_metrics as { cv_auc?: number; cv_auc_ci?: [number, number]; reliable?: boolean; n?: number;
      kind_title?: string; auto_promoted?: boolean; compared_to?: { version: string; cv_auc_same_data: number } | null };
    return (
      <div className="small">
        <div>
          CV AUC <strong>{o.cv_auc?.toFixed(2)}</strong> (CI {o.cv_auc_ci?.[0]?.toFixed(2)}–{o.cv_auc_ci?.[1]?.toFixed(2)})
          on {o.n} swings · {o.reliable ? "reliable" : "not reliable yet"}
        </div>
        <div className="muted">
          {o.kind_title}
          {o.compared_to &&
            ` · previous recipe scored ${o.compared_to.cv_auc_same_data?.toFixed(2)} on the same swings` +
              (o.auto_promoted ? " → promoted" : " → kept previous")}
        </div>
      </div>
    );
  }
  if (m.task === "club_tracking") return <ClubEvalSummary em={em} />;
  if (!("golfdb_test" in em)) return <span className="muted small">{JSON.stringify(em)}</span>;
  const test = em.golfdb_test as EvalResult;
  const face = em.golfdb_test_face_on as EvalResult;
  const rules = em.rules_golfdb_test_face_on as EvalResult;
  const self = em.self_holdout as EvalResult;
  const selfRules = em.rules_self_holdout as EvalResult;
  return (
    <div className="small">
      <div>
        GolfDB test PCE <strong>{pct(test)}</strong> (n={test.n}) · face-on <strong>{pct(face)}</strong> vs rules{" "}
        {pct(rules)}
      </div>
      {self && self.n > 0 && (
        <div>
          Your held-out swings <strong>{pct(self)}</strong> vs rules {pct(selfRules)} (n={self.n})
        </div>
      )}
      <div className="muted">
        trained on {String(em.n_train_golfdb)} GolfDB + {String(em.n_train_self)} of your swings · best epoch{" "}
        {String(em.best_epoch)}
      </div>
      {face?.per_event && (
        <details>
          <summary>per event (face-on)</summary>
          {Object.entries(face.per_event).map(([k, v]) => (
            <div key={k}>
              {k}: {(v * 100).toFixed(0)}%{rules?.per_event ? ` (rules ${(rules.per_event[k] * 100).toFixed(0)}%)` : ""}
            </div>
          ))}
        </details>
      )}
    </div>
  );
}

const share = (a: number, b: number) => (b ? `${Math.round((100 * a) / b)}%` : "—");

/** Impact sound: which method suggests contact, the tags it learns from, and how often it is right. */
function SoundCard({ s }: { s: ImpactSoundSummary }) {
  const usual = CONTACTS.reduce((a, c) => (s.counts[c] > s.counts[a] ? c : a), CONTACTS[0]);
  const snd = s.sound;
  const p = s.personal;
  let switchLine: string;
  if (s.method === "personal" && p)
    switchLine = `Using the model learned from your tags: it matched ${p.matched} of ${p.checked} vs the rules' ${p.rules_matched}.`;
  else if (p)
    switchLine = `Enough tags to try the learned model, but it matched ${p.matched} of ${p.checked} vs the rules' ${p.rules_matched} and always-${usual}'s ${p.majority}, so the rules stay on.`;
  else
    switchLine = `${s.to_switch} more confirmed tag${s.to_switch === 1 ? "" : "s"} before the learned model can be tried (${s.min_per_class} each in two contact types).`;
  return (
    <section className="card">
      <h2>Impact sound</h2>
      <p className="small muted">
        Suggests fat, solid or thin contact from the club-ball click when you tag a swing. It starts with simple sound
        rules and switches to a model learned from your own confirmed contact tags once two contact types have{" "}
        {s.min_per_class} each and the model matches your tags better than the rules. Your tag always wins, and a
        suggestion is never used for training until you confirm it.
      </p>
      <div className="status-line">
        <span className={`chip ${s.method === "personal" ? "ok" : ""}`}>
          {s.method === "personal" ? "Learned from your tags" : "Sound rules"}
        </span>
        {s.quiet && <span className="chip busy">Not suggesting</span>}
      </div>
      {CONTACTS.map((c) => (
        <div className="progress-row" key={c}>
          <span className="small">{c}</span>
          <span className="bar" role="img" aria-label={`${s.counts[c]} of ${s.min_per_class} confirmed ${c} tags`}>
            <span style={{ width: `${Math.min(100, (100 * s.counts[c]) / s.min_per_class)}%` }} />
          </span>
          <span className="small">
            {s.counts[c]}
            {s.counts[c] < s.min_per_class ? ` / ${s.min_per_class}` : " ✓"}
          </span>
        </div>
      ))}
      <p className="small">{switchLine}</p>
      <p className="small">
        {s.checked === 0 ? (
          <span className="muted">No confirmed contact tags on swings with a usable click yet.</span>
        ) : (
          <>
            Right on <strong>{s.matched} of {s.checked}</strong> of your confirmed tags ({share(s.matched, s.checked)})
            · always guessing {usual}: {s.majority} of {s.checked} ({share(s.majority, s.checked)}).
            {s.quiet && " That's no better than a coin flip or always guessing, so no suggestions are shown for now."}
            {!s.quiet && s.checked < s.min_checked && ` Under ${s.min_checked} tags this is a rough guess.`}
          </>
        )}
      </p>
      {s.shown.n > 0 && (
        <p className="small">
          When a suggestion was on screen as you tagged, you kept it {s.shown.kept} of {s.shown.n} times (
          {share(s.shown.kept, s.shown.n)}).
        </p>
      )}
      <p className="small muted">
        Your swings: {snd.found} with a click found · {snd.no_click} no click found · {snd.no_audio} no audio
        {snd.pending > 0 && ` · ${snd.pending} not checked yet`}
        {snd.error > 0 && ` · ${snd.error} couldn't be read (retried at start-up)`}
      </p>
    </section>
  );
}

export default function Models({ me }: { me: Me }) {
  const admin = me.is_admin;
  const ui = useUi();
  const [models, setModels] = useState<ModelInfo[] | null>(null);
  const [runs, setRuns] = useState<TrainingJob[]>([]);
  const [reviewed, setReviewed] = useState<number | null>(null);
  const [clubStatus, setClubStatus] = useState<ClubTrainingStatus | null>(null);
  const [sound, setSound] = useState<ImpactSoundSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);

  const load = useCallback(() => {
    api.listModels().then(setModels, (e) => setError(e.message));
    api.trainingJobs().then(setRuns, () => {});
    api.trainingStatus().then((s) => setReviewed(s.reviewed_swings), () => {});
    api.clubTrainingStatus().then(setClubStatus, () => {});
    api.impactSoundSummary().then(setSound, () => {});
  }, []);
  useEffect(load, [load]);

  const isLive = (r: TrainingJob) => r.status === "queued" || r.status === "running";
  const eventRuns = runs.filter((r) => r.type === "train_events");
  const clubRuns = runs.filter((r) => r.type === "train_club");
  const eventRunning = eventRuns.find(isLive);
  const clubRunning = clubRuns.find(isLive);
  const running = eventRunning ?? clubRunning;
  useEffect(() => {
    if (!running) return;
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, [running, load]);

  async function act(fn: () => Promise<unknown>, msg?: string) {
    setError(null);
    try {
      await fn();
      if (msg) setNote(msg);
      load();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  return (
    <>
      <h1>Models</h1>
      {error && <p className="error">{error}</p>}
      {note && <p className="chip ok">{note}</p>}

      <section className="card">
        <h2>Event model training</h2>
        <p className="small muted">
          Trains a BiLSTM on GolfDB's 1,400 labelled swings plus any swings you marked "events reviewed" (
          {reviewed ?? "…"} so far; optional). Runs on the <code>hit-far-trainer</code> service; the first run is
          queued automatically on deploy, downloads GolfDB and extracts pose for every clip (cached afterwards), so
          expect it to take a while. After that it retrains by itself every few changes: swings marked or unmarked
          "events reviewed", and event fixes on reviewed swings. A new model goes live automatically when it beats the
          rules (and the current model) on held-out swings, and every swing is re-detected with it.
        </p>
        {admin && <div className="controls">
          <button
            type="submit"
            disabled={!!eventRunning}
            onClick={() => act(() => api.startEventTraining(), "Training queued")}
          >
            {eventRunning ? "Training in progress…" : "Train event model"}
          </button>
          <button onClick={() => act(async () => {
            const r = await api.redetectAll();
            setNote(`Re-running events on ${r.queued} swings with the active model`);
          })}>
            Re-run events on all swings
          </button>
        </div>}
        <RunsTable runs={eventRuns} />
      </section>

      <section className="card">
        <h2>Club detector</h2>
        <p className="small muted">
          Learns to find the shaft and clubhead from the line tracker's confident frames plus your shaft checks on the
          swing page ("Fix shaft on this frame" or "Shaft looks right"). It trains by itself on the{" "}
          <code>hit-far-trainer</code> service once there is enough data, and again as you add more. It replaces the line
          tracker only if it is more accurate on swings it never trained on, and then every swing is re-tracked with it.
        </p>
        {clubStatus && (
          <p className="small">
            {clubStatus.swings} swings · {clubStatus.labelled_frames} checked frames on {clubStatus.labelled_swings}{" "}
            swings ({clubStatus.test_frames} of them on {clubStatus.test_swings} held-out swings).{" "}
            {clubStatus.ready ? (
              <strong>Enough data to train.</strong>
            ) : (
              <span className="muted">
                Needs {clubStatus.needs.join(", ")}. Checking the shaft at the top, mid-downswing and impact on a few
                swings per session is plenty.
              </span>
            )}
          </p>
        )}
        {admin && <div className="controls">
          <button
            disabled={!!clubRunning || !clubStatus?.ready}
            onClick={() => act(() => api.startClubTraining(), "Club detector training queued")}
          >
            {clubRunning ? "Training in progress…" : "Train club detector"}
          </button>
        </div>}
        <RunsTable runs={clubRuns} />
      </section>

      {sound && <SoundCard s={sound} />}

      <p className="muted small">
        Every pose, event and diagnosis output records the model that produced it. Promoting a model makes it active
        for its task; the previous one is kept (deprecated) and can be promoted back.
        {!admin && " The pose, event and club models are shared by every golfer, so only an admin trains or promotes them."}
      </p>
      {models && (
        <div className="table-wrap"><table className="table stack">
          <thead>
            <tr>
              <th>Task</th>
              <th>Name</th>
              <th>Version</th>
              <th>Status</th>
              <th>Evaluation</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.id}>
                <td data-label="Task">{m.task}</td>
                <td className="stack-title">
                  {m.name}
                  {m.notes && <div className="muted small">{m.notes}</div>}
                </td>
                <td className="small" data-label="Version">{m.version}</td>
                <td data-label="Status">
                  <span className={`chip ${m.status === "active" ? "ok" : ""}`}>{m.status}</span>
                </td>
                <td data-label="Evaluation" className="stack-wide">
                  <EvalSummary m={m} />
                </td>
                <td className="actions">
                  {admin && m.status !== "active" && m.task === "event_segmentation" && (
                    <button
                      className="link"
                      onClick={async () => {
                        const em = m.eval_metrics as Record<string, EvalResult> | null;
                        const mine = em?.golfdb_test_face_on?.pce;
                        const rules = em?.rules_golfdb_test_face_on?.pce;
                        if (mine != null && rules != null && mine < rules &&
                          !(await ui.confirm({
                            title: "Promote anyway?",
                            body: `This model scores ${(mine * 100).toFixed(1)}% vs the rules' ${(rules * 100).toFixed(1)}% on held-out face-on swings.`,
                            confirmLabel: "Promote",
                          })))
                          return;
                        act(() => api.promoteModel(m.id), `${m.name} ${m.version} is now the active event model`);
                      }}
                    >
                      Promote
                    </button>
                  )}
                  {admin && m.status !== "active" && m.task === "club_tracking" && (
                    <button
                      className="link"
                      onClick={async () => {
                        const em = m.eval_metrics as Record<string, ClubEval> | null;
                        const mine = em?.learned?.fixes?.median_err_deg;
                        const line = em?.line?.fixes?.median_err_deg;
                        if (mine != null && line != null && mine > line &&
                          !(await ui.confirm({
                            title: "Promote anyway?",
                            body: `This detector is off by ${mine.toFixed(1)}° (median) vs the line tracker's ${line.toFixed(1)}° on the frames you fixed.`,
                            confirmLabel: "Promote",
                          })))
                          return;
                        act(() => api.promoteModel(m.id), `${m.name} ${m.version} is now the active club tracker; re-tracking every swing`);
                      }}
                    >
                      Promote
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table></div>
      )}
    </>
  );
}
