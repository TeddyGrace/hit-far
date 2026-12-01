import { ReactNode } from "react";
import { Link } from "react-router-dom";
import { EVENT_LABELS, EventType, Metric, OutcomesSummary, Prediction } from "../api";
import { missPlural, takeaway } from "../lib/takeaway";
import { featureLabel, fmtValue } from "./MetricsTable";

const pct = (p: number) => `${Math.round(p * 100)}%`;

function Bar({ have, total, label }: { have: number; total: number; label: string }) {
  const done = have >= total;
  return (
    <div className="progress-row">
      <span className="small">{label}</span>
      <progress value={Math.min(have, total)} max={total || 1} />
      <span className={`small ${done ? "good-text" : "muted"}`}>{done ? `${have} ✓` : `${have} of ${total}`}</span>
    </div>
  );
}

/** The top of the swing page: tag the shot, then what it means for you in plain words. */
export default function Takeaway({ summary, predictions, metrics, eventFrames, onSeek, children }: {
  summary: OutcomesSummary | null;
  predictions: Prediction[] | null;
  metrics: Metric[];
  eventFrames: Partial<Record<EventType, number>>;
  onSeek: (frame: number) => void;
  /** The shot-outcome chips. */
  children: ReactNode;
}) {
  const t = takeaway(summary, predictions);

  let body: ReactNode = null;
  if (t?.kind === "start") {
    body = t.swingsTotal != null ? (
      <p>
        hit-far learns from your misses. Once you've tagged {t.swingsTotal} swings, including {t.missesNeeded} of one
        kind of miss (hooks, say) and {t.missesNeeded} other shots, it tells you what in your swing goes with that miss.
        {t.tagged > 0 && <span className="muted"> You've tagged {t.tagged} so far.</span>}
      </p>
    ) : (
      <p>
        You've tagged {t.tagged} swings, but none as a miss yet. hit-far learns from your misses: tag {t.missesNeeded}{" "}
        of one kind (hooks, say) and it starts looking for what causes them.
      </p>
    );
  } else if (t?.kind === "progress") {
    const miss = missPlural(t.problem);
    body = (
      <>
        <p>
          Once these fill up, hit-far tells you what in your swing goes with your {miss}.
        </p>
        <div className="takeaway-progress">
          <Bar label="Tagged swings" have={t.tagged} total={t.swingsTotal} />
          <Bar label={miss[0].toUpperCase() + miss.slice(1)} have={t.misses} total={t.missesTotal} />
          <Bar label="Other shots" have={t.others} total={t.othersTotal} />
        </div>
      </>
    );
  } else if (t?.kind === "learning") {
    body = t.trained ? (
      <p>
        hit-far has learned from your {missPlural(t.problem)}, but the pattern isn't clear enough to trust yet. Keep
        tagging; it retrains on its own.
      </p>
    ) : (
      <p>You've tagged enough. hit-far is learning from your {missPlural(t.problem)} now; check back after a few more tags.</p>
    );
  } else if (t?.kind === "good") {
    body = (
      <p>
        This swing looks like your good shots:{" "}
        {t.problems.map((p) => `${p.title.toLowerCase()} chance ${pct(p.probability)}`).join(", ")}.
      </p>
    );
  } else if (t?.kind === "unexplained") {
    body = (
      <p>
        {t.title} chance on this swing: <strong>{pct(t.probability)}</strong>. No single measurement explains it; the{" "}
        <Link to="/analysis">Analysis</Link> page shows what goes with your misses overall.
      </p>
    );
  } else if (t?.kind === "change") {
    const [metricName, event] = t.item.feature.split("@") as [string, EventType | undefined];
    const unit = metrics.find((m) => m.metric_name === metricName && (m.event_ref ?? undefined) === event)?.unit;
    const fmt = (v: number) => (unit ? fmtValue(v, unit) : v.toFixed(1));
    const frame = event ? eventFrames[event] : undefined;
    body = (
      <>
        <p>
          {t.title} chance on this swing: <strong>{pct(t.probability)}</strong>.
        </p>
        <p className="takeaway-change">
          The one thing to change: <strong>{featureLabel(t.item.feature, true)}</strong>. It's {fmt(t.item.value)}{" "}
          here; your good shots average {fmt(t.item.target)}. At that, the {t.title.toLowerCase()} chance drops to{" "}
          <strong className="good-text">{pct(t.item.probability_if)}</strong>.
        </p>
        {frame != null && event && (
          <button className="primary" onClick={() => onSeek(frame)}>
            Show me at {EVENT_LABELS[event]}
          </button>
        )}
      </>
    );
  }

  return (
    <section className="card takeaway">
      <h2>Your takeaway</h2>
      <div>
        <h3>Where did this shot go?</h3>
        {children}
      </div>
      {body && <div className="takeaway-body">{body}</div>}
    </section>
  );
}
