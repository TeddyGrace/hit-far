// What the swing page's "Your takeaway" card says. Pure, so it can be tested without React
// (web/tests/takeaway.test.ts runs it under `node --test`); keep imports type-only.
import type { OutcomesSummary, Prediction, ProblemKey, ProblemStatus, WhatIf } from "../api";

/** Below this, a reliable model's miss chance counts as "looks like your good shots". */
export const LOW_CHANCE = 0.3;

export type Takeaway =
  /** No miss tagged yet, so there is nothing for a model to learn. swingsTotal is null once enough swings are tagged. */
  | { kind: "start"; tagged: number; swingsTotal: number | null; missesNeeded: number }
  /** Tagging toward the first model: counts for the miss closest to having enough data. */
  | {
      kind: "progress";
      problem: ProblemKey;
      title: string;
      tagged: number;
      swingsTotal: number;
      misses: number;
      missesTotal: number;
      others: number;
      othersTotal: number;
    }
  /** Enough data; the model is training, or trained but not yet reliable. */
  | { kind: "learning"; problem: ProblemKey; title: string; trained: boolean }
  /** A reliable model says this swing looks like the golfer's good ones. */
  | { kind: "good"; problems: { title: string; probability: number }[] }
  /** A reliable model expects a miss, but no single measured change would cut it much. */
  | { kind: "unexplained"; title: string; probability: number }
  /** The one change most likely to cut this swing's miss chance. */
  | { kind: "change"; problem: ProblemKey; title: string; probability: number; item: WhatIf };

const missing = (p: ProblemStatus) => p.need.swings + p.need.positive + p.need.negative;

/** The miss to talk about while models aren't ready: the one the golfer has tagged, closest to enough data. */
function closestProblem(problems: ProblemStatus[]): ProblemStatus | null {
  const tagged = problems.filter((p) => p.n_pos > 0);
  if (tagged.length === 0) return null;
  return [...tagged].sort((a, b) => missing(a) - missing(b) || b.n_pos - a.n_pos)[0];
}

export function takeaway(summary: OutcomesSummary | null, predictions: Prediction[] | null): Takeaway | null {
  const reliable = (predictions ?? []).filter((p) => p.reliable);
  if (reliable.length > 0) {
    // The single biggest drop in a miss chance this swing could get, among misses it's likely to have.
    let best: { p: Prediction; item: WhatIf } | null = null;
    for (const p of reliable) {
      if (p.probability < LOW_CHANCE) continue;
      for (const item of p.what_if) {
        if (item.delta < 0 && (!best || item.delta < best.item.delta)) best = { p, item };
      }
    }
    if (best) {
      return { kind: "change", problem: best.p.problem, title: best.p.title, probability: best.p.probability,
        item: best.item };
    }
    if (reliable.every((p) => p.probability < LOW_CHANCE)) {
      return { kind: "good", problems: reliable.map((p) => ({ title: p.title, probability: p.probability })) };
    }
    const likeliest = [...reliable].sort((a, b) => b.probability - a.probability)[0];
    return { kind: "unexplained", title: likeliest.title, probability: likeliest.probability };
  }

  if (!summary) return null;
  const problems = summary.problems;
  const ready = problems.filter((p) => p.eligible).sort((a, b) => b.n_pos - a.n_pos)[0];
  if (ready) return { kind: "learning", problem: ready.key, title: ready.title, trained: !!ready.model };

  const p = closestProblem(problems);
  if (!p) {
    const tagged = Math.max(0, ...problems.map((q) => q.n));
    const gates = problems.filter((q) => q.need.swings > 0).map((q) => q.n + q.need.swings);
    const missesNeeded = Math.max(0, ...problems.map((q) => q.need.positive));
    return { kind: "start", tagged, swingsTotal: gates.length ? Math.max(...gates) : null, missesNeeded };
  }
  return {
    kind: "progress", problem: p.key, title: p.title,
    tagged: p.n, swingsTotal: p.n + p.need.swings,
    misses: p.n_pos, missesTotal: p.n_pos + p.need.positive,
    others: p.n_neg, othersTotal: p.n_neg + p.need.negative,
  };
}

/** "hooks", "slices", "fat shots", "thin shots". */
export function missPlural(problem: ProblemKey): string {
  return problem === "fat" || problem === "thin" ? `${problem} shots` : `${problem}s`;
}
