// The swing page's "Your takeaway" card, from no tagged swings to a reliable model.
// Runs with `npm test` (Node's own test runner; Node 22 strips the types).
import assert from "node:assert/strict";
import { test } from "node:test";
import type { OutcomesSummary, Prediction, ProblemKey, ProblemStatus } from "../src/api.ts";
import { missPlural, takeaway } from "../src/lib/takeaway.ts";

const MIN_N = 20;
const MIN_CLASS = 6;

function problem(key: ProblemKey, n: number, pos: number, extra: Partial<ProblemStatus> = {}): ProblemStatus {
  const neg = n - pos;
  const need = { swings: Math.max(0, MIN_N - n), positive: Math.max(0, MIN_CLASS - pos),
    negative: Math.max(0, MIN_CLASS - neg) };
  return { key, title: key[0].toUpperCase() + key.slice(1), description: "", n, n_pos: pos, n_neg: neg,
    eligible: !need.swings && !need.positive && !need.negative, need, model: null, ...extra };
}

function summary(problems: ProblemStatus[]): OutcomesSummary {
  return { problems, tagged: Math.max(0, ...problems.map((p) => p.n)), with_metrics: 0, changes_since_training: 0,
    retrain_every: 5, training: null, llm_enabled: false, pipeline_version: "test" };
}

const hookPrediction = (probability: number, reliable: boolean, deltas: number[] = []): Prediction => ({
  problem: "hook", title: "Hook", probability, reliable, model_version: "1",
  what_if: deltas.map((d, i) => ({ feature: i ? `shaft_lean@impact` : "lead_forearm_roll@impact", value: 30,
    target: 12, probability, probability_if: probability + d, delta: d })),
});

test("no tagged swings: explains what to tag and how many", () => {
  const t = takeaway(summary([problem("hook", 0, 0), problem("slice", 0, 0)]), []);
  assert.deepEqual(t, { kind: "start", tagged: 0, swingsTotal: MIN_N, missesNeeded: MIN_CLASS });
});

test("some tagged swings: progress toward the miss closest to enough data", () => {
  const t = takeaway(summary([problem("hook", 12, 3), problem("slice", 12, 1), problem("fat", 4, 0)]), []);
  assert.deepEqual(t, { kind: "progress", problem: "hook", title: "Hook", tagged: 12, swingsTotal: MIN_N,
    misses: 3, missesTotal: MIN_CLASS, others: 9, othersTotal: 9 });
  assert.equal(missPlural("hook"), "hooks");
  assert.equal(missPlural("fat"), "fat shots");
});

test("tagged swings but no misses: says misses are what it learns from", () => {
  const t = takeaway(summary([problem("hook", 25, 0)]), []);
  assert.deepEqual(t, { kind: "start", tagged: 25, swingsTotal: null, missesNeeded: MIN_CLASS });
});

test("a model that isn't reliable yet never gives advice", () => {
  const s = summary([problem("hook", 24, 8, { model: {} as ProblemStatus["model"] })]);
  const t = takeaway(s, [hookPrediction(0.7, false, [-0.3])]);
  assert.deepEqual(t, { kind: "learning", problem: "hook", title: "Hook", trained: true });
  assert.equal(takeaway(summary([problem("hook", 24, 8)]), [])?.kind, "learning");
});

test("enough tagged swings and a reliable model: the one change with the biggest drop", () => {
  const t = takeaway(summary([problem("hook", 30, 10)]), [hookPrediction(0.64, true, [-0.1, -0.29])]);
  assert.equal(t?.kind, "change");
  if (t?.kind !== "change") return;
  assert.equal(t.item.feature, "shaft_lean@impact");
  assert.equal(t.probability, 0.64);
});

test("a reliable model and a low miss chance: looks like your good shots", () => {
  const t = takeaway(summary([problem("hook", 30, 10)]), [hookPrediction(0.12, true, [-0.05])]);
  assert.deepEqual(t, { kind: "good", problems: [{ title: "Hook", probability: 0.12 }] });
});

test("a likely miss that no single change explains", () => {
  const t = takeaway(summary([problem("hook", 30, 10)]), [hookPrediction(0.7, true, [0.02])]);
  assert.deepEqual(t, { kind: "unexplained", title: "Hook", probability: 0.7 });
});
