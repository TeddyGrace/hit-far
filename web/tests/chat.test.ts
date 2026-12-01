// The swing chat's turn order and the note on tags it set from the golfer's words.
// Runs with `npm test` (Node's own test runner; Node 22 strips the types).
import assert from "node:assert/strict";
import { test } from "node:test";
import type { Diagnosis, OutcomeChange, ShotOutcome } from "../src/api.ts";
import { canFollowUp, chatTurns, tagNote } from "../src/lib/chat.ts";

function dx(id: string, at: string, kind: Diagnosis["kind"], error: string | null = null): Diagnosis {
  return {
    id, swing_id: "s", created_at: at, symptom_text: id, error, kind, outcome_change: null, rule_hits: null,
    verdicts: {}, model: null, served_model: null, stale: false,
    output: error ? null : { summary: "", faults: [], cannot_assess: [], suggested_checks: [], narrative: "",
      narrative_unverified_frames: [] },
  };
}

function outcome(o: Partial<ShotOutcome>): ShotOutcome {
  return { shape: null, start_line: null, contact: null, source: "self", club_path: null, face_to_path: null,
    face_angle: null, carry: null, offline: null, updated_at: "", ai_fields: null, ...o };
}

const change = (o: Partial<OutcomeChange> = {}): OutcomeChange => ({
  set: { shape: "hook", contact: "thin" }, previous: { shape: null, contact: null }, previous_ai: [], skipped: [],
  quote: null, undone: false, ...o,
});

test("turns read oldest first, with a divider before a fresh diagnosis", () => {
  const turns = chatTurns([dx("c", "3", "diagnosis"), dx("b", "2", "followup"), dx("a", "1", "diagnosis")]);
  assert.deepEqual(turns.map((t) => [t.dx.id, t.restart]), [["a", false], ["b", false], ["c", true]]);
});

test("follow-ups need an answered turn in the latest conversation", () => {
  assert.equal(canFollowUp([]), false);
  assert.equal(canFollowUp([dx("a", "1", "diagnosis", "rate limit")]), false);
  assert.equal(canFollowUp([dx("a", "1", "diagnosis")]), true);
  assert.equal(canFollowUp([dx("b", "2", "followup", "x"), dx("a", "1", "diagnosis")]), true);
  // A fresh diagnosis that failed starts a new conversation with nothing answered yet.
  assert.equal(canFollowUp([dx("b", "2", "diagnosis", "x"), dx("a", "1", "diagnosis")]), false);
});

test("tag note: undo is offered only while a tag still holds what the chat set", () => {
  assert.equal(tagNote(null, null), null);
  const live = tagNote(change(), outcome({ shape: "hook", contact: "thin", ai_fields: ["contact", "shape"] }))!;
  assert.deepEqual(live.set, ["shape: hook", "contact: thin"]);
  assert.equal(live.undoable, true);
  // The golfer re-tapped both since: they are theirs now.
  assert.equal(tagNote(change(), outcome({ shape: "hook", contact: "fat", ai_fields: null }))!.undoable, false);
  assert.equal(tagNote(change({ undone: true }), outcome({ shape: "hook", ai_fields: ["shape"] }))!.undoable, false);
});

test("tag note explains a hand-set tag it left alone", () => {
  const note = tagNote(change({ set: {}, skipped: [{ field: "shape", value: "hook", current: "slice" }] }), null)!;
  assert.deepEqual(note.set, []);
  assert.match(note.kept[0], /You tagged shape as slice, so I left it \(you said hook\)/);
});
