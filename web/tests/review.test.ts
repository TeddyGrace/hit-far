// The untagged-swings nudge on the Sessions and Review pages.
// Runs with `npm test` (Node's own test runner; Node 22 strips the types).
import assert from "node:assert/strict";
import { test } from "node:test";
import { localDayStart, untaggedLine } from "../src/lib/review.ts";

test("nudge line wording", () => {
  assert.equal(untaggedLine({ count: 8, days: 1 }), "8 swings from today aren't tagged");
  assert.equal(untaggedLine({ count: 1, days: 1 }), "1 swing from today isn't tagged");
  assert.equal(untaggedLine({ count: 3, days: 3 }), "3 swings from the last 3 days aren't tagged");
});

test("local day start is local midnight", () => {
  const d = new Date(localDayStart(new Date(2026, 11, 1, 15, 30)));
  assert.deepEqual([d.getFullYear(), d.getMonth(), d.getDate(), d.getHours(), d.getMinutes()], [2026, 11, 1, 0, 0]);
});
