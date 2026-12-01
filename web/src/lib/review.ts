// Review page helpers: the golfer's local "today" and the untagged-swings nudge line.
import type { ReviewSummary } from "../api";

/** The browser's local midnight, so "swings from today" means the golfer's today. */
export function localDayStart(now = new Date()): string {
  const d = new Date(now);
  d.setHours(0, 0, 0, 0);
  return d.toISOString();
}

/** "8 swings from today aren't tagged" (or "from the last 3 days" when the window is wider). */
export function untaggedLine(u: Pick<ReviewSummary["untagged"], "count" | "days">): string {
  const n = u.count;
  const when = u.days <= 1 ? "today" : `the last ${u.days} days`;
  return `${n} swing${n === 1 ? "" : "s"} from ${when} ${n === 1 ? "isn't" : "aren't"} tagged`;
}
