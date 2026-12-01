// The swing chat's pure logic: turn order and what the tag note under a reply says.
// Tested without React (web/tests/chat.test.ts runs it under `node --test`); keep imports type-only.
import type { Diagnosis, OutcomeChange, ShotOutcome, TagField } from "../api";

export const FIELD_LABEL: Record<TagField, string> = { shape: "shape", start_line: "start", contact: "contact" };

export interface Turn {
  dx: Diagnosis;
  /** A fresh diagnosis after earlier turns: the chat shows a divider before it. */
  restart: boolean;
}

/** The API lists newest first; the chat reads oldest first. */
export function chatTurns(history: Diagnosis[]): Turn[] {
  const sorted = [...history].sort((a, b) => a.created_at.localeCompare(b.created_at));
  return sorted.map((dx, i) => ({ dx, restart: i > 0 && dx.kind !== "followup" }));
}

/** True when the next message continues a conversation (the latest one has an answered turn). */
export function canFollowUp(history: Diagnosis[]): boolean {
  const turns = chatTurns(history);
  let start = 0;
  turns.forEach((t, i) => {
    if (t.dx.kind !== "followup") start = i;
  });
  return turns.slice(start).some((t) => !t.dx.error && t.dx.output);
}

export interface TagNote {
  /** "shape: hook", … for each tag the turn set. */
  set: string[];
  /** At least one tag still holds what the chat set, so Undo would change something. */
  undoable: boolean;
  undone: boolean;
  /** One line per tag left alone because the golfer set it by hand. */
  kept: string[];
}

export function tagNote(change: OutcomeChange | null, outcome: ShotOutcome | null): TagNote | null {
  if (!change) return null;
  const entries = Object.entries(change.set) as [TagField, string][];
  const ai = new Set(outcome?.ai_fields ?? []);
  return {
    set: entries.map(([f, v]) => `${FIELD_LABEL[f]}: ${v}`),
    undoable: !change.undone && entries.some(([f, v]) => outcome?.[f] === v && ai.has(f)),
    undone: change.undone,
    kept: change.skipped.map(
      (s) => `You tagged ${FIELD_LABEL[s.field]} as ${s.current}, so I left it (you said ${s.value}). Tell me if it should change.`,
    ),
  };
}
