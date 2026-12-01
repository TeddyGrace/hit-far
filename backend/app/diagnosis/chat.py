"""Swing chat: the earlier turns sent with a follow-up, and which outcome tags a turn may set.

Pure functions (no database), so the rules are easy to test.
"""

import json

from app.diagnosis.claude import OutcomeFromChat

TAG_FIELDS = ("shape", "start_line", "contact")
# A conversation's first turn plus the most recent ones; older middle turns are dropped to keep
# follow-ups cheap.
MAX_HISTORY_TURNS = 8


def current_tags(outcome: dict | None, ai_fields: list[str] | None) -> dict:
    """{field: {"value": v, "set_by": "golfer" | "chat"}} for the tags that are set."""
    ai = set(ai_fields or [])
    return {
        f: {"value": outcome[f], "set_by": "chat" if f in ai else "golfer"}
        for f in TAG_FIELDS if outcome and outcome.get(f) is not None
    }


def plan_outcome(tags: dict, proposed: OutcomeFromChat | None) -> tuple[dict, list[dict]]:
    """Which tag values to write. Returns (set {field: value}, skipped [{field, value, current}]).

    A field is set when the golfer's message stated it and the tag is empty or was set by the chat.
    A tag the golfer set themselves is replaced only when they asked for that in the chat."""
    to_set, skipped = {}, []
    if proposed is None:
        return to_set, skipped
    for f in TAG_FIELDS:
        value = getattr(proposed, f)
        if value is None:
            continue
        cur = tags.get(f)
        if cur is None or cur["set_by"] == "chat" or proposed.replaces_golfer_tag:
            if cur is None or cur["value"] != value:
                to_set[f] = value
        elif cur["value"] != value:
            skipped.append({"field": f, "value": value, "current": cur["value"]})
    return to_set, skipped


def assistant_text(output: dict) -> str:
    """An earlier reply as the model gave it (minus our verification notes), for the history."""
    keep = {k: v for k, v in output.items() if k != "narrative_unverified_frames"}
    keep["faults"] = [{k: v for k, v in f.items() if k != "unverified"} for f in output.get("faults", [])]
    return json.dumps(keep)


def history_messages(turns: list[dict], first_context_text: str) -> list[dict]:
    """Earlier turns of the conversation as alternating user/assistant messages.

    `turns` are oldest first, each {"text": golfer's words, "output": stored output}; failed turns
    are left out by the caller. The first user message carries the swing data (as text: key frames
    are only sent with a conversation's first turn)."""
    if len(turns) > MAX_HISTORY_TURNS:
        turns = [turns[0], *turns[-(MAX_HISTORY_TURNS - 1):]]
    msgs: list[dict] = []
    for i, t in enumerate(turns):
        said = (t["text"] or "").strip() or "(nothing given - review the swing for the most likely faults)"
        if i == 0:
            user = [{"type": "text", "text": first_context_text},
                    {"type": "text", "text": "What the golfer describes:\n" + said}]
        else:
            user = [{"type": "text", "text": "Golfer's follow-up:\n" + said}]
        msgs.append({"role": "user", "content": user})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text(t["output"])}]})
    return msgs
