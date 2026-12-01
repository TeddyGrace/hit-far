"""Confidence-gated auto-accept, the review list and the untagged-swing nudge.

When a swing finishes processing, `assess_swing` looks at how sure the models were:
  * events: every event's confidence >= `auto_accept_event_conf` -> the swing's events are
    auto-accepted; otherwise the unsure ones are listed with their confidence.
  * shaft checks (the shaft at each event frame): track confidence >= `auto_accept_club_conf`,
    and, when the club detector is active, the line tracker agreeing within
    `auto_accept_club_agree_deg` -> accepted; otherwise listed with the reason.
The result is stored on `swings.auto_review`, separate from the human "events reviewed" label and
from `labels` rows (which stay human-only). A golfer's fix or check always wins over it.

The review list shows swings with unsure items nobody has handled yet; "accept the rest" marks them
bulk-accepted. Bulk- and auto-accepted data trains the event model and club detector at a lower
weight, never counts toward a retrain trigger, and never goes into held-out evaluation. Outcome tags
are never guessed: untagged swings only get a nudge.
"""

import logging
import math
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import (
    EVENT_ORDER,
    ClubTrack,
    EventType,
    Label,
    PoseSequence,
    RecordingSession,
    ShotOutcome,
    Swing,
    Video,
)

log = logging.getLogger(__name__)

ASSESS_VERSION = 1
REVIEW_LABEL_TASK = "event_review"  # the human "events reviewed" toggle (same as train_events)


def _label(et: EventType | str) -> str:
    return EventType(et).value.replace("_", " ").capitalize()


def _is_human_reviewed(db: Session, swing_id: uuid.UUID) -> bool:
    last = db.scalar(select(Label).where(Label.task == REVIEW_LABEL_TASK, Label.target_type == "swing",
                                         Label.target_id == swing_id).order_by(Label.created_at.desc()).limit(1))
    return bool(last and last.corrected_value.get("reviewed"))


def _angle_diff_deg(a: float, b: float) -> float:
    return abs((math.degrees(a - b) + 180.0) % 360.0 - 180.0)


# --- Assessment --------------------------------------------------------------------------------


def assess_events(predicted: dict, cutoff: float) -> dict:
    """{"accepted": [event types], "unsure": {event type: confidence}} from model predictions."""
    accepted, unsure = [], {}
    for et in EVENT_ORDER:
        p = predicted.get(et)
        conf = float(p.confidence) if p is not None else 0.0
        if p is not None and conf >= cutoff:
            accepted.append(et.value)
        else:
            unsure[et.value] = round(conf, 3)
    return {"accepted": accepted, "unsure": unsure}


def assess_club(track, line, frames: dict, conf_cutoff: float, agree_deg: float) -> dict:
    """Shaft at each event frame. `track` is the active model's track, `line` the line tracker's
    (only when the active model is the detector, else None). Returns accepted {frame: angle_deg}
    and a list of unsure {frame, event, reason, angle_deg}."""
    accepted, unsure = {}, []
    for et in EVENT_ORDER:
        f = frames.get(et)
        if f is None or f < 0 or f >= len(track.angle):
            continue
        a, c = float(track.angle[f]), float(track.confidence[f])
        deg = None if not math.isfinite(a) else round(math.degrees(a) % 360, 2)
        reason = None
        if deg is None:
            reason = "shaft not found"
        elif c < conf_cutoff:
            reason = f"{round(c * 100)}% sure"
        elif line is not None:
            la = float(line.angle[f]) if f < len(line.angle) else float("nan")
            if not math.isfinite(la):
                reason = "line tracker lost the shaft"
            else:
                d = _angle_diff_deg(a, la)
                if d > agree_deg:
                    reason = f"detector and tracker disagree by {round(d)}°"
        if reason is None:
            accepted[str(int(f))] = deg
        else:
            unsure.append({"frame": int(f), "event": et.value, "reason": reason, "angle_deg": deg})
    return {"accepted": accepted, "unsure": unsure}


def assess_swing(db: Session, swing: Swing) -> dict | None:
    """Assess one swing's latest model results and store them on `swing.auto_review`. Replaces
    any earlier assessment (and its bulk accept): the predictions may have changed."""
    from app.pipeline import club as club_mod
    from app.pipeline.run import active_club_model, club_model, latest_club_track, predicted_events
    from app.storage import get_storage

    s = get_settings()
    preds = predicted_events(db, swing.id)
    if not preds:
        return None
    review = {
        "version": ASSESS_VERSION,
        "at": datetime.now(timezone.utc).isoformat(),
        "cutoffs": {"event_conf": s.auto_accept_event_conf, "club_conf": s.auto_accept_club_conf,
                    "club_agree_deg": s.auto_accept_club_agree_deg},
        "events": assess_events(preds, s.auto_accept_event_conf),
        "club": None,
        "bulk_accepted_at": None,
    }
    try:
        row = latest_club_track(db, swing.id)
        if row is not None:
            track = club_mod.ShaftTrack.from_npz(get_storage().get_bytes(row.track_uri))
            line = None
            active = active_club_model(db)
            if active.checkpoint_uri and row.model_id == active.id:
                line_row = db.scalar(select(ClubTrack).where(ClubTrack.swing_id == swing.id,
                                                             ClubTrack.model_id == club_model(db).id)
                                     .order_by(ClubTrack.created_at.desc()).limit(1))
                if line_row is not None:
                    line = club_mod.ShaftTrack.from_npz(get_storage().get_bytes(line_row.track_uri))
            frames = {et: p.frame_index for et, p in preds.items()}
            review["club"] = assess_club(track, line, frames, s.auto_accept_club_conf, s.auto_accept_club_agree_deg)
            review["club_model_id"] = str(row.model_id)
    except Exception:
        log.exception("shaft assessment failed for swing %s", swing.id)
    swing.auto_review = review
    db.commit()
    return review


def swings_needing_assessment(db: Session) -> list[uuid.UUID]:
    has_pose = select(PoseSequence.swing_id).distinct()
    rows = db.execute(select(Swing.id, Swing.auto_review).where(Swing.id.in_(has_pose))).all()
    return [sid for sid, r in rows if not r or r.get("version") != ASSESS_VERSION]


def assess_all(db: Session, on_stage=lambda s: None) -> int:
    ids = swings_needing_assessment(db)
    for n, sid in enumerate(ids, 1):
        swing = db.get(Swing, sid)
        if swing is not None:
            assess_swing(db, swing)
        on_stage(f"assess {n}/{len(ids)}")
    return len(ids)


# --- What's still pending ----------------------------------------------------------------------


def pending_items(db: Session, swing: Swing) -> dict:
    """Unsure items nobody has handled yet: events not corrected (and the swing not marked
    reviewed), shaft frames without a fix or check. Empty once bulk-accepted."""
    from app.pipeline.run import club_labels, event_corrections

    r = swing.auto_review or {}
    out = {"events": [], "club": []}
    if not r or r.get("bulk_accepted_at"):
        return out
    unsure_ev = (r.get("events") or {}).get("unsure") or {}
    if unsure_ev and not _is_human_reviewed(db, swing.id):
        fixed = {et.value for et in event_corrections(db, swing.id)}
        out["events"] = [{"event": et, "confidence": c} for et, c in unsure_ev.items() if et not in fixed]
    unsure_club = (r.get("club") or {}).get("unsure") or []
    if unsure_club:
        checked = set(club_labels(db, swing.id))
        out["club"] = [u for u in unsure_club if u["frame"] not in checked]
    return out


def reasons(items: dict) -> list[str]:
    out = [f"{_label(e['event'])}: {round(e['confidence'] * 100)}% sure" for e in items["events"]]
    out += [f"Shaft at {_label(u['event']).lower()}: {u['reason']}" for u in items["club"]]
    return out


def _user_swings(db: Session, user_id: uuid.UUID):
    return (select(Swing).join(RecordingSession, RecordingSession.id == Swing.session_id)
            .where(RecordingSession.user_id == user_id))


def review_list(db: Session, user_id: uuid.UUID) -> list[tuple[Swing, list[str]]]:
    swings = db.scalars(_user_swings(db, user_id).where(Swing.auto_review.is_not(None))
                        .order_by(Swing.created_at.desc())).all()
    out = []
    for sw in swings:
        items = pending_items(db, sw)
        if items["events"] or items["club"]:
            out.append((sw, reasons(items)))
    return out


def accept_all(db: Session, user_id: uuid.UUID) -> int:
    """Accept everything still pending on the review list (the models' own answers). This is not
    a human check: it trains at the auto-accept weight and never triggers a retrain."""
    now = datetime.now(timezone.utc).isoformat()
    n = 0
    for sw, _ in review_list(db, user_id):
        sw.auto_review = {**sw.auto_review, "bulk_accepted_at": now}  # reassign: JSONB change tracking
        n += 1
    db.commit()
    return n


# --- What training may use ---------------------------------------------------------------------


def events_auto_accepted(db: Session, swing: Swing) -> bool:
    """The swing's events count as auto-accepted training data: assessed, not human-reviewed, and
    every unsure event fixed by you or bulk-accepted."""
    from app.pipeline.run import event_corrections

    r = swing.auto_review or {}
    if not r or _is_human_reviewed(db, swing.id):
        return False
    if r.get("bulk_accepted_at"):
        return True
    unsure = set(((r.get("events") or {}).get("unsure") or {}))
    return unsure <= {et.value for et in event_corrections(db, swing.id)}


def auto_event_swing_ids(db: Session) -> list[uuid.UUID]:
    swings = db.scalars(select(Swing).where(Swing.auto_review.is_not(None)).order_by(Swing.created_at)).all()
    return [sw.id for sw in swings if events_auto_accepted(db, sw)]


def auto_accepted_events(db: Session, swing: Swing) -> set[str]:
    """Events to badge "auto-accepted, tap to fix" (not corrected, swing not human-reviewed)."""
    from app.pipeline.run import event_corrections

    r = swing.auto_review or {}
    if not r or _is_human_reviewed(db, swing.id):
        return set()
    ev = r.get("events") or {}
    accepted = set(ev.get("accepted") or [])
    if r.get("bulk_accepted_at"):
        accepted |= set(ev.get("unsure") or {})
    return accepted - {et.value for et in event_corrections(db, swing.id)}


def club_auto_frames(db: Session, swing_id: uuid.UUID) -> dict[int, float]:
    """Auto- (and bulk-) accepted shaft directions {frame: degrees}, minus frames you labelled."""
    from app.pipeline.run import club_labels

    sw = db.get(Swing, swing_id)
    r = (sw.auto_review if sw else None) or {}
    club = r.get("club") or {}
    out = {int(f): float(d) for f, d in (club.get("accepted") or {}).items() if d is not None}
    if r.get("bulk_accepted_at"):
        out.update({int(u["frame"]): float(u["angle_deg"]) for u in club.get("unsure") or []
                    if u.get("angle_deg") is not None})
    for f in club_labels(db, swing_id):
        out.pop(f, None)
    return out


# --- Untagged nudge ----------------------------------------------------------------------------


def nudge_window_start(day_start: datetime | None, now: datetime | None = None) -> datetime:
    """Start of the nudge window: the golfer's local midnight (from the browser) minus
    `untagged_nudge_days - 1` days. A missing or implausible midnight falls back to 24 hours ago."""
    now = now or datetime.now(timezone.utc)
    if day_start is not None and day_start.tzinfo is None:
        day_start = day_start.replace(tzinfo=timezone.utc)
    if day_start is None or not (now - timedelta(hours=26) <= day_start <= now):
        day_start = now - timedelta(hours=24)
    return day_start - timedelta(days=max(1, get_settings().untagged_nudge_days) - 1)


def untagged_swings(db: Session, user_id: uuid.UUID, since: datetime) -> list[Swing]:
    """Processed swings since `since` with no outcome tag. Never auto-filled."""
    has_pose = select(PoseSequence.swing_id).distinct()
    tagged = select(ShotOutcome.swing_id).where(or_(ShotOutcome.shape.is_not(None),
                                                     ShotOutcome.start_line.is_not(None),
                                                     ShotOutcome.contact.is_not(None)))
    return list(db.scalars(_user_swings(db, user_id).where(and_(
        Swing.created_at >= since, Swing.id.in_(has_pose), Swing.id.not_in(tagged)))
        .order_by(Swing.created_at.desc())).all())


def swing_name(db: Session, swing: Swing) -> str:
    v = db.get(Video, swing.video_ids[0])
    return (v.original_filename if v and v.original_filename else None) or f"Swing {str(swing.id)[:8]}"

