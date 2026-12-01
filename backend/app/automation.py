"""Hands-off housekeeping queued at API start-up."""

import logging
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app import jobs
from app.models import Job, JobStatus, Model, PoseSequence, RecordingSession, Swing
from app.outcomes.service import maybe_queue_training, users_with_stale_models
from app.pipeline.registry import TASK_EVENTS
from app.pipeline.run import swings_needing_club, swings_needing_metrics

log = logging.getLogger(__name__)


def queue_club_retrack(db: Session) -> int:
    """Queue `track_club` for every swing without a track from the active club model (one job per
    swing; the last one retrains the outcome models with the new club metrics)."""
    pending = set(db.scalars(select(Job.subject_id).where(
        Job.type == jobs.JOB_TRACK_CLUB, Job.status.in_([JobStatus.queued, JobStatus.running]))).all())
    todo = [s for s in swings_needing_club(db) if s not in pending]
    for n, sid in enumerate(todo, 1):
        jobs.enqueue(db, jobs.JOB_TRACK_CLUB, {"swing_id": str(sid), "retrain_after": n == len(todo)},
                     subject_id=sid)
    return len(todo)


def queue_handedness_change(db: Session, user_id: uuid.UUID) -> int:
    """A golfer changed hands: re-detect events and recompute metrics for each of their swings with
    pose (one `detect_events` job per swing; the last one retrains their outcome models)."""
    has_pose = select(PoseSequence.swing_id).distinct()
    ids = db.scalars(select(Swing.id).join(RecordingSession, RecordingSession.id == Swing.session_id)
                     .where(RecordingSession.user_id == user_id, Swing.id.in_(has_pose))
                     .order_by(Swing.created_at)).all()
    for n, sid in enumerate(ids, 1):
        payload: dict = {"swing_id": str(sid)}
        if n == len(ids):
            payload["retrain_user"] = str(user_id)
        jobs.enqueue(db, jobs.JOB_DETECT_EVENTS, payload, subject_id=sid)
    return len(ids)


def queue_startup_jobs(db: Session) -> list[str]:
    queued = []
    # A metric formula change (PIPELINE_VERSION bump) leaves existing swings without current
    # metrics; recompute them from cached pose. The worker retrains outcome models afterwards.
    if swings_needing_metrics(db) and jobs.enqueue_once(db, jobs.JOB_RECOMPUTE_METRICS, {}):
        queued.append(jobs.JOB_RECOMPUTE_METRICS)
    # Club tracking for swings processed before the tracker existed (or before a tracker version
    # bump, or a newly promoted club detector).
    n = queue_club_retrack(db)
    if n:
        queued.append(f"{jobs.JOB_TRACK_CLUB} x{n}")
    # Auto-accept verdicts (app.review) for swings processed before it existed.
    from app.review import swings_needing_assessment

    if swings_needing_assessment(db) and jobs.enqueue_once(db, jobs.JOB_ASSESS_SWINGS, {}):
        queued.append(jobs.JOB_ASSESS_SWINGS)
    # Impact sound (contact suggestions) for swings processed before it existed or by an older version.
    from app.pipeline.impact_sound import swings_needing_sound

    if swings_needing_sound(db) and jobs.enqueue_once(db, jobs.JOB_IMPACT_SOUND, {}):
        queued.append(jobs.JOB_IMPACT_SOUND)
    # Club detector (stage 2): train once its data gate is met and there's new data.
    from app.training.train_club import queue_training, should_train

    ok, st = should_train(db)
    if ok:
        queue_training(db, st)
        queued.append(jobs.JOB_TRAIN_CLUB)
    # Outcome models trained under an older problem definition (PROBLEMS_VERSION bump): retrain.
    stale = [uid for uid in users_with_stale_models(db) if maybe_queue_training(db, uid, force=True)]
    if stale:
        queued.append(f"{jobs.JOB_TRAIN_OUTCOMES} x{len(stale)}")
    # Event model: the first training run, once, if nothing trained exists and no run was ever
    # attempted; after that it retrains by itself as reviewed swings and event fixes come in (a
    # failed run is retried the same way, once the data has grown).
    from app.training import train_events

    trained = db.scalar(select(Model.id).where(Model.task == TASK_EVENTS, Model.checkpoint_uri.is_not(None)).limit(1))
    attempted = db.scalar(select(Job.id).where(Job.type == jobs.JOB_TRAIN_EVENTS).limit(1))
    if (trained is None and attempted is None) or train_events.should_train(db)[0]:
        train_events.queue_training(db)
        queued.append(jobs.JOB_TRAIN_EVENTS)
    db.commit()
    if queued:
        log.info("queued at startup: %s", ", ".join(queued))
    return queued
