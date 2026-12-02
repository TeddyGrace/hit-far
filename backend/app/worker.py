"""Background worker: `python -m app.worker [worker|trainer]`.

Runs as its own Railway service (same image as the API). The `trainer` role only consumes
training jobs, so long training runs never block swing processing.
"""

import logging
import os
import signal
import sys
import time
import traceback
import uuid

from app import jobs
from app.config import get_settings
from app.db import get_sessionmaker
from app.pipeline.run import (
    PermanentError,
    process_video,
    recompute_all_metrics,
    redetect_events,
    track_club,
)

log = logging.getLogger("hitfar.worker")
_stop = False


def _handle_signal(signum, frame):  # noqa: ARG001
    global _stop
    _stop = True
    log.info("shutdown requested; finishing current job")


def run_job(job_id: uuid.UUID, type_: str, payload: dict) -> None:
    Session = get_sessionmaker()
    with Session() as db, Session() as status_db:
        def on_stage(stage: str) -> None:
            jobs.set_stage(status_db, job_id, stage)

        if type_ == jobs.JOB_PROCESS_VIDEO:
            process_video(db, uuid.UUID(payload["video_id"]), force=payload.get("force", False), on_stage=on_stage)
            from app.training.train_club import maybe_queue_training

            maybe_queue_training(db)  # more swings may open the club detector's data gate
        elif type_ == jobs.JOB_DETECT_EVENTS:
            redetect_events(db, uuid.UUID(payload["swing_id"]))
            if payload.get("retrain_user"):  # the last swing of a handedness change
                from app.outcomes.service import maybe_queue_training

                maybe_queue_training(db, uuid.UUID(payload["retrain_user"]), force=True)
        elif type_ == jobs.JOB_RECOMPUTE_METRICS:
            recompute_all_metrics(db, on_stage=on_stage)
            from app.outcomes.service import queue_training_all

            queue_training_all(db)  # features changed: retrain outcome models
        elif type_ == jobs.JOB_TRACK_CLUB:
            track_club(db, uuid.UUID(payload["swing_id"]), on_stage=on_stage)
            from app.outcomes.service import queue_training_all

            if payload.get("retrain_after"):
                queue_training_all(db)
        elif type_ == jobs.JOB_ASSESS_SWINGS:
            from app.review import assess_all

            assess_all(db, on_stage=on_stage)
        elif type_ == jobs.JOB_IMPACT_SOUND:
            import tempfile
            from pathlib import Path

            from app.pipeline import impact_sound

            ids = ([uuid.UUID(payload["swing_id"])] if payload.get("swing_id")
                   else impact_sound.swings_needing_sound(db))
            tally: dict[str, int] = {}
            for n, sid in enumerate(ids, 1):
                on_stage(f"sound {n}/{len(ids)}")
                with tempfile.TemporaryDirectory(prefix="hitfar-") as tmp:
                    try:
                        r = impact_sound.analyze_swing(db, sid, Path(tmp))
                        status = r["status"] if r else "skipped"
                    except Exception:  # one unreadable upload never blocks the rest
                        db.rollback()
                        log.exception("impact sound failed for swing %s", sid)
                        status = "failed"
                tally[status] = tally.get(status, 0) + 1
            log.info("impact sound: %d swing(s): %s", len(ids),
                     ", ".join(f"{k} {v}" for k, v in sorted(tally.items())) or "none due")
        elif type_ == jobs.JOB_TRAIN_OUTCOMES:
            from app.outcomes.service import run_outcome_training

            run_outcome_training(db, payload, on_stage=on_stage)
        elif type_ == jobs.JOB_TRAIN_EVENTS:
            from app.training.train_events import run_training

            run_training(db, payload, on_stage=on_stage)
        elif type_ == jobs.JOB_TRAIN_CLUB:
            from app.training.train_club import run_club_training

            run_club_training(db, payload, on_stage=on_stage)
        else:
            raise PermanentError(f"unknown job type {type_!r}")


def run_once(role: str = "worker") -> bool:
    """Claim and run a single job for this role. Returns False if the queue was empty."""
    s = get_settings()
    Session = get_sessionmaker()
    with Session() as db:
        job = jobs.claim(db, s.job_lock_timeout_s, jobs.ROLE_JOB_TYPES[role])
        if job is None:
            return False
        job_id, type_, payload = job.id, job.type, dict(job.payload)
    log.info("running job %s %s %s", job_id, type_, payload)
    try:
        run_job(job_id, type_, payload)
    except PermanentError as e:
        log.warning("job %s failed permanently: %s", job_id, e)
        with Session() as db:
            jobs.fail(db, job_id, str(e), retryable=False)
    except Exception:
        tb = traceback.format_exc()
        log.error("job %s failed: %s", job_id, tb)
        with Session() as db:
            jobs.fail(db, job_id, tb, retryable=True)
    else:
        with Session() as db:
            jobs.finish(db, job_id)
        log.info("job %s done", job_id)
    if type_ in (jobs.JOB_TRAIN_EVENTS, jobs.JOB_TRAIN_CLUB):
        _queue_follow_up_training(type_)
    return True


def _queue_follow_up_training(type_: str) -> None:
    """Data that arrived while a training run was queued or running didn't trigger a run (one was
    pending), so check again once it has finished or failed."""
    try:
        with get_sessionmaker()() as db:
            if type_ == jobs.JOB_TRAIN_EVENTS:
                from app.training.train_events import maybe_queue_training
            else:
                from app.training.train_club import maybe_queue_training
            maybe_queue_training(db)
    except Exception:
        log.exception("follow-up training check failed")


def main() -> None:
    role = sys.argv[1] if len(sys.argv) > 1 else "worker"
    if role not in jobs.ROLE_JOB_TYPES:
        raise SystemExit(f"unknown role {role!r}; expected one of {sorted(jobs.ROLE_JOB_TYPES)}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    from app.pipeline.pose import ensure_pose_model

    ensure_pose_model()
    from app.resources import THREAD_ENV, available_cpus, memory_limit_mb

    log.info("%s started (cpus=%d, memory_mb=%s, threads=%s)", role, available_cpus(), memory_limit_mb(),
             os.environ.get(THREAD_ENV[0]))
    interval = get_settings().worker_poll_interval_s
    while not _stop:
        try:
            if not run_once(role):
                time.sleep(interval)
        except Exception:
            log.exception("worker loop error")
            time.sleep(interval)


if __name__ == "__main__":
    main()
