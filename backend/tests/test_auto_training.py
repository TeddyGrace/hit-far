"""Hands-off retraining: what queues the event model, club detector and outcome models by themselves."""

import uuid

from app import jobs, worker
from app.config import get_settings
from app.db import get_sessionmaker
from app.models import Job, JobStatus, Label
from app.pipeline.run import EVENT_LABEL_TASK
from app.training import train_events as te
from tests.test_api import _upload, fake_pose, sample_video  # noqa: F401  (fixtures)


def _review(db, sid, reviewed=True):
    db.add(Label(task=te.REVIEW_LABEL_TASK, target_type="swing", target_id=sid, corrected_value={"reviewed": reviewed}))
    db.commit()


def _fix(db, sid, frame=10):
    db.add(Label(task=EVENT_LABEL_TASK, target_type="swing", target_id=sid,
                 corrected_value={"event_type": "top", "frame_index": frame}))
    db.commit()


def _event_jobs(db):
    return db.query(Job).filter(Job.type == jobs.JOB_TRAIN_EVENTS).order_by(Job.created_at).all()


def test_event_model_retrains_every_few_changes(client):
    every = get_settings().events_retrain_every
    assert 1 < every <= 5  # small batches, not every single change
    a, b = uuid.uuid4(), uuid.uuid4()
    with get_sessionmaker()() as db:
        for _ in range(every - 1):
            _review(db, uuid.uuid4())
        assert te.maybe_queue_training(db) is None  # below the threshold
        _review(db, a)
        job = te.maybe_queue_training(db)
        assert job is not None and job.payload["config"] == te.AUTO_CONFIG and job.max_attempts == 2
        _review(db, b)
        assert te.changes_since_training(db) == 1
        for _ in range(every):
            _fix(db, a)
        assert te.maybe_queue_training(db) is None  # one run already queued

        job.status = JobStatus.done
        db.commit()
        # Changes that came in while that run was pending are picked up once it's done.
        job = te.maybe_queue_training(db)
        assert job is not None
        job.status = JobStatus.done
        db.commit()
        # Fixes on a swing nobody reviewed aren't training data, so they don't count.
        for _ in range(every):
            _fix(db, uuid.uuid4())
        assert te.changes_since_training(db) == 0
        assert te.maybe_queue_training(db) is None
        # Fixes on reviewed swings, and un-reviewing a swing, do.
        for _ in range(every - 1):
            _fix(db, a)
        _review(db, b, reviewed=False)
        assert te.changes_since_training(db) == every
        assert te.maybe_queue_training(db) is not None
        assert len(_event_jobs(db)) == 3


def test_failed_event_run_is_retried_once_the_data_grows(client):
    with get_sessionmaker()() as db:
        job = te.queue_training(db)
        job.status = JobStatus.failed
        db.commit()
        assert te.maybe_queue_training(db) is None  # nothing new: not stuck in a retry loop
        for _ in range(get_settings().events_retrain_every):
            _review(db, uuid.uuid4())
        assert te.maybe_queue_training(db) is not None


def test_follow_up_run_after_training_finishes(client):
    """Changes made while a run was pending are picked up once it ends."""
    with get_sessionmaker()() as db:
        job = te.queue_training(db)
        db.commit()
        for _ in range(get_settings().events_retrain_every):
            _review(db, uuid.uuid4())
        assert te.maybe_queue_training(db) is None  # pending
        job.status = JobStatus.done
        db.commit()
    worker._queue_follow_up_training(jobs.JOB_TRAIN_EVENTS)
    with get_sessionmaker()() as db:
        assert len(_event_jobs(db)) == 2 and jobs.pending(db, jobs.JOB_TRAIN_EVENTS)


def test_reviewing_and_fixing_queue_event_training(authed, sample_video, fake_pose, monkeypatch):  # noqa: F811
    monkeypatch.setattr(get_settings(), "events_retrain_every", 1)
    sess, _ = _upload(authed, sample_video)
    worker.run_once("worker")
    swing_id = authed.get(f"/api/sessions/{sess['id']}").json()["videos"][0]["swing_id"]
    with get_sessionmaker()() as db:
        assert not _event_jobs(db)  # an unreviewed swing isn't event training data

    assert authed.put(f"/api/swings/{swing_id}/review", json={"reviewed": True}).status_code == 200
    with get_sessionmaker()() as db:
        runs = _event_jobs(db)
        assert len(runs) == 1 and runs[0].payload.get("auto") is True
        runs[0].status = JobStatus.done
        db.commit()

    frame = authed.get(f"/api/swings/{swing_id}").json()["events"][0]["frame_index"]
    r = authed.put(f"/api/swings/{swing_id}/events/address", json={"frame_index": frame})
    assert r.status_code == 200, r.text
    with get_sessionmaker()() as db:
        assert len(_event_jobs(db)) == 2


def test_startup_queues_a_due_event_retrain(client):
    from app.automation import queue_startup_jobs

    with get_sessionmaker()() as db:
        job = te.queue_training(db)  # an earlier run (so this isn't the first-run case)
        job.status = JobStatus.done
        db.commit()
        assert jobs.JOB_TRAIN_EVENTS not in queue_startup_jobs(db)
        for _ in range(get_settings().events_retrain_every):
            _review(db, uuid.uuid4())
        assert jobs.JOB_TRAIN_EVENTS in queue_startup_jobs(db)
        assert jobs.JOB_TRAIN_EVENTS not in queue_startup_jobs(db)  # already queued


def test_small_batch_thresholds():
    s = get_settings()
    assert s.outcome_retrain_every <= 3 and s.club_retrain_every <= 10 and s.club_retrain_new_swings <= 5
