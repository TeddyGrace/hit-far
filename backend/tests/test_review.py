"""Confidence-gated auto-accept, the review list, the untagged nudge and the training safeguards."""

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from app import worker
from app.config import get_settings
from app.db import get_sessionmaker
from app.models import EVENT_ORDER, EventType, Label, Swing
from app.pipeline.run import CLUB_LABEL_TASK
from app.review import (
    assess_club,
    assess_events,
    auto_event_swing_ids,
    club_auto_frames,
    events_auto_accepted,
    nudge_window_start,
)
from app.training import train_club as tc
from app.training import train_events as te
from tests.test_api import _upload, fake_pose, sample_video  # noqa: F401  (fixtures)


def _preds(confs: dict) -> dict:
    return {et: SimpleNamespace(confidence=confs.get(et.value, 0.9), frame_index=i * 10)
            for i, et in enumerate(EVENT_ORDER)}


def test_event_cutoff():
    r = assess_events(_preds({"toe_up": 0.59, "impact": 0.6}), cutoff=0.6)
    assert r["unsure"] == {"toe_up": 0.59}
    assert "impact" in r["accepted"] and len(r["accepted"]) == 7
    # A missing prediction is unsure too.
    preds = _preds({})
    del preds[EventType.finish]
    assert assess_events(preds, 0.6)["unsure"] == {"finish": 0.0}


def _track(angles_deg, confs):
    return SimpleNamespace(angle=np.radians(np.array(angles_deg, float)), confidence=np.array(confs, float))


def test_shaft_cutoffs_and_agreement():
    frames = {EventType.address: 0, EventType.top: 1, EventType.impact: 2, EventType.finish: 3}
    track = _track([90, 200, 95, np.nan], [0.95, 0.79, 0.9, 0.9])
    r = assess_club(track, None, frames, conf_cutoff=0.8, agree_deg=6.0)
    assert set(r["accepted"]) == {"0", "2"} and r["accepted"]["0"] == 90.0
    why = {u["event"]: u["reason"] for u in r["unsure"]}
    assert why == {"top": "79% sure", "finish": "shaft not found"}
    # With the detector active, the line tracker must agree (and the wrap at 360 is handled).
    det = _track([2, 200, 95, 10], [0.9, 0.9, 0.9, 0.9])
    line = _track([358, 200, 110, np.nan], [0.9, 0.9, 0.9, 0.9])
    r = assess_club(det, line, frames, conf_cutoff=0.8, agree_deg=6.0)
    assert set(r["accepted"]) == {"0", "1"}
    why = {u["event"]: u["reason"] for u in r["unsure"]}
    assert why == {"impact": "detector and tracker disagree by 15°", "finish": "line tracker lost the shaft"}


def test_nudge_window():
    now = datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc)
    midnight = datetime(2026, 12, 1, 5, 0, tzinfo=timezone.utc)  # New York midnight
    assert nudge_window_start(midnight, now) == midnight
    # Missing or implausible (a week back, or in the future): the last 24 hours.
    assert nudge_window_start(None, now) == now - timedelta(hours=24)
    assert nudge_window_start(now - timedelta(days=7), now) == now - timedelta(hours=24)
    assert nudge_window_start(now + timedelta(hours=1), now) == now - timedelta(hours=24)
    s = get_settings()
    old = s.untagged_nudge_days
    try:
        s.untagged_nudge_days = 3
        assert nudge_window_start(midnight, now) == midnight - timedelta(days=2)
    finally:
        s.untagged_nudge_days = old


def test_training_weights():
    s = get_settings()
    assert te.TrainConfig().auto_weight == s.auto_accept_event_weight < te.TrainConfig().user_weight
    assert 1 < tc.ClubTrainConfig().auto_weight == s.auto_accept_club_weight < tc.ClubTrainConfig().human_weight
    mk = lambda src, split="train": te.Sample(np.zeros((1, 1, 2)), np.zeros((1, 1)), [], src, src, split=split)  # noqa: E731
    cfg = te.TrainConfig(user_weight=4, auto_weight=2)
    got = te.weighted_train_set([mk("golfdb"), mk("self"), mk("auto"), mk("self", "test")], cfg)
    assert [x.source for x in got].count("self") == 4
    assert [x.source for x in got].count("auto") == 2
    assert [x.source for x in got].count("golfdb") == 1
    d = SimpleNamespace(human=np.array([True, False, False]), auto=np.array([False, True, False]))
    ccfg = tc.ClubTrainConfig(human_weight=5, auto_weight=2)
    assert [tc.item_weight(d, k, ccfg) for k in range(3)] == [5, 2, 1]


def _review(authed):
    return authed.get("/api/review").json()


def test_auto_accept_review_list_and_safeguards(authed, sample_video, fake_pose, monkeypatch):
    _upload(authed, sample_video)
    assert worker.run_once() is True
    swing_id = _review(authed)["untagged"]["swings"][0]["swing_id"]
    with get_sessionmaker()() as db:
        sw = db.get(Swing, uuid.UUID(swing_id))
        r = sw.auto_review
        assert r["version"] == 1 and r["bulk_accepted_at"] is None
        unsure = set(r["events"]["unsure"])
    # The rule baseline is never sure about toe-up (confidence <= 0.5), so the swing needs a look.
    assert "toe_up" in unsure
    rv = _review(authed)
    assert rv["count"] == 1 and rv["swings"][0]["swing_id"] == swing_id
    assert any(x.startswith("Toe up: ") for x in rv["swings"][0]["reasons"])

    detail = authed.get(f"/api/swings/{swing_id}").json()
    badges = {e["event_type"]: e["auto_accepted"] for e in detail["events"]}
    assert badges["toe_up"] is False
    assert all(badges[et] for et in badges if et not in unsure)

    # Fixing an unsure event takes it off the list (and a fix never shows the badge).
    toe_up = next(e for e in detail["events"] if e["event_type"] == "toe_up")["frame_index"]
    authed.put(f"/api/swings/{swing_id}/events/toe_up", json={"frame_index": toe_up})  # "set here"
    rv = _review(authed)
    assert not any(x.startswith("Toe up: ") for x in (rv["swings"][0]["reasons"] if rv["count"] else []))

    with get_sessionmaker()() as db:
        before = te.changes_since_training(db)
        club_before = tc.data_status(db)["labelled_frames"]

    # Accept the rest: the list empties, but these stay auto-accepted, not human checks.
    assert authed.post("/api/review/accept-all").json()["accepted"] == (1 if rv["count"] else 0)
    assert _review(authed)["count"] == 0
    detail = authed.get(f"/api/swings/{swing_id}").json()
    badges = {e["event_type"]: (e["auto_accepted"], e["corrected"]) for e in detail["events"]}
    assert badges["toe_up"] == (False, True)
    assert all(a for et, (a, c) in badges.items() if not c)

    with get_sessionmaker()() as db:
        sw = db.get(Swing, uuid.UUID(swing_id))
        assert events_auto_accepted(db, sw)
        assert auto_event_swing_ids(db) == [sw.id]
        assert te.reviewed_swing_ids(db) == []  # not a human review
        # Auto-accepts never count toward a retrain trigger.
        assert te.changes_since_training(db) == before
        assert tc.data_status(db)["labelled_frames"] == club_before == 0
        # The event model trains on it at the lower weight, never held out.
        samples = te.user_samples(db)
        assert [(x.source, x.split) for x in samples] == [("auto", "train")]

    # Marking the events reviewed makes it a human-checked swing: badges go, held-out eligible.
    authed.put(f"/api/swings/{swing_id}/review", json={"reviewed": True})
    detail = authed.get(f"/api/swings/{swing_id}").json()
    assert not any(e["auto_accepted"] for e in detail["events"])
    with get_sessionmaker()() as db:
        assert auto_event_swing_ids(db) == []
        assert [x.source for x in te.user_samples(db)] == ["self"]


def test_shaft_auto_frames_yield_to_your_checks(authed, sample_video, fake_pose):
    _upload(authed, sample_video)
    worker.run_once()
    swing_id = _review(authed)["untagged"]["swings"][0]["swing_id"]
    with get_sessionmaker()() as db:
        sw = db.get(Swing, uuid.UUID(swing_id))
        sw.auto_review = {**sw.auto_review, "club": {
            "accepted": {"10": 90.0, "20": 120.0},
            "unsure": [{"frame": 30, "event": "impact", "reason": "40% sure", "angle_deg": 95.0}]}}
        db.commit()
        assert club_auto_frames(db, sw.id) == {10: 90.0, 20: 120.0}
        assert any("Shaft at impact: 40% sure" in x for s in _review(authed)["swings"] for x in s["reasons"])
        # Your check on a frame wins over the auto-accept, and settles the unsure one.
        for f in (20, 30):
            db.add(Label(task=CLUB_LABEL_TASK, target_type="swing", target_id=sw.id,
                         corrected_value={"frame_index": f, "angle_deg": 100.0, "confirmed": False}))
        db.commit()
        assert club_auto_frames(db, sw.id) == {10: 90.0}
        assert not any("Shaft at" in x for s in _review(authed)["swings"] for x in s["reasons"])
        # Auto frames never count as labelled frames for the club detector's gate or trigger.
        assert tc.data_status(db)["labelled_frames"] == 2


def test_untagged_nudge(authed, sample_video, fake_pose):
    _upload(authed, sample_video)
    worker.run_once()
    u = _review(authed)["untagged"]
    assert u["count"] == 1 and u["days"] == get_settings().untagged_nudge_days
    sid = u["swings"][0]["swing_id"]
    # Never auto-filled: the swing has no outcome until you tag it.
    assert authed.get(f"/api/swings/{sid}").json()["outcome"] is None
    assert authed.put(f"/api/swings/{sid}/outcome", json={"shape": "hook"}).status_code == 200
    assert _review(authed)["untagged"]["count"] == 0


def test_startup_assesses_old_swings(authed, sample_video, fake_pose):
    from app import jobs
    from app.automation import queue_startup_jobs

    _upload(authed, sample_video)
    worker.run_once()
    with get_sessionmaker()() as db:
        sw = db.scalars(__import__("sqlalchemy").select(Swing)).first()
        sw.auto_review = None
        db.commit()
        assert jobs.JOB_ASSESS_SWINGS in queue_startup_jobs(db)
    while worker.run_once():
        pass
    with get_sessionmaker()() as db:
        assert db.get(Swing, sw.id).auto_review["version"] == 1


@pytest.mark.parametrize("cutoff,expect_listed", [(0.0, False), (0.99, True)])
def test_event_cutoff_is_configurable(authed, sample_video, fake_pose, monkeypatch, cutoff, expect_listed):
    s = get_settings()
    monkeypatch.setattr(s, "auto_accept_event_conf", cutoff)
    monkeypatch.setattr(s, "auto_accept_club_conf", 0.0)
    _upload(authed, sample_video)
    worker.run_once()
    rv = _review(authed)
    events_listed = any(not x.startswith("Shaft") for sw in rv["swings"] for x in sw["reasons"])
    assert events_listed is expect_listed
