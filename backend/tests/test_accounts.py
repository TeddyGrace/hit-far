"""Multiple accounts: invite links, the Account page (password, handedness), admin-only shared-model
actions, and the per-golfer duplicate check."""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import auth, jobs, worker
from app.db import get_sessionmaker
from app.models import Invite, Job, Model, User, Video
from app.pipeline import run as run_mod
from tests.test_api import _upload, fake_pose, sample_video  # noqa: F401  (fixtures)
from tests.test_users import _add_user, _login


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Bad tokens and passwords sleep a second to slow guessing; tests don't need to wait."""
    monkeypatch.setattr(auth.time, "sleep", lambda s: None)


def _invite(client) -> dict:
    r = client.post("/api/users/invites")
    assert r.status_code == 201, r.text
    return r.json()


def _accept(client, token, username, password="golfer-pw-1"):
    return client.post("/api/auth/invite/accept", json={"token": token, "username": username, "password": password})


def test_invite_signs_up_a_golfer_once(authed):
    inv = _invite(authed)
    assert inv["status"] == "open" and inv["created_by"] == "owner" and len(inv["token"]) >= 30
    with get_sessionmaker()() as db:  # only the hash is stored
        row = db.get(Invite, inv["id"])
        assert row.token_hash == auth.hash_token(inv["token"]) and inv["token"] not in row.token_hash
        assert row.expires_at - datetime.now(timezone.utc) > timedelta(days=6, hours=23)
    assert "token" not in authed.get("/api/users/invites").json()[0]  # shown once, at creation

    authed.post("/api/auth/logout")
    assert authed.post("/api/auth/invite/check", json={"token": inv["token"]}).status_code == 200
    r = _accept(authed, inv["token"], " Alex ")
    assert r.status_code == 200, r.text
    assert r.json()["username"] == "alex" and r.json()["is_admin"] is False
    assert authed.get("/api/auth/me").json()["username"] == "alex"  # signed straight in
    assert authed.get("/api/sessions").json() == []

    # Single use: neither check nor accept works again.
    authed.post("/api/auth/logout")
    assert authed.post("/api/auth/invite/check", json={"token": inv["token"]}).status_code == 404
    assert _accept(authed, inv["token"], "sam").status_code == 404
    assert _login(authed, "alex", "golfer-pw-1").status_code == 200

    _login(authed, "owner", "test-pw")
    row = authed.get("/api/users/invites").json()[0]
    assert row["status"] == "used" and row["used_by"] == "alex"


def test_expired_and_unknown_invites_are_refused(authed):
    inv = _invite(authed)
    with get_sessionmaker()() as db:
        db.get(Invite, inv["id"]).expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        db.commit()
    assert authed.get("/api/users/invites").json()[0]["status"] == "expired"
    authed.post("/api/auth/logout")
    for token in (inv["token"], "not-a-real-token", ""):
        assert authed.post("/api/auth/invite/check", json={"token": token}).status_code == 404
        assert _accept(authed, token, "late").status_code == 404
    with get_sessionmaker()() as db:
        assert db.scalar(select(User).where(User.username == "late")) is None


def test_a_failed_sign_up_keeps_the_invite(authed):
    inv = _invite(authed)
    authed.post("/api/auth/logout")
    assert _accept(authed, inv["token"], "OWNER").status_code == 409  # taken
    assert _accept(authed, inv["token"], "bad name!").status_code == 422
    assert _accept(authed, inv["token"], "jo", password="short").status_code == 422
    assert _accept(authed, inv["token"], "jo").status_code == 200  # still usable after the failures


def test_revoking_an_invite(authed):
    inv = _invite(authed)
    assert authed.delete(f"/api/users/invites/{inv['id']}").status_code == 204
    assert authed.get("/api/users/invites").json() == []
    used = _invite(authed)
    authed.post("/api/auth/logout")
    assert _accept(authed, inv["token"], "nope").status_code == 404
    assert _accept(authed, used["token"], "kim").status_code == 200
    _login(authed, "owner", "test-pw")
    assert authed.delete(f"/api/users/invites/{used['id']}").status_code == 409  # already used


def test_only_admins_invite_and_change_shared_models(authed, monkeypatch):
    inv = _invite(authed)
    with get_sessionmaker()() as db:  # a shared model for the promote check
        shared = Model(name="rule-events", version="test", task="event_segmentation")
        db.add(shared)
        db.commit()
        shared_id = shared.id
    _add_user(monkeypatch, "bob", "bob-password")
    _login(authed, "bob", "bob-password")
    for method, path in [
        ("get", "/api/users/invites"),
        ("post", "/api/users/invites"),
        ("delete", f"/api/users/invites/{inv['id']}"),
        ("post", "/api/training/events"),
        ("post", "/api/training/club"),
        ("post", "/api/swings/redetect-events"),
        ("post", f"/api/models/{shared_id}/promote"),
    ]:
        kw = {"json": {}} if path == "/api/training/events" else {}
        assert getattr(authed, method)(path, **kw).status_code == 403, path
    with get_sessionmaker()() as db:
        assert db.get(Invite, inv["id"]) is not None
        assert db.scalar(select(Job.id).where(Job.type.in_([jobs.JOB_TRAIN_EVENTS, jobs.JOB_TRAIN_CLUB]))) is None
    authed.post("/api/auth/logout")
    assert authed.post("/api/users/invites").status_code == 401

    _login(authed, "owner", "test-pw")
    assert authed.post(f"/api/models/{shared_id}/promote").status_code == 200  # the admin still can


def test_change_own_password_signs_out_other_browsers(client, monkeypatch):
    from app.main import app

    _add_user(monkeypatch, "bob", "bob-password")
    assert _login(client, "bob", "bob-password").status_code == 200
    with TestClient(app) as other:
        assert _login(other, "bob", "bob-password").status_code == 200
        bad = client.post("/api/auth/password", json={"current_password": "wrong-one", "new_password": "x" * 10})
        assert bad.status_code == 403
        short = client.post("/api/auth/password", json={"current_password": "bob-password", "new_password": "short"})
        assert short.status_code == 422
        ok = client.post("/api/auth/password",
                         json={"current_password": "bob-password", "new_password": "bobs-new-pw"})
        assert ok.status_code == 200 and ok.json()["username"] == "bob"
        assert client.get("/api/auth/me").status_code == 200  # this browser stays in
        assert other.get("/api/auth/me").status_code == 401  # the other one is signed out
    assert _login(client, "bob", "bob-password").status_code == 401
    assert _login(client, "bob", "bobs-new-pw").status_code == 200
    # Nobody else's password changed.
    assert _login(client, "owner", "test-pw").status_code == 200


def test_cookies_from_before_password_versions_still_work(authed):
    with get_sessionmaker()() as db:
        uid = db.scalar(select(User.id).where(User.username == "owner"))
    authed.cookies.set(auth.COOKIE_NAME, auth._signer(auth.get_settings()).dumps({"uid": str(uid)}))
    assert authed.get("/api/auth/me").json()["username"] == "owner"


def test_handedness_is_per_golfer_and_reanalyses_their_swings(authed, sample_video, fake_pose,  # noqa: F811
                                                            monkeypatch):
    _upload(authed, sample_video)
    assert worker.run_once("worker") is True
    me = authed.get("/api/auth/me").json()
    assert me["handedness"] == "right" and me["default_handedness"] == "right"
    assert authed.patch("/api/auth/me", json={"handedness": "right"}).json()["swings_queued"] == 0
    assert authed.patch("/api/auth/me", json={"handedness": "middle"}).status_code == 422

    _add_user(monkeypatch, "bob", "bob-password")
    seen: list[str] = []
    real = run_mod.compute_metrics
    monkeypatch.setattr(run_mod, "compute_metrics",
                        lambda pose, events, handedness, **kw: seen.append(handedness) or real(pose, events, handedness, **kw))

    _login(authed, "bob", "bob-password")  # bob going left-handed touches only bob (who has no swings)
    r = authed.patch("/api/auth/me", json={"handedness": "left"}).json()
    assert r["handedness"] == "left" and r["swings_queued"] == 0
    assert worker.run_once("worker") is False

    _login(authed, "owner", "test-pw")
    assert authed.get("/api/auth/me").json()["handedness"] == "right"
    r = authed.patch("/api/auth/me", json={"handedness": "left"}).json()
    assert r["handedness"] == "left" and r["swings_queued"] == 1
    with get_sessionmaker()() as db:
        job = db.scalar(select(Job).where(Job.type == jobs.JOB_DETECT_EVENTS))
        owner_id = db.scalar(select(User.id).where(User.username == "owner"))
        assert job.payload["retrain_user"] == str(owner_id)
    worker.run_once("worker")  # re-detect events + recompute metrics as a lefty
    assert seen == ["left"]
    with get_sessionmaker()() as db:  # ...then the owner's outcome models retrain
        retrain = db.scalar(select(Job).where(Job.type == jobs.JOB_TRAIN_OUTCOMES))
        assert retrain is not None and retrain.payload["user_id"] == str(owner_id)
        swing_session = db.scalar(select(Video.session_id).limit(1))
        assert run_mod.handedness_for_session(db, swing_session) == "left"
    users = {u["username"]: u["handedness"] for u in authed.get("/api/users").json()}
    assert users == {"owner": "left", "bob": "left"}


def test_duplicate_check_is_per_golfer(authed, sample_video, fake_pose, monkeypatch):  # noqa: F811
    _, mine = _upload(authed, sample_video)
    assert worker.run_once("worker") is True
    _add_user(monkeypatch, "bob", "bob-password")
    _login(authed, "bob", "bob-password")

    sess, theirs = _upload(authed, sample_video, name="same-clip.mp4")  # bob uploads the same file
    assert worker.run_once("worker") is True
    v = authed.get(f"/api/sessions/{sess['id']}").json()["videos"][0]
    assert v["status"] == "preprocessed", v  # not a duplicate: it's bob's first copy

    sess2, _ = _upload(authed, sample_video, name="again.mp4")  # bob's own duplicate is refused
    worker.run_once("worker")
    v2 = authed.get(f"/api/sessions/{sess2['id']}").json()["videos"][0]
    assert v2["status"] == "failed" and "duplicate" in v2["error"]
    assert mine["id"] not in v2["error"] and theirs["id"] in v2["error"]  # names bob's copy, never the owner's

    with get_sessionmaker()() as db:  # separate files, so deleting one golfer's video can't remove the other's
        uris = {db.get(Video, mine["id"]).file_uri, db.get(Video, theirs["id"]).file_uri}
        assert len(uris) == 2

    # Bob deleting his copy leaves the owner's video playable.
    assert authed.delete(f"/api/videos/{theirs['id']}").status_code in (200, 204)
    with get_sessionmaker()() as db:
        from app.storage import get_storage

        assert get_storage().exists(db.get(Video, mine["id"]).file_uri)
