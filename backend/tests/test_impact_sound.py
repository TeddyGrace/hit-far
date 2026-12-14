"""Impact sound: finding the click, suggesting contact, and never training on an unconfirmed guess."""

import subprocess
import uuid
import wave

import numpy as np
import pytest
from sqlalchemy import func, select

from app import jobs, worker
from app.db import get_sessionmaker
from app.models import Job, Label, ShotOutcome, Swing
from app.outcomes.features import load_table
from app.outcomes.service import OUTCOME_LABEL_TASK
from app.pipeline import impact_sound as snd
from app.pipeline.ingest import ffmpeg_bin
from tests.synthetic import END_S, FPS, IMPACT_S
from tests.test_api import _upload, fake_pose  # noqa: F401  (fixture)

SR = snd.SR
rng = np.random.default_rng(0)


def _bandpass(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(x.size, 1 / SR)
    spec[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(spec, x.size)


def _clip(kind: str, at: float = 1.2, dur: float = 2.5, attack_ms: float = 0.5) -> np.ndarray:
    """Quiet background noise with one strike at `at` seconds."""
    x = 0.002 * rng.standard_normal(int(dur * SR))
    n = int(0.08 * SR)
    t = np.arange(n) / SR
    rise = np.clip(t / (attack_ms / 1000), 0, 1)
    burst = rng.standard_normal(n) * np.exp(-t / 0.004) * rise
    broad = 0.15 * burst  # every real strike is broadband
    if kind == "solid":
        s = _bandpass(burst, 1500, 3500) + broad
    elif kind == "thin":
        s = _bandpass(burst, 5000, 12000) + broad
    elif kind == "fat":  # turf thud under the click
        s = 0.2 * np.sin(2 * np.pi * 110 * t) * np.exp(-t / 0.015) * rise + _bandpass(burst, 1500, 3500) + broad
    else:
        raise ValueError(kind)
    s = 0.5 * s / np.abs(s).max()
    i = int(at * SR)
    x[i:i + n] += s
    return x.astype(np.float32)


def _stretched(x: np.ndarray, k: int) -> np.ndarray:
    return np.interp(np.arange(x.size * k) / k, np.arange(x.size), x).astype(np.float32)


@pytest.mark.parametrize("kind", ["solid", "thin", "fat"])
def test_finds_the_click_and_reads_its_sound(kind):
    hit = snd.detect_impact(_clip(kind), expected_t=1.15)
    assert hit is not None
    assert abs(hit.t - 1.2) < 0.004
    assert hit.snr_db > 30
    assert snd.rule_contact(vars(hit))[0] == kind


def test_click_found_without_an_impact_event():
    hit = snd.detect_impact(_clip("solid", at=0.7))
    assert hit is not None and abs(hit.t - 0.7) < 0.004


@pytest.mark.parametrize("x", [
    np.zeros(SR * 2, np.float32),  # silence
    (0.01 * rng.standard_normal(SR * 2)).astype(np.float32),  # steady noise, no strike
    _stretched(_clip("solid"), 8),  # slow-mo export: the click slowed and pitched down 8x
    _stretched(_clip("thin"), 8),
], ids=["silence", "noise", "slowmo-solid", "slowmo-thin"])
def test_no_usable_click_gives_nothing(x):
    assert snd.detect_impact(x, expected_t=1.2 * (8 if x.size > SR * 10 else 1)) is None


def test_click_outside_the_impact_window_is_ignored():
    assert snd.detect_impact(_clip("solid", at=0.3), expected_t=2.0) is None


def _write_video(path, audio: np.ndarray | None, seconds: float = END_S, fps: float = FPS):
    cmd = [ffmpeg_bin(), "-y", "-v", "error", "-f", "lavfi", "-i",
           f"testsrc=duration={seconds}:size=320x240:rate={int(fps)}"]
    if audio is not None:
        wav = path.with_suffix(".wav")
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        cmd += ["-i", str(wav), "-c:a", "aac", "-b:a", "128k", "-shortest"]
    cmd += ["-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)
    return path


def test_extract_audio_from_video(tmp_path):
    with_audio = _write_video(tmp_path / "a.mp4", _clip("solid", at=1.2, dur=END_S))
    x = snd.extract_audio(with_audio)
    assert x is not None and abs(x.size / SR - END_S) < 0.1
    hit = snd.detect_impact(x, expected_t=1.2)
    assert hit is not None and abs(hit.t - 1.2) < 0.06  # AAC priming delay
    assert snd.extract_audio(_write_video(tmp_path / "b.mp4", None)) is None


def _feat(kind: str) -> dict:
    return vars(snd.detect_impact(_clip(kind), expected_t=1.2))


def test_personal_model_takes_over_when_it_matches_the_golfers_tags_better():
    # This golfer calls their bright clicks "solid" (a forged or hollow club), so the rules miss.
    examples = [(_feat("thin"), "solid") for _ in range(5)] + [(_feat("fat"), "fat") for _ in range(5)]
    s = snd.suggest(_feat("thin"), examples)
    assert s["method"] == "personal" and s["contact"] == "solid"
    assert s["checked"] == 10 and s["matched"] == 10
    # Too few of their own tags: the rules, flagged as a rough guess.
    s = snd.suggest(_feat("thin"), examples[:3])
    assert s["method"] == "rules" and s["contact"] == "thin" and s["confidence"] == snd.RULES_CONFIDENCE


def test_quiet_when_no_better_than_a_coin_flip():
    examples = [(_feat("thin"), "fat") for _ in range(4)] + [(_feat("thin"), "solid") for _ in range(4)]
    assert snd.suggest(_feat("thin"), examples) is None


def _counts(db, sid):
    return (
        db.scalar(select(func.count()).select_from(ShotOutcome).where(ShotOutcome.swing_id == sid)),
        db.scalar(select(func.count()).select_from(Label).where(Label.task == OUTCOME_LABEL_TASK)),
        db.scalar(select(func.count()).select_from(Job).where(Job.type == jobs.JOB_TRAIN_OUTCOMES)),
    )


def test_suggestion_is_never_a_tag_until_confirmed(authed, fake_pose, tmp_path):  # noqa: F811
    video = _write_video(tmp_path / "swing.mp4", _clip("fat", at=IMPACT_S, dur=END_S))
    sess, v = _upload(authed, video.read_bytes())
    assert worker.run_once() is True
    swing_id = authed.get(f"/api/sessions/{sess['id']}").json()["videos"][0]["swing_id"]
    sid = uuid.UUID(swing_id)

    detail = authed.get(f"/api/swings/{swing_id}").json()
    assert detail["outcome"] is None
    sug = detail["contact_suggestion"]
    assert sug["contact"] == "fat" and sug["method"] == "rules"
    assert abs(sug["t"] - IMPACT_S) < 0.06

    with get_sessionmaker()() as db:
        assert db.get(Swing, sid).impact_sound["status"] == "ok"
        # Not a shot_outcomes row, not a label, no retrain queued, not in the training table's outcomes.
        assert _counts(db, sid) == (0, 0, 0)
        table = load_table(db, db.get(Swing, sid).session.user_id)
        assert sid not in table.outcomes
        user_id = db.get(Swing, sid).session.user_id
        assert snd.confirmed_examples(db, user_id) == []

    # One tap confirms it: an ordinary tag, and the suggestion goes away.
    r = authed.put(f"/api/swings/{swing_id}/outcome", json={"contact": "fat"})
    assert r.status_code == 200 and r.json()["contact"] == "fat"
    detail = authed.get(f"/api/swings/{swing_id}").json()
    assert detail["contact_suggestion"] is None
    with get_sessionmaker()() as db:
        assert len(snd.confirmed_examples(db, user_id)) == 1
        assert sid in load_table(db, user_id).outcomes


def test_golfers_own_tag_wins(authed, fake_pose, tmp_path):  # noqa: F811
    video = _write_video(tmp_path / "swing.mp4", _clip("fat", at=IMPACT_S, dur=END_S))
    sess, _ = _upload(authed, video.read_bytes())
    assert worker.run_once() is True
    swing_id = authed.get(f"/api/sessions/{sess['id']}").json()["videos"][0]["swing_id"]
    authed.put(f"/api/swings/{swing_id}/outcome", json={"contact": "solid"})
    d = authed.get(f"/api/swings/{swing_id}").json()
    assert d["outcome"]["contact"] == "solid" and d["contact_suggestion"] is None


def test_silent_upload_gets_no_suggestion(authed, fake_pose, tmp_path):  # noqa: F811
    sess, _ = _upload(authed, _write_video(tmp_path / "swing.mp4", None).read_bytes())
    assert worker.run_once() is True
    swing_id = authed.get(f"/api/sessions/{sess['id']}").json()["videos"][0]["swing_id"]
    assert authed.get(f"/api/swings/{swing_id}").json()["contact_suggestion"] is None
    with get_sessionmaker()() as db:
        assert db.get(Swing, uuid.UUID(swing_id)).impact_sound["status"] == "no_audio"
        assert snd.swings_needing_sound(db) == []  # analyzed once; not retried at every start-up


# --- Review fixes (Dec 2) -----------------------------------------------------------------------


def _strike(amp: float, n_s: float = 0.03) -> np.ndarray:
    n = int(n_s * SR)
    t = np.arange(n) / SR
    return (amp * np.exp(-t / 0.004) * rng.standard_normal(n)).astype(np.float32)


def test_quiet_click_just_over_the_floor_is_found():
    # Envelope ~16-18 dB over steady noise: above MIN_SNR_DB, but noise jitters the rise, which the
    # first version mistook for the shoulder of a bigger sound and threw away.
    found = 0
    for _ in range(10):
        x = (0.01 * rng.standard_normal(3 * SR)).astype(np.float32)
        s = _strike(0.01 * 10 ** (19 / 20))
        x[int(1.5 * SR):int(1.5 * SR) + s.size] += s
        hit = snd.detect_impact(x, expected_t=1.5)
        found += hit is not None and abs(hit.t - 1.5) < 0.01 and hit.snr_db >= snd.MIN_SNR_DB
    assert found >= 8


def test_louder_sound_nearby_does_not_hide_the_click():
    x = _clip("solid", at=1.2)
    tt = np.arange(int(0.3 * SR)) / SR
    voice = 2.0 * (np.sin(2 * np.pi * 200 * tt) + 0.5 * np.sin(2 * np.pi * 400 * tt))  # "nice shot!"
    x[int(1.45 * SR):int(1.45 * SR) + voice.size] += voice.astype(np.float32)
    hit = snd.detect_impact(x, expected_t=1.2)
    assert hit is not None and abs(hit.t - 1.2) < 0.004


def test_envelope_matches_a_plain_windowed_rms():
    x = rng.standard_normal(SR // 3 + 17).astype(np.float32)
    n = (len(x) - snd.WIN) // snd.HOP + 1
    want = np.array([np.sqrt(np.mean(x[i * snd.HOP:i * snd.HOP + snd.WIN] ** 2)) for i in range(n)])
    got = snd._envelope(x)
    assert got.shape == want.shape and np.allclose(got, want, atol=1e-5)


def test_quiet_unless_better_than_always_guessing_their_usual_contact():
    # 10 of 12 tagged solid: the rules get 10 right, which is no better than always saying solid.
    examples = ([(_feat("solid"), "solid") for _ in range(8)] + [(_feat("thin"), "solid") for _ in range(2)]
                + [(_feat("fat"), "fat") for _ in range(2)])
    assert sum(snd.rule_contact(f)[0] == c for f, c in examples) == 10
    assert snd.suggest(_feat("solid"), examples) is None
    # One more right than the majority guess is enough to speak.
    better = examples + [(_feat("fat"), "fat")]
    assert snd.suggest(_feat("solid"), better)["matched"] == 11


def _processed_swing(authed, tmp_path):  # noqa: F811
    video = _write_video(tmp_path / "swing.mp4", _clip("fat", at=IMPACT_S, dur=END_S))
    sess, _ = _upload(authed, video.read_bytes())
    assert worker.run_once() is True
    return authed.get(f"/api/sessions/{sess['id']}").json()["videos"][0]["swing_id"]


def _sound_jobs(db, sid) -> int:
    return db.scalar(select(func.count()).select_from(Job).where(
        Job.type == jobs.JOB_IMPACT_SOUND, Job.payload == {"swing_id": str(sid)}, Job.status == "queued"))


def test_moved_impact_hides_the_old_click_and_relistens(authed, fake_pose, tmp_path):  # noqa: F811
    swing_id = _processed_swing(authed, tmp_path)
    assert authed.get(f"/api/swings/{swing_id}").json()["contact_suggestion"] is not None
    # The golfer moves impact 1.1 s earlier: the stored click no longer belongs to it.
    r = authed.put(f"/api/swings/{swing_id}/events/impact", json={"frame_index": int((IMPACT_S - 1.1) * FPS)})
    assert r.status_code == 200 and r.json()["contact_suggestion"] is None
    with get_sessionmaker()() as db:
        assert _sound_jobs(db, uuid.UUID(swing_id)) == 1
    assert worker.run_once() is True  # re-listen near the new impact: nothing there
    with get_sessionmaker()() as db:
        assert db.get(Swing, uuid.UUID(swing_id)).impact_sound["status"] == "no_click"


def test_redetected_impact_relistens(authed, fake_pose, tmp_path):  # noqa: F811
    from app.pipeline.run import redetect_events

    swing_id = _processed_swing(authed, tmp_path)
    sid = uuid.UUID(swing_id)
    with get_sessionmaker()() as db:
        swing = db.get(Swing, sid)
        moved = dict(swing.impact_sound, features=dict(swing.impact_sound["features"], t=0.2))
        swing.impact_sound = moved  # as if the click had been found near an older, wrong impact
        db.commit()
        assert _sound_jobs(db, sid) == 0
        redetect_events(db, sid)
        assert _sound_jobs(db, sid) == 1
    assert authed.get(f"/api/swings/{swing_id}").json()["contact_suggestion"] is None


def test_tag_made_with_a_suggestion_on_screen_records_it(authed, fake_pose, tmp_path):  # noqa: F811
    swing_id = _processed_swing(authed, tmp_path)
    url = f"/api/swings/{swing_id}/outcome"
    r = authed.put(url, json={"contact": "fat", "suggested_contact": "fat"})
    assert r.status_code == 200 and r.json()["suggested_contact"] == "fat"
    # Changing contact later keeps what was shown at the first tag; other fields leave it alone.
    assert authed.put(url, json={"contact": "solid"}).json()["suggested_contact"] == "fat"
    assert authed.put(url, json={"shape": "hook"}).json()["suggested_contact"] == "fat"
    # Clearing contact forgets it; a later tag with no suggestion on screen records none.
    assert authed.put(url, json={"contact": None}).json()["suggested_contact"] is None
    assert authed.put(url, json={"contact": "thin"}).json()["suggested_contact"] is None
    with get_sessionmaker()() as db:
        labels = db.scalars(select(Label).where(Label.task == OUTCOME_LABEL_TASK, Label.target_id == uuid.UUID(swing_id))
                            .order_by(Label.created_at)).all()
        assert labels[0].corrected_value["suggested_contact"] == "fat"


def test_undecodable_audio_is_an_error_and_retried(authed, fake_pose, tmp_path, caplog):  # noqa: F811
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\x00\x00\x00\x18ftypmp42" + bytes(rng.integers(0, 256, 4000, dtype=np.uint8)))
    with pytest.raises(snd.AudioError):
        snd.extract_audio(bad)

    swing_id = _processed_swing(authed, tmp_path)
    sid = uuid.UUID(swing_id)
    with get_sessionmaker()() as db:
        swing = db.get(Swing, sid)
        video = db.get(snd.Video, swing.video_ids[0])
        with caplog.at_level("INFO"):
            assert snd.analyze(db, swing, video, bad)["status"] == "error"
        assert sid in snd.swings_needing_sound(db)  # retried at the next start-up
        assert any(f"impact sound for swing {sid}: error" in m for m in caplog.messages)
        jobs.enqueue(db, jobs.JOB_IMPACT_SOUND, {})
        db.commit()
    with caplog.at_level("INFO"):
        assert worker.run_once() is True
    assert any("impact sound: 1 swing(s): ok 1" in m for m in caplog.messages)
    with get_sessionmaker()() as db:
        assert db.get(Swing, sid).impact_sound["status"] == "ok"
        assert snd.swings_needing_sound(db) == []


# --- Models page sound card (Dec 14) ------------------------------------------------------------


def test_method_stats_agree_with_the_suggestion():
    personal = [(_feat("thin"), "solid") for _ in range(5)] + [(_feat("fat"), "fat") for _ in range(5)]
    st = snd.method_stats(personal)
    assert st["method"] == "personal" and (st["checked"], st["matched"]) == (10, 10) and not st["quiet"]
    assert st["personal"]["rules_matched"] == 5 and st["counts"] == {"fat": 5, "solid": 5, "thin": 0}
    few = snd.method_stats(personal[:3])
    assert few["method"] == "rules" and few["personal"] is None and few["counts"]["solid"] == 3
    coin = [(_feat("thin"), "fat") for _ in range(4)] + [(_feat("thin"), "solid") for _ in range(4)]
    assert snd.method_stats(coin)["quiet"] and snd.suggest(_feat("thin"), coin) is None


def test_sound_card_counts_tags_statuses_and_kept_suggestions(authed, fake_pose, tmp_path, monkeypatch):  # noqa: F811
    empty = authed.get("/api/models/impact-sound").json()
    assert empty["method"] == "rules" and empty["checked"] == 0 and empty["to_switch"] == 2 * snd.MIN_PER_CLASS
    assert sum(empty["sound"].values()) == 0

    swing_id = _processed_swing(authed, tmp_path)
    sess, _ = _upload(authed, _write_video(tmp_path / "silent.mp4", None).read_bytes())
    assert worker.run_once() is True
    authed.put(f"/api/swings/{swing_id}/outcome", json={"contact": "fat", "suggested_contact": "fat"})

    with get_sessionmaker()() as db:
        before = {s.id: s.impact_sound for s in db.scalars(select(Swing)).all()}
    s = authed.get("/api/models/impact-sound").json()
    assert s["sound"]["found"] == 1 and s["sound"]["no_audio"] == 1
    assert s["counts"] == {"fat": 1, "solid": 0, "thin": 0}
    assert s["checked"] == 1 and s["matched"] == 1 and s["majority"] == 1
    assert s["to_switch"] == 2 * snd.MIN_PER_CLASS - 1
    assert s["shown"] == {"n": 1, "kept": 1}
    assert "_X" not in s and "_y" not in s
    with get_sessionmaker()() as db:  # read-only
        assert {s.id: s.impact_sound for s in db.scalars(select(Swing)).all()} == before
        assert _counts(db, uuid.UUID(swing_id))[2] <= 1  # only the tag's own retrain, nothing from the card

    # Another golfer sees none of it.
    from tests.test_users import _add_user, _login

    _add_user(monkeypatch, "pal", "pal-password-1")
    assert _login(authed, "pal", "pal-password-1").status_code == 200
    theirs = authed.get("/api/models/impact-sound").json()
    assert theirs["checked"] == 0 and sum(theirs["sound"].values()) == 0 and theirs["shown"]["n"] == 0
