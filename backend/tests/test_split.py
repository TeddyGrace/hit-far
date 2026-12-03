"""Splitting one long range video into one clip (and one swing) per swing."""

import subprocess

import cv2
import numpy as np
import pytest

from app import worker
from app.pipeline import landmarks as L
from app.pipeline import pose as pose_mod
from app.pipeline import split as split_mod
from app.pipeline.ingest import ffmpeg_bin
from app.pipeline.posedata import PoseData
from tests.synthetic import _phi, make_swing

SAMPLE_FPS = 10.0
LONG_S = 24.0
SWING_STARTS = (2.0, 9.0, 16.5)  # address times of three swings in the long video


def _hand_angle(t: float, starts: tuple[float, ...]) -> float:
    """Signed hand angle (deg) for a golfer hitting a swing at each start: address 0.6 s, backswing
    0.9 s, downswing 0.3 s, follow-through 0.5 s, a 1.2 s finish hold, then 1 s lowering the club."""
    for a in starts:
        top, imp, fin = a + 0.9, a + 1.2, a + 1.7
        if a <= t <= fin:
            return _phi(t, a, top, imp, fin)
        if fin < t <= fin + 1.2:
            return 160.0
        if fin + 1.2 < t <= fin + 2.2:
            return 160.0 * (1 - (t - fin - 1.2))
    return 0.0


def stick_figure(angles: np.ndarray, fps: float, side_scale: float = 1.0) -> PoseData:
    """A face-on stick figure (same geometry as tests.synthetic) with hands at the given angles.
    side_scale=0 keeps the hands in front of the body (raised straight up and down, no swing)."""
    T = len(angles)
    kp = np.zeros((T, 33, 2))
    cx, sh_y, hip_y, arm = 500.0, 400.0, 600.0, 180.0
    for f, deg in enumerate(angles):
        phi = np.radians(deg)
        kp[f, L.L_SHOULDER], kp[f, L.R_SHOULDER] = [cx + 60, sh_y], [cx - 60, sh_y]
        kp[f, L.L_HIP], kp[f, L.R_HIP] = [cx + 40, hip_y], [cx - 40, hip_y]
        hands = [cx + side_scale * arm * np.sin(phi), sh_y + arm * np.cos(phi)]
        kp[f, L.L_WRIST] = kp[f, L.R_WRIST] = hands
    return PoseData(kp2d=kp, visibility=np.ones((T, 33)), world=np.full((T, 33, 3), np.nan),
                    fps=fps, width=1000, height=1000)


def sampled_session(starts=SWING_STARTS, duration=LONG_S, fps=SAMPLE_FPS) -> PoseData:
    t = np.arange(int(duration * fps)) / fps
    return stick_figure(np.array([_hand_angle(x, starts) for x in t]), fps)


# --- The finder ------------------------------------------------------------------------------------


def test_finds_each_swing_in_order():
    spans = split_mod.find_swings(sampled_session(), LONG_S)
    assert len(spans) == 3
    for span, a in zip(spans, SWING_STARTS):
        top, finish = a + 0.9, a + 1.7
        assert span.start_s <= a - 0.5  # room for the address
        assert span.end_s >= finish + 1.0  # and the finish
        assert span.start_s < top < finish < span.end_s
    for prev, nxt in zip(spans, spans[1:]):
        assert prev.end_s <= nxt.start_s  # clips never overlap


def test_one_swing_or_none_is_not_split():
    assert len(split_mod.find_swings(sampled_session(starts=(3.0,), duration=10.0), 10.0)) == 1
    idle = stick_figure(np.zeros(100), SAMPLE_FPS)
    assert split_mod.find_swings(idle, 10.0) == []
    nobody = PoseData(kp2d=np.full((100, 33, 2), np.nan), visibility=np.zeros((100, 33)),
                      world=np.full((100, 33, 3), np.nan), fps=SAMPLE_FPS, width=100, height=100)
    assert split_mod.find_swings(nobody, 10.0) == []


def test_lifting_the_club_overhead_is_not_a_swing():
    t = np.arange(int(LONG_S * SAMPLE_FPS)) / SAMPLE_FPS
    angles = np.array([_hand_angle(x, SWING_STARTS) for x in t])
    raised = stick_figure(angles, SAMPLE_FPS, side_scale=0.0)  # hands go up and down in front
    assert split_mod.find_swings(raised, LONG_S) == []


# --- The pipeline -----------------------------------------------------------------------------------


def _make_video(path, duration: float, fps: int = 30) -> bytes:
    subprocess.run(
        [ffmpeg_bin(), "-y", "-v", "error",
         "-f", "lavfi", "-i", f"testsrc=duration={duration}:size=320x240:rate={fps}",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )
    return path.read_bytes()


@pytest.fixture(scope="module")
def long_video(tmp_path_factory) -> bytes:
    return _make_video(tmp_path_factory.mktemp("long") / "range.mp4", LONG_S)


@pytest.fixture(scope="module")
def one_swing_long_video(tmp_path_factory) -> bytes:
    return _make_video(tmp_path_factory.mktemp("one") / "one.mp4", 10.0)


def _clip_pose(path, progress=None) -> PoseData:
    """Full-rate pose for one clip: a synthetic swing fitted to the clip's own length."""
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS), 0
    while cap.grab():
        n += 1
    cap.release()
    end = (n + 0.5) / fps
    a = 0.3 * end
    return make_swing(fps=fps, times=(a, a + 0.9, a + 1.2, a + 1.7, end))


@pytest.fixture
def fake_poses(monkeypatch):
    """MediaPipe needs a real person: the finding pass sees three swings, each clip one swing."""
    calls = {"sampled": 0}

    def sampled(path, target_fps=SAMPLE_FPS, progress=None):
        calls["sampled"] += 1
        cap = cv2.VideoCapture(str(path))
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        starts = SWING_STARTS if duration > 15 else (3.0,)
        return sampled_session(starts=starts, duration=duration)

    monkeypatch.setattr(split_mod, "sample_pose", sampled)
    monkeypatch.setattr(pose_mod, "run_pose", _clip_pose)
    return calls


def _upload(authed, data: bytes, name: str):
    sess = authed.post("/api/sessions", json={"location": "range", "club_used": "7i"}).json()
    up = authed.post(f"/api/sessions/{sess['id']}/videos",
                     json={"filename": name, "content_type": "video/mp4"}).json()
    assert authed.put(up["upload_url"], content=data, headers=up["upload_headers"]).status_code == 200
    assert authed.post(f"/api/videos/{up['video']['id']}/complete").status_code == 200
    return sess, up["video"]


def _drain():
    n = 0
    while worker.run_once():
        n += 1
    return n


def test_long_video_becomes_one_swing_per_clip(authed, long_video, fake_poses):
    sess, video = _upload(authed, long_video, "range.mp4")
    assert _drain() == 4  # the upload's job, then one job per swing clip

    detail = authed.get(f"/api/sessions/{sess['id']}").json()
    upload, *clips = detail["videos"]
    assert upload["id"] == video["id"] and upload["parent_video_id"] is None
    assert upload["num_clips"] == 3 and upload["swing_id"] is None  # the upload itself is no swing
    assert upload["job"]["status"] == "done"
    assert [c["parent_video_id"] for c in clips] == [video["id"]] * 3
    assert [c["segment_index"] for c in clips] == [0, 1, 2]  # in the order they were hit
    assert [c["original_filename"] for c in clips] == ["range swing 1", "range swing 2", "range swing 3"]
    starts = [c["segment_start_s"] for c in clips]
    assert starts == sorted(starts)
    for c, a in zip(clips, SWING_STARTS):
        assert c["segment_start_s"] < a + 0.9 < c["segment_end_s"]  # the clip holds that swing's top
        assert c["job"]["status"] == "done" and c["status"] == "preprocessed"
        assert c["num_frames"] == pytest.approx((c["segment_end_s"] - c["segment_start_s"]) * 30, abs=2)
        swing = authed.get(f"/api/swings/{c['swing_id']}").json()
        assert len(swing["events"]) == 8
        assert any(m["metric_name"] == "tempo_ratio" for m in swing["metrics"])
        assert swing["video"]["playback_url"]
    assert len({c["swing_id"] for c in clips}) == 3

    sessions = {s["id"]: s for s in authed.get("/api/sessions").json()}
    assert sessions[sess["id"]]["num_videos"] == 1 and sessions[sess["id"]]["num_swings"] == 3

    # Tags work per swing, as for any swing.
    r = authed.put(f"/api/swings/{clips[1]['swing_id']}/outcome", json={"shape": "hook"})
    assert r.status_code == 200, r.text

    # Reprocessing the upload re-runs its swings; it never cuts it up again.
    assert authed.post(f"/api/videos/{video['id']}/reprocess", json={"force": True}).status_code == 200
    assert _drain() == 4
    assert fake_poses["sampled"] == 1
    again = authed.get(f"/api/sessions/{sess['id']}").json()["videos"]
    assert [v["id"] for v in again] == [video["id"]] + [c["id"] for c in clips]
    assert [v["swing_id"] for v in again[1:]] == [c["swing_id"] for c in clips]

    # Deleting the upload deletes its swings too.
    assert authed.delete(f"/api/videos/{video['id']}").status_code == 204
    assert authed.get(f"/api/sessions/{sess['id']}").json()["videos"] == []
    assert authed.get(f"/api/swings/{clips[0]['swing_id']}").status_code == 404


def test_long_video_with_one_swing_stays_whole(authed, one_swing_long_video, fake_poses):
    sess, video = _upload(authed, one_swing_long_video, "one.mp4")
    assert _drain() == 1
    (v,) = authed.get(f"/api/sessions/{sess['id']}").json()["videos"]
    assert v["num_clips"] == 0 and v["swing_id"] and v["job"]["status"] == "done"
    assert v["num_frames"] == 300  # the whole upload, as before
    assert fake_poses["sampled"] == 1


def test_short_clip_skips_the_finding_pass(authed, fake_poses, tmp_path):
    sess, video = _upload(authed, _make_video(tmp_path / "s.mp4", 4.0), "s.mp4")
    assert _drain() == 1
    (v,) = authed.get(f"/api/sessions/{sess['id']}").json()["videos"]
    assert v["swing_id"] and v["num_clips"] == 0
    assert fake_poses["sampled"] == 0


@pytest.mark.filterwarnings("error")
def test_deleting_the_session_removes_upload_and_clips(authed, long_video, fake_poses):
    sess, video = _upload(authed, long_video, "range.mp4")
    _drain()
    assert len(authed.get(f"/api/sessions/{sess['id']}").json()["videos"]) == 4
    assert authed.delete(f"/api/sessions/{sess['id']}").status_code == 204
    assert authed.get(f"/api/sessions/{sess['id']}").status_code == 404
