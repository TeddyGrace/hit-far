"""Find the separate swings in one long video (a whole range bucket filmed in one go).

A cheap pass runs pose at about 10 frames per second over the playback proxy and looks at where the
hands are relative to the body:

  * a swing lifts the hands from below the chest (address) to above it (top), keeps them up
    through the follow-through (the quick drop at impact is merged away), then lowers them;
  * while up, the hands cross from one side of the body to the other (trail side at the top, lead
    side at the finish), which rules out lifting the club to stretch or carrying it on a shoulder.

Each swing becomes one clip with time for the address before it and the finish after it, so the
per-swing pipeline (pose, events, metrics, club, impact sound) runs on it unchanged. Clips shorter
than MIN_SPLIT_DURATION_S are never split, and a video with fewer than two swings is left whole,
exactly as before.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.pipeline import landmarks as L
from app.pipeline.posedata import PoseData

VERSION = "0.1.0"

SAMPLE_FPS = 10.0  # pose rate of the finding pass
MIN_SPLIT_DURATION_S = 6.0  # two real swings never fit in less (re-teeing a ball alone takes longer)

UP_LEVEL = 0.8  # hands above this (torso lengths over the hips) count as "up": above mid-chest
LOW_LEVEL = 0.45  # hands below this count as down: address, or walking about
MERGE_GAP_S = 0.8  # the impact dip between the top and the finish is shorter than this
MIN_UP_S = 0.2
MAX_UP_S = 6.0
LOW_BEFORE_S = 3.0  # hands must have been down within this long before going up
MIN_SIDE_SPAN = 0.5  # torso lengths the hands travel across the body while up
MIN_GAP_S = 1.5  # between one swing's hands coming down and the next swing's going up

PRE_ROLL_S = 2.0  # address before the takeaway
POST_ROLL_S = 1.0  # after the hands come down from the finish


@dataclass(frozen=True)
class SwingSpan:
    up_start_s: float  # hands rise above the chest (on the way to the top)
    up_end_s: float  # hands come down from the finish
    start_s: float  # clip start
    end_s: float  # clip end (exclusive)


def sample_pose(video_path: Path, target_fps: float = SAMPLE_FPS,
                progress: Callable[[int, int], None] | None = None) -> PoseData:
    """MediaPipe pose on every n-th frame (about target_fps). The returned PoseData's fps is the
    sampled rate, so sample i is at time i / fps."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

    from app.pipeline.pose import NUM_LANDMARKS, ensure_pose_model

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_pose_model())),
        running_mode=RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(fps / target_fps)))
    kp2d, vis = [], []
    with PoseLandmarker.create_from_options(options) as landmarker:
        i = 0
        while cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                                  int(round(i * 1000.0 / fps)))
                if res.pose_landmarks:
                    lms = res.pose_landmarks[0]
                    kp2d.append([[lm.x * w, lm.y * h] for lm in lms])
                    vis.append([lm.visibility if lm.visibility is not None else 0.0 for lm in lms])
                else:
                    kp2d.append(np.full((NUM_LANDMARKS, 2), np.nan))
                    vis.append(np.zeros(NUM_LANDMARKS))
                if progress and len(kp2d) % 50 == 0:
                    progress(i, total)
            i += 1
    cap.release()
    n = len(kp2d)
    return PoseData(
        kp2d=np.asarray(kp2d, dtype=float).reshape(n, NUM_LANDMARKS, 2),
        visibility=np.asarray(vis, dtype=float).reshape(n, NUM_LANDMARKS),
        world=np.full((n, NUM_LANDMARKS, 3), np.nan),
        fps=float(fps) / step, width=w, height=h,
    )


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index runs where mask is true."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def find_swings(pose: PoseData, duration_s: float) -> list[SwingSpan]:
    """Swings found in a sampled pose sequence, in order. Empty when there's no body to go on."""
    if pose.num_frames < 3 or pose.detected.sum() < 3:
        return []
    fps = pose.fps
    detected = pose.detected
    kp = L.interpolate_nans(pose.kp2d)
    shoulders = (kp[:, L.L_SHOULDER] + kp[:, L.R_SHOULDER]) / 2
    hips = (kp[:, L.L_HIP] + kp[:, L.R_HIP]) / 2
    torso = float(np.nanmedian(np.linalg.norm(shoulders - hips, axis=-1)[detected]))
    if not np.isfinite(torso) or torso <= 1:
        return []
    hands = L.smooth((kp[:, L.L_WRIST] + kp[:, L.R_WRIST]) / 2, 0.6)
    height = (hips[:, 1] - hands[:, 1]) / torso  # image y grows downward
    side = (hands[:, 0] - shoulders[:, 0]) / torso

    up = (height > UP_LEVEL) & detected
    # Merge up-runs split by a short dip (impact between the top and the finish).
    merged: list[list[int]] = []
    for a, b in _runs(up):
        if merged and (a - merged[-1][1]) / fps < MERGE_GAP_S:
            merged[-1][1] = b
        else:
            merged.append([a, b])

    low = (height < LOW_LEVEL) & detected
    found: list[tuple[float, float]] = []
    for a, b in merged:
        dur = (b - a) / fps
        if not (MIN_UP_S <= dur <= MAX_UP_S):
            continue
        lo = max(0, a - int(round(LOW_BEFORE_S * fps)))
        if not low[lo:a].any():
            continue  # never came up from address
        span = side[max(0, a - 1):min(len(side), b + 1)]
        if float(span.max() - span.min()) < MIN_SIDE_SPAN:
            continue  # hands didn't cross the body: not a swing
        found.append((a / fps, b / fps))

    # Two "swings" too close together are one (a hitch or a re-grip at the finish).
    joined: list[list[float]] = []
    for s, e in found:
        if joined and s - joined[-1][1] < MIN_GAP_S:
            joined[-1][1] = e
        else:
            joined.append([s, e])

    spans: list[SwingSpan] = []
    for k, (s, e) in enumerate(joined):
        start = max(0.0, s - PRE_ROLL_S)
        end = min(duration_s, e + POST_ROLL_S)
        if k > 0:  # never overlap the previous clip: meet halfway between the two swings
            prev_end = joined[k - 1][1]
            start = max(start, (prev_end + s) / 2)
        if k + 1 < len(joined):
            end = min(end, (e + joined[k + 1][0]) / 2)
        spans.append(SwingSpan(up_start_s=s, up_end_s=e, start_s=round(start, 3), end_s=round(end, 3)))
    return spans
