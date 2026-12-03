"""Pipeline orchestration: preprocess -> swing -> pose -> events -> metrics.

Each stage is idempotent so a retried job resumes cleanly.
"""

import logging
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import (
    ClubTrack,
    JobStatus,
    EventType,
    Label,
    Metric,
    Model,
    ModelStatus,
    Pose3DMethod,
    Pose3DSequence,
    PoseSequence,
    RecordingSession,
    Swing,
    SwingEvent,
    User,
    Video,
    VideoStatus,
)
from app.pipeline import club as club_mod
from app.pipeline import events as events_mod
from app.pipeline import ingest, pose as pose_mod
from app.pipeline import split as split_mod
from app.pipeline.metrics import PIPELINE_VERSION, compute_metrics
from app.pipeline.posedata import PoseData
from app.pipeline.registry import TASK_CLUB, TASK_EVENTS, TASK_POSE_2D, get_or_create_model
from app.storage import get_storage

log = logging.getLogger(__name__)

EVENT_LABEL_TASK = "event"
CLUB_LABEL_TASK = "club"


class PermanentError(Exception):
    """Failure that retrying won't fix (bad input)."""


def handedness_for_session(db: Session, session_id: uuid.UUID) -> str:
    """The golfer's own hand (Account page), else the deployment default GOLFER_HANDEDNESS."""
    h = db.scalar(select(User.handedness).join(RecordingSession, RecordingSession.user_id == User.id)
                  .where(RecordingSession.id == session_id))
    return h or get_settings().golfer_handedness


def session_owner(db: Session, session_id: uuid.UUID) -> uuid.UUID | None:
    return db.scalar(select(RecordingSession.user_id).where(RecordingSession.id == session_id))


# --- Stages ------------------------------------------------------------------------------------


def preprocess_video(db: Session, video: Video, workdir: Path) -> None:
    if video.status == VideoStatus.preprocessed and video.proxy_uri:
        return
    st = get_storage()
    # file_uri keeps the upload's extension; original_filename is a user-editable display name.
    ext = Path(video.file_uri).suffix.lower() or ".mp4"
    raw = workdir / f"raw{ext}"
    st.download_file(video.file_uri, raw)

    checksum = ingest.sha256_file(raw)
    # Duplicates are refused within one golfer's videos only; another golfer's identical clip is
    # neither a duplicate nor named here.
    owner = session_owner(db, video.session_id)
    dup = db.scalar(select(Video).join(RecordingSession, RecordingSession.id == Video.session_id)
                    .where(Video.checksum == checksum, Video.id != video.id,
                           RecordingSession.user_id.is_(None) if owner is None
                           else RecordingSession.user_id == owner).limit(1))
    if dup is not None:
        st.delete(video.file_uri)
        raise PermanentError(f"duplicate of your video {dup.id} (same file)")

    # Each golfer gets their own copy, so deleting one golfer's video never removes another's file.
    canonical = f"videos/{owner}/{checksum}{ext}" if owner else f"videos/{checksum}{ext}"
    if video.file_uri != canonical:
        st.copy(video.file_uri, canonical)
        st.delete(video.file_uri)
        video.file_uri = canonical
    video.checksum = checksum

    proxy = workdir / "proxy.mp4"
    try:
        ingest.make_proxy(raw, proxy)
        info = ingest.probe(proxy)
    except ingest.IngestError as e:
        raise PermanentError(str(e)) from e
    proxy_key = f"proxies/{video.id}.mp4"
    st.upload_file(proxy_key, proxy, "video/mp4")
    video.proxy_uri = proxy_key
    video.fps, video.width, video.height = info.fps, info.width, info.height
    video.num_frames, video.duration_s = info.num_frames, info.duration_s
    video.status = VideoStatus.preprocessed
    video.error = None
    db.commit()


def clips_of(db: Session, video: Video) -> list[Video]:
    """The one-swing clips a long upload was split into, in order (empty if it wasn't split)."""
    return list(db.scalars(select(Video).where(Video.parent_video_id == video.id)
                           .order_by(Video.segment_index)).all())


def has_swing(db: Session, video: Video) -> bool:
    return db.scalar(select(Swing.id).where(Swing.video_ids.any(video.id)).limit(1)) is not None


def split_video(db: Session, video: Video, workdir: Path,
                on_stage: Callable[[str], None] = lambda s: None) -> list[Video]:
    """Find the swings in a long upload and make one clip (a video row of its own) per swing.

    Returns the clips, or [] when the upload holds fewer than two swings: it is then processed
    whole, exactly as before. Only an upload with no swing yet is ever split, so videos already
    analysed (and tagged) whole are never cut up by a reprocess.
    """
    if video.parent_video_id is not None or (video.duration_s or 0) < split_mod.MIN_SPLIT_DURATION_S:
        return []
    if has_swing(db, video):
        return []
    st = get_storage()
    proxy = workdir / "proxy.mp4"
    if not proxy.exists():
        st.download_file(video.proxy_uri, proxy)

    def progress(i: int, total: int) -> None:
        on_stage(f"finding swings {int(100 * i / total)}%" if total else "finding swings")

    on_stage("finding swings")
    sampled = split_mod.sample_pose(proxy, progress=progress)
    spans = split_mod.find_swings(sampled, video.duration_s or sampled.num_frames / sampled.fps)
    log.info("video %s: %d swing(s) found", video.id, len(spans))
    if len(spans) < 2:
        return []

    raws = sorted(workdir.glob("raw*"))
    if raws:
        raw = raws[0]
    else:
        raw = workdir / f"raw{Path(video.file_uri).suffix.lower() or '.mp4'}"
        st.download_file(video.file_uri, raw)
    stem = Path(video.original_filename or "video").stem
    clips = []
    for k, span in enumerate(spans):
        on_stage(f"cutting swing {k + 1}/{len(spans)}")
        out = workdir / f"clip-{k:03d}.mp4"
        try:
            ingest.cut_clip(raw, out, span.start_s, span.end_s - span.start_s, video.fps or 30.0)
        except ingest.IngestError as e:
            raise PermanentError(str(e)) from e
        key = f"clips/{video.id}/{k:03d}.mp4"  # same key on a retry, so nothing is orphaned
        st.upload_file(key, out, "video/mp4")
        out.unlink(missing_ok=True)
        clips.append(Video(
            session_id=video.session_id, original_filename=f"{stem} swing {k + 1}", content_type="video/mp4",
            file_uri=key, camera_role=video.camera_role, status=VideoStatus.uploaded,
            parent_video_id=video.id, segment_index=k, segment_start_s=span.start_s, segment_end_s=span.end_s,
        ))
    db.add_all(clips)  # all at once, after every clip is stored
    db.commit()
    return clips


def queue_clips(db: Session, clips: list[Video], force: bool = False) -> int:
    """One process job per clip, so each swing shows its own progress and is analysed (and feeds
    training) as soon as its job runs. Skips clips with a job waiting or running, and, unless
    forced, clips already analysed."""
    from app import jobs

    n = 0
    for c in clips:
        latest = jobs.latest_for(db, c.id)
        if latest is not None and latest.status in (JobStatus.queued, JobStatus.running):
            continue
        if not force and has_swing(db, c):
            continue
        jobs.enqueue(db, jobs.JOB_PROCESS_VIDEO, {"video_id": str(c.id), "force": force}, subject_id=c.id)
        n += 1
    db.commit()
    return n


def ensure_swing(db: Session, video: Video) -> Swing:
    """One swing per video, spanning the whole clip (a long upload is split into clips first)."""
    swing = db.scalar(select(Swing).where(Swing.video_ids.any(video.id)).order_by(Swing.created_at).limit(1))
    if swing is None:
        swing = Swing(
            session_id=video.session_id, video_ids=[video.id], clip_start=0, clip_end=video.num_frames,
            club_used=video.session.club_used,
        )
        db.add(swing)
        db.commit()
    return swing


def run_pose_stage(
    db: Session, swing: Swing, video: Video, workdir: Path, force: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> PoseSequence:
    model = get_or_create_model(db, pose_mod.MODEL_NAME, pose_mod.MODEL_VERSION, TASK_POSE_2D,
                                notes="MediaPipe baseline; world landmarks used as monocular 3D estimate")
    existing = db.scalar(
        select(PoseSequence)
        .where(PoseSequence.swing_id == swing.id, PoseSequence.model_id == model.id)
        .order_by(PoseSequence.created_at.desc())
        .limit(1)
    )
    if existing is not None and not force:
        return existing

    st = get_storage()
    proxy = workdir / "proxy.mp4"
    if not proxy.exists():
        st.download_file(video.proxy_uri, proxy)
    pose = pose_mod.run_pose(proxy, progress=progress)

    seq_id = uuid.uuid4()
    key = f"artifacts/{swing.id}/{model.id}/pose-{seq_id}.npz"  # never overwritten
    st.put_bytes(key, pose.to_npz())
    seq = PoseSequence(
        id=seq_id, swing_id=swing.id, video_id=video.id, model_id=model.id, keypoint_uri=key,
        landmark_schema_version=pose.schema, num_frames=pose.num_frames, mean_confidence=pose.mean_confidence(),
    )
    db.add(seq)
    # World landmarks live in the same artifact; recorded as a monocular 3D estimate with no
    # error bound until triangulated calibration sessions exist.
    db.add(Pose3DSequence(swing_id=swing.id, model_id=model.id, joint_uri=key, method=Pose3DMethod.monocular_lift))
    db.commit()
    return seq


def active_event_model(db: Session) -> Model | None:
    """The active event model; a trained (checkpointed) model wins over the rule baseline."""
    rows = db.scalars(
        select(Model).where(Model.task == TASK_EVENTS, Model.status == ModelStatus.active)
        .order_by(Model.created_at.desc())
    ).all()
    trained = [m for m in rows if m.checkpoint_uri]
    return trained[0] if trained else (rows[0] if rows else None)


def run_event_stage(db: Session, swing: Swing, pose: PoseData) -> None:
    rules = get_or_create_model(db, events_mod.MODEL_NAME, events_mod.MODEL_VERSION, TASK_EVENTS,
                                notes="Rule-based baseline over the 2D pose time series (face-on)")
    model = active_event_model(db) or rules
    handedness = handedness_for_session(db, swing.session_id)
    detected = None
    if model.checkpoint_uri:
        try:
            from app.training.inference import detect_events_learned

            detected = detect_events_learned(model.checkpoint_uri, pose, handedness)
        except Exception:
            # Never lose a swing to a model problem: fall back to the rule baseline.
            log.exception("learned event model %s failed; using rules", model.version)
            model = rules
    if detected is None:
        try:
            detected = events_mod.detect_events(pose, handedness).events
        except events_mod.EventDetectionError as e:
            raise PermanentError(str(e)) from e
    # Same model + version is deterministic, so replace its rows; other models' rows are kept.
    db.execute(delete(SwingEvent).where(SwingEvent.swing_id == swing.id, SwingEvent.model_id == model.id))
    for et, ev in detected.items():
        db.add(SwingEvent(swing_id=swing.id, model_id=model.id, event_type=et, frame_index=ev.frame,
                          confidence=ev.confidence))
    db.commit()


def club_model(db: Session) -> Model:
    """The stage-1 line tracker (always available as the fallback)."""
    return get_or_create_model(db, club_mod.MODEL_NAME, club_mod.MODEL_VERSION, TASK_CLUB,
                               notes="Label-free shaft-line tracker (stage 1): ridge search around the hands")


def active_club_model(db: Session) -> Model:
    """A trained (checkpointed) active club detector wins over the line tracker."""
    line = club_model(db)
    trained = db.scalar(
        select(Model).where(Model.task == TASK_CLUB, Model.status == ModelStatus.active,
                            Model.checkpoint_uri.is_not(None))
        .order_by(Model.created_at.desc()).limit(1))
    return trained or line


def run_club_stage(db: Session, swing: Swing, video: Video, workdir: Path, pose: PoseData,
                   force: bool = False) -> ClubTrack | None:
    """Track the shaft. Never fails the swing: a tracker problem just means no club metrics."""
    model = active_club_model(db)
    existing = db.scalar(select(ClubTrack).where(ClubTrack.swing_id == swing.id, ClubTrack.model_id == model.id)
                         .order_by(ClubTrack.created_at.desc()).limit(1))
    if existing is not None and not force:
        return existing
    try:
        proxy = workdir / "proxy.mp4"
        if not proxy.exists():
            get_storage().download_file(video.proxy_uri, proxy)
        window = club_mod.window_from_events(effective_events(db, swing.id), pose.num_frames, pose.fps)
        track = None
        if model.checkpoint_uri:
            try:
                from app.training.club_inference import track_shaft_learned

                track = track_shaft_learned(model.checkpoint_uri, proxy, pose, window)
            except Exception:
                # Never lose club tracking to a model problem: fall back to the line tracker.
                log.exception("learned club model %s failed; using the line tracker", model.version)
                model = club_model(db)
        if track is None:
            track = club_mod.track_shaft(proxy, pose, window)
        elif force or not _has_track(db, swing.id, club_model(db).id):
            # The detector is active: also keep the line tracker's view, so auto-accept can require
            # the two to agree (app.review). Best effort; it never blocks the detector's track.
            try:
                _store_track(db, swing, video, club_model(db), club_mod.track_shaft(proxy, pose, window))
            except Exception:
                log.exception("line tracker (for agreement) failed for swing %s", swing.id)
    except Exception:
        log.exception("club tracking failed for swing %s", swing.id)
        return None
    return _store_track(db, swing, video, model, track)


def _has_track(db: Session, swing_id: uuid.UUID, model_id: uuid.UUID) -> bool:
    return db.scalar(select(ClubTrack.id).where(ClubTrack.swing_id == swing_id, ClubTrack.model_id == model_id)
                     .limit(1)) is not None


def _store_track(db: Session, swing: Swing, video: Video, model: Model, track) -> ClubTrack:
    key = f"artifacts/{swing.id}/{model.id}/club-{uuid.uuid4()}.npz"
    get_storage().put_bytes(key, track.to_npz())
    row = ClubTrack(swing_id=swing.id, video_id=video.id, model_id=model.id, track_uri=key,
                    num_frames=track.num_frames)
    db.add(row)
    db.commit()
    return row


def latest_club_track(db: Session, swing_id: uuid.UUID, model_id: uuid.UUID | None = None) -> ClubTrack | None:
    """The active club model's newest track for this swing (else the newest from any model)."""
    q = select(ClubTrack).where(ClubTrack.swing_id == swing_id).order_by(ClubTrack.created_at.desc()).limit(1)
    if model_id is None:
        model_id = active_club_model(db).id
    return db.scalar(q.where(ClubTrack.model_id == model_id)) or db.scalar(q)


def club_labels(db: Session, swing_id: uuid.UUID) -> dict[int, dict]:
    """Latest label per frame (the full stored value: angle_deg, optional clubhead_xy, confirmed);
    a null angle reverts to the tracker."""
    rows = db.scalars(select(Label).where(Label.task == CLUB_LABEL_TASK, Label.target_type == "swing",
                                          Label.target_id == swing_id).order_by(Label.created_at)).all()
    out: dict[int, dict] = {}
    for r in rows:
        f = int(r.corrected_value["frame_index"])
        if r.corrected_value.get("angle_deg") is None:
            out.pop(f, None)
        else:
            out[f] = r.corrected_value
    return out


def club_corrections(db: Session, swing_id: uuid.UUID) -> dict[int, float]:
    """Your shaft direction per labelled frame (degrees): fixes and confirmations alike."""
    return {f: float(v["angle_deg"]) for f, v in club_labels(db, swing_id).items()}


def effective_club(db: Session, swing_id: uuid.UUID) -> club_mod.ShaftTrack | None:
    row = latest_club_track(db, swing_id)
    if row is None:
        return None
    track = club_mod.ShaftTrack.from_npz(get_storage().get_bytes(row.track_uri))
    return club_mod.apply_corrections(track, club_corrections(db, swing_id))


def run_sound_stage(db: Session, swing: Swing, video: Video, workdir: Path, force: bool = False) -> None:
    """Find the impact click in the original upload's audio (for the contact suggestion). Reuses the
    upload already downloaded for preprocessing; never fails the swing."""
    from app.pipeline import impact_sound

    snd = swing.impact_sound
    if not force and snd and snd.get("version") == impact_sound.VERSION:
        return
    raws = sorted(workdir.glob("raw*"))
    try:
        if raws:
            impact_sound.analyze(db, swing, video, raws[0])
        else:
            impact_sound.analyze_swing(db, swing.id, workdir)
    except Exception:
        log.exception("impact sound stage failed for swing %s", swing.id)


def track_club(db: Session, swing_id: uuid.UUID, on_stage: Callable[[str], None] = lambda s: None) -> None:
    """Worker job: (re)track the shaft for one existing swing, then refresh its metrics."""
    swing = db.get(Swing, swing_id)
    seq = latest_pose_sequence(db, swing_id) if swing else None
    if seq is None:
        raise PermanentError(f"swing {swing_id} has no pose yet")
    video = db.get(Video, swing.video_ids[0])
    pose = load_pose(seq)
    with tempfile.TemporaryDirectory(prefix="hitfar-") as tmp:
        on_stage("club")
        run_club_stage(db, swing, video, Path(tmp), pose, force=True)
    recompute_metrics(db, swing, pose)
    _assess(db, swing)


def swings_needing_club(db: Session) -> list[uuid.UUID]:
    """Swings with pose but no track from the active club model (a new tracker version or a newly
    promoted detector)."""
    model = active_club_model(db)
    db.commit()
    has_pose = select(PoseSequence.swing_id).distinct()
    tracked = select(ClubTrack.swing_id).where(ClubTrack.model_id == model.id).distinct()
    return list(db.scalars(select(Swing.id).where(Swing.id.in_(has_pose), Swing.id.not_in(tracked))).all())


def redetect_events(db: Session, swing_id: uuid.UUID) -> None:
    """Re-run event detection with the currently active model (reuses cached pose)."""
    swing = db.get(Swing, swing_id)
    seq = latest_pose_sequence(db, swing_id) if swing else None
    if seq is None:
        raise PermanentError(f"swing {swing_id} has no pose yet")
    pose = load_pose(seq)
    run_event_stage(db, swing, pose)
    recompute_metrics(db, swing, pose)
    _assess(db, swing)
    _relisten_if_moved(db, swing)


def _relisten_if_moved(db: Session, swing: Swing) -> None:
    """A re-detected impact may have moved away from the stored click; never fails the swing."""
    from app.pipeline.impact_sound import requeue_if_moved

    try:
        requeue_if_moved(db, swing, db.get(Video, swing.video_ids[0]) if swing.video_ids else None)
    except Exception:
        db.rollback()
        log.exception("impact sound re-listen check failed for swing %s", swing.id)


def _assess(db: Session, swing: Swing) -> None:
    """Auto-accept what the models are sure of; never fails the swing."""
    from app.review import assess_swing

    try:
        assess_swing(db, swing)
    except Exception:
        db.rollback()
        log.exception("auto-accept assessment failed for swing %s", swing.id)


# --- Queries shared with the API ---------------------------------------------------------------


def latest_pose_sequence(db: Session, swing_id: uuid.UUID) -> PoseSequence | None:
    return db.scalar(
        select(PoseSequence).where(PoseSequence.swing_id == swing_id).order_by(PoseSequence.created_at.desc()).limit(1)
    )


def load_pose(seq: PoseSequence) -> PoseData:
    return PoseData.from_npz(get_storage().get_bytes(seq.keypoint_uri))


def predicted_events(db: Session, swing_id: uuid.UUID) -> dict[EventType, SwingEvent]:
    """Newest prediction per event type (the most recent model run wins)."""
    rows = db.scalars(
        select(SwingEvent).where(SwingEvent.swing_id == swing_id).order_by(SwingEvent.created_at)
    ).all()
    out: dict[EventType, SwingEvent] = {}
    for r in rows:
        out[r.event_type] = r
    return out


def event_corrections(db: Session, swing_id: uuid.UUID) -> dict[EventType, Label]:
    """Latest human correction per event type; a null frame_index means 'reverted'."""
    rows = db.scalars(
        select(Label)
        .where(Label.task == EVENT_LABEL_TASK, Label.target_type == "swing", Label.target_id == swing_id)
        .order_by(Label.created_at)
    ).all()
    out: dict[EventType, Label] = {}
    for r in rows:
        et = EventType(r.corrected_value["event_type"])
        if r.corrected_value.get("frame_index") is None:
            out.pop(et, None)
        else:
            out[et] = r
    return out


def effective_events(db: Session, swing_id: uuid.UUID) -> dict[EventType, int]:
    frames = {et: e.frame_index for et, e in predicted_events(db, swing_id).items()}
    for et, lbl in event_corrections(db, swing_id).items():
        frames[et] = int(lbl.corrected_value["frame_index"])
    return frames


def recompute_metrics(db: Session, swing: Swing, pose: PoseData | None = None) -> list[Metric]:
    if pose is None:
        seq = latest_pose_sequence(db, swing.id)
        if seq is None:
            return []
        pose = load_pose(seq)
    values = compute_metrics(pose, effective_events(db, swing.id), handedness_for_session(db, swing.session_id),
                             club=effective_club(db, swing.id))
    db.execute(delete(Metric).where(Metric.swing_id == swing.id, Metric.pipeline_version == PIPELINE_VERSION))
    rows = [
        Metric(swing_id=swing.id, pipeline_version=PIPELINE_VERSION, metric_name=v.metric_name,
               event_ref=v.event_ref, value=v.value, unit=v.unit, is_estimate=v.is_estimate)
        for v in values
    ]
    db.add_all(rows)
    db.commit()
    return rows


def swings_needing_metrics(db: Session) -> list[uuid.UUID]:
    """Swings with pose but no metrics at the current PIPELINE_VERSION (e.g. after a formula bump)."""
    has_pose = select(PoseSequence.swing_id).distinct()
    current = select(Metric.swing_id).where(Metric.pipeline_version == PIPELINE_VERSION).distinct()
    return list(db.scalars(select(Swing.id).where(Swing.id.in_(has_pose), Swing.id.not_in(current))).all())


def recompute_all_metrics(db: Session, on_stage: Callable[[str], None] = lambda s: None) -> int:
    """Recompute metrics for every swing with pose (pose is cached, so this is seconds per swing)."""
    ids = list(db.scalars(select(PoseSequence.swing_id).distinct()).all())
    for n, sid in enumerate(ids, 1):
        swing = db.get(Swing, sid)
        if swing is not None:
            recompute_metrics(db, swing)
        on_stage(f"metrics {n}/{len(ids)}")
    return len(ids)


# --- Entry point used by the worker ------------------------------------------------------------


def process_video(db: Session, video_id: uuid.UUID, force: bool = False,
                  on_stage: Callable[[str], None] = lambda s: None) -> None:
    video = db.get(Video, video_id)
    if video is None:
        raise PermanentError(f"video {video_id} not found")
    with tempfile.TemporaryDirectory(prefix="hitfar-") as tmp:
        workdir = Path(tmp)
        try:
            on_stage("preprocess")
            preprocess_video(db, video, workdir)
        except PermanentError as e:
            video.status = VideoStatus.failed
            video.error = str(e)
            db.commit()
            raise
        if video.parent_video_id is None:
            clips = clips_of(db, video) or split_video(db, video, workdir, on_stage)
            if clips:
                on_stage("queueing swings")
                queue_clips(db, clips, force=force)
                return
        on_stage("swing")
        swing = ensure_swing(db, video)
        on_stage("pose")
        seq = run_pose_stage(db, swing, video, workdir, force=force)
        pose = load_pose(seq)
        on_stage("events")
        run_event_stage(db, swing, pose)
        on_stage("sound")
        run_sound_stage(db, swing, video, workdir, force=force)
        on_stage("club")
        run_club_stage(db, swing, video, workdir, pose, force=force)
        on_stage("metrics")
        recompute_metrics(db, swing, pose)
        _assess(db, swing)
