"""Impact sound: find the club-ball click in a swing's audio and suggest a contact tag from it.

The proxy is silent (ingest strips audio), so the sound is read from the original upload, which is
kept in storage. Only a few numbers about the click are stored, on `swings.impact_sound`.

The suggestion is only a suggestion. It never becomes a shot_outcomes row, a label or a training
input by itself: the golfer confirms it with one tap, which saves an ordinary contact tag. Clips with
no usable sound (no audio track, silence, or the stretched sound of slow-mo exports) get none.

How the suggestion is made, simplest first:
* rules on the click's sound: a dull, bass-heavy or slow-rising thud reads as fat (turf before
  ball); a bright, high-pitched click reads as thin; anything else as solid. A rough guess.
* once the golfer has confirmed enough tags on swings with a usable sound, a nearest-centroid
  model on their own swings. It replaces the rules only when it matches their tags more often
  (leave-one-out), and the suggestion says how often the method it used matched.
"""

import logging
import subprocess
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import EventType, RecordingSession, ShotOutcome, Swing, Video

log = logging.getLogger(__name__)

VERSION = "impact-sound 0.2.0"
SR = 32_000  # Hz; enough for a click's spectrum, small to keep in memory
HOP = 32  # 1 ms envelope steps
WIN = 64  # 2 ms RMS window
SEARCH_S = 0.5  # look this far either side of the impact event
MIN_SNR_DB = 15.0  # the click must stand this far above the clip's background
MAX_ATTACK_MS = 15.0  # a real impact rises in a few ms; stretched slow-mo sound does not
MAX_RING_RATIO = 0.35  # 60 ms after the peak the envelope must have fallen below this share of it
FEATURE_MS = 30  # spectrum of the first 30 ms after the onset
LOW_HZ = 400.0
HIGH_HZ = 4000.0
MIN_HIGH_RATIO = 0.01  # a real strike is broadband; time-stretched (slow-mo) sound has ~nothing up here
PEAK_GAP_MS = 30  # candidate peaks are at least this far apart, so one loud sound can't use them all up
MAX_CANDIDATES = 40
STALE_S = 0.15  # a stored click this far from the current impact event is from an old impact: re-listen

CONTACTS = ("fat", "solid", "thin")
# Rules (a starting point; the golfer's own confirmed tags take over, see suggest()).
FAT_LOW_RATIO = 0.35
FAT_ATTACK_MS = 6.0
THIN_CENTROID_HZ = 4500.0
THIN_MAX_LOW_RATIO = 0.15
RULES_CONFIDENCE = 0.4
MIN_PER_CLASS = 4  # confirmed tags per contact class before the personal model can learn it
MIN_CHECKED = 8  # with this many confirmed tags, stay quiet unless the best method beats 50%


@dataclass
class ImpactSound:
    t: float  # seconds from the start of the clip
    snr_db: float
    attack_ms: float  # envelope rise from 10% to 90% of its peak
    decay_ms: float  # time from the peak until the envelope falls 20 dB
    centroid_hz: float  # spectral centroid of the first 30 ms
    low_ratio: float  # share of that energy below 400 Hz
    high_ratio: float  # share above 4 kHz


# --- Audio --------------------------------------------------------------------------------------


class AudioError(RuntimeError):
    """The audio couldn't be decoded (not the same as having none): stored as "error" and retried."""


_NO_AUDIO_STDERR = (b"does not contain any stream", b"matches no streams", b"Output file is empty")


def extract_audio(src: Path) -> np.ndarray | None:
    """Mono float32 samples at SR, or None when the file has no audio track (or under 0.1 s of it).
    Raises AudioError when there is audio that ffmpeg couldn't decode."""
    from app.pipeline.ingest import ffmpeg_bin

    cmd = [ffmpeg_bin(), "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        if any(m in proc.stderr for m in _NO_AUDIO_STDERR):
            return None
        raise AudioError(f"ffmpeg exit {proc.returncode}: {proc.stderr.decode(errors='replace').strip()[-500:]}")
    if len(proc.stdout) < 2 * SR // 10:
        return None
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0


def _envelope(x: np.ndarray) -> np.ndarray:
    """RMS over WIN samples every HOP samples. Built from per-hop energy sums, so memory stays
    proportional to the clip (a long upload never builds a samples-by-window matrix)."""
    k = WIN // HOP
    blocks = len(x) // HOP
    if blocks < k:
        return np.zeros(0, dtype=np.float32)
    xr = np.asarray(x[: blocks * HOP], dtype=np.float32).reshape(blocks, HOP)
    e = np.einsum("ij,ij->i", xr, xr, dtype=np.float64)
    c = np.concatenate(([0.0], np.cumsum(e)))
    win = c[k:] - c[:-k]
    return np.sqrt(np.maximum(win, 0.0) / WIN).astype(np.float32)


def _candidate_peaks(seg: np.ndarray, floor: float, gap: int) -> list[int]:
    """Local maxima of `seg` above `floor`, loudest first, at least `gap` steps apart. Distinct peaks,
    not the loudest samples: a long loud sound (a voice, a neighbour's strike) yields a few
    candidates rather than all of them, so a quieter click nearby is still tried."""
    out: list[int] = []
    for i in np.argsort(seg)[::-1]:
        i = int(i)
        if seg[i] < floor or len(out) >= MAX_CANDIDATES:
            break
        if any(abs(i - j) < gap for j in out):
            continue
        out.append(i)
    return out


def detect_impact(x: np.ndarray, expected_t: float | None = None, sr: int = SR) -> ImpactSound | None:
    """The sharpest loud transient near `expected_t` (the whole clip when None), or None when there
    is no click that is loud, sharp, short and broadband enough to be a strike."""
    env = _envelope(x)
    if env.size < 20:
        return None
    ms = 1000.0 * HOP / sr  # envelope step in ms
    background = float(np.percentile(env, 30)) + 1e-6
    lo, hi = 0, env.size
    if expected_t is not None:
        c = int(expected_t * sr / HOP)
        lo, hi = max(0, c - int(SEARCH_S * sr / HOP)), min(env.size, c + int(SEARCH_S * sr / HOP))
    if hi - lo < 5:
        return None
    # Distinct peaks, loudest first; take the first that looks like a strike.
    floor = background * 10 ** (MIN_SNR_DB / 20)
    lookback = int(2 * MAX_ATTACK_MS / ms)
    for rel in _candidate_peaks(env[lo:hi], floor, max(1, int(PEAK_GAP_MS / ms))):
        p = lo + rel
        peak = float(env[p])
        snr_db = 20 * np.log10(peak / background)
        lb = max(0, p - lookback)
        pre = env[lb:p]
        if pre.size and float(pre.max()) > peak:
            continue  # on the tail of a bigger sound, not the top of its own rise
        # The rise starts where the envelope last sat near the floor: under 10% of the peak, or
        # within 2x the background when the click isn't 20 dB clear of it (noise jitters the rise).
        quiet = np.nonzero(pre < max(0.1 * peak, 2.0 * background))[0]
        if quiet.size == 0:
            continue  # no quiet moment in the last 30 ms: not a sharp onset
        start = lb + int(quiet[-1]) + 1
        i90 = start
        while i90 < p and env[i90] < 0.9 * peak:
            i90 += 1
        attack_ms = max(1.0, (i90 - start + 1) * ms)
        if attack_ms > MAX_ATTACK_MS:
            continue
        after = p + int(60 / ms)
        if after < env.size and env[after] > MAX_RING_RATIO * peak:
            continue  # still loud 60 ms later: a voice or noise, not a click
        j = p
        while j < env.size - 1 and env[j] > 0.1 * peak and (j - p) * ms < 200:
            j += 1
        onset = start * HOP
        clip = x[onset: onset + int(FEATURE_MS * sr / 1000)]
        if clip.size < 64:
            continue
        spec = np.abs(np.fft.rfft(clip * np.hanning(clip.size))) ** 2
        freqs = np.fft.rfftfreq(clip.size, 1 / sr)
        total = float(spec.sum()) + 1e-12
        high = float(spec[freqs >= HIGH_HZ].sum() / total)
        if high < MIN_HIGH_RATIO:
            continue  # pitched down: stretched slow-mo audio, not a usable click
        return ImpactSound(
            t=round(onset / sr, 4),
            snr_db=round(float(snr_db), 1),
            attack_ms=round(attack_ms, 1),
            decay_ms=round(max(1.0, (j - p) * ms), 1),
            centroid_hz=round(float((spec * freqs).sum() / total), 0),
            low_ratio=round(float(spec[freqs < LOW_HZ].sum() / total), 3),
            high_ratio=round(high, 3),
        )
    return None


# --- Suggestion ---------------------------------------------------------------------------------


def rule_contact(f: dict) -> tuple[str, str]:
    """(contact, reason) from the click's sound alone."""
    if f["low_ratio"] >= FAT_LOW_RATIO or f["attack_ms"] >= FAT_ATTACK_MS:
        return "fat", "a dull, bass-heavy thud, like turf before the ball"
    if f["centroid_hz"] >= THIN_CENTROID_HZ and f["low_ratio"] < THIN_MAX_LOW_RATIO:
        return "thin", "a bright, high-pitched click, like the leading edge"
    return "solid", "a crisp, compact click"


def _vec(f: dict) -> np.ndarray:
    return np.array([np.log(max(f["centroid_hz"], 50.0)), f["low_ratio"],
                     np.log(max(f["attack_ms"], 0.5)), np.log(max(f["decay_ms"], 0.5))])


def _nearest_centroid(X: np.ndarray, y: list[str], q: np.ndarray) -> str:
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z, zq = (X - mu) / sd, (q - mu) / sd
    best, best_d = y[0], np.inf
    for c in sorted(set(y)):
        d = float(np.linalg.norm(Z[[k == c for k in y]].mean(0) - zq))
        if d < best_d:
            best, best_d = c, d
    return best


def confirmed_examples(db: Session, user_id: uuid.UUID, exclude: uuid.UUID | None = None) -> list[tuple[dict, str]]:
    """(click features, contact) for this golfer's swings whose contact they tagged themselves (a
    tap, not set by the swing chat) and whose impact sound was usable."""
    rows = db.execute(
        select(Swing.id, Swing.impact_sound, ShotOutcome.contact, ShotOutcome.ai_fields)
        .join(ShotOutcome, ShotOutcome.swing_id == Swing.id)
        .join(RecordingSession, RecordingSession.id == Swing.session_id)
        .where(RecordingSession.user_id == user_id, ShotOutcome.contact.is_not(None), Swing.impact_sound.is_not(None))
    ).all()
    out = []
    for sid, snd, contact, ai in rows:
        if sid == exclude or "contact" in (ai or []) or snd.get("status") != "ok" or contact not in CONTACTS:
            continue
        out.append((snd["features"], contact))
    return out


def _majority_hits(examples: list[tuple[dict, str]]) -> int:
    """How many tags "always guess the golfer's most common contact" gets right."""
    return max((sum(1 for _, k in examples if k == c) for c in CONTACTS), default=0)


def method_stats(examples: list[tuple[dict, str]]) -> dict:
    """Which method suggest() uses for this golfer's confirmed examples, and how it scores.

    The one place the choice is made, so the swing page and the Models page always agree:
    * rules: the sound rules, scored on every confirmed example;
    * personal: the nearest-centroid model on their own swings, used once at least two contact
      types have MIN_PER_CLASS confirmed tags and its leave-one-out score beats both the rules and
      always guessing their most common contact on those same swings.
    `quiet` is True when the chosen method is no better than a coin flip or the majority guess (with
    MIN_CHECKED or more tags), so no suggestion is shown at all. `_X`/`_y` are the personal model's
    training data (not for display)."""
    counts = {c: sum(1 for _, k in examples if k == c) for c in CONTACTS}
    rule_hits = sum(rule_contact(f)[0] == c for f, c in examples)
    st = {"counts": counts, "method": "rules", "checked": len(examples), "matched": rule_hits,
          "majority": _majority_hits(examples), "rules_matched": rule_hits, "personal": None}
    kept = [(f, c) for f, c in examples if counts[c] >= MIN_PER_CLASS]
    if len({c for _, c in kept}) >= 2:
        X = np.stack([_vec(f) for f, _ in kept])
        y = [c for _, c in kept]
        loo = sum(_nearest_centroid(np.delete(X, i, 0), y[:i] + y[i + 1:], X[i]) == y[i] for i in range(len(y)))
        rule_kept = sum(rule_contact(f)[0] == c for f, c in kept)
        st["personal"] = {"checked": len(y), "matched": int(loo), "rules_matched": int(rule_kept),
                          "majority": _majority_hits(kept)}
        if loo > rule_kept and loo > _majority_hits(kept):
            st.update(method="personal", checked=len(y), matched=int(loo), majority=_majority_hits(kept), _X=X, _y=y)
    st["quiet"] = st["checked"] >= MIN_CHECKED and st["matched"] <= max(st["checked"] / 2, st["majority"])
    return st


def suggest(features: dict, examples: list[tuple[dict, str]]) -> dict | None:
    """The suggestion for one click, given the golfer's confirmed examples (possibly none).

    A method only counts as good once it beats both a coin flip and always guessing the golfer's
    most common contact: with mostly solid tags, 80% right is worse than always saying solid."""
    st = method_stats(examples)
    if st["quiet"]:
        return None  # no better than a coin flip or always guessing their usual contact: say nothing
    if st["method"] == "personal":
        pc = _nearest_centroid(st["_X"], st["_y"], _vec(features))
        return {"contact": pc, "method": "personal", "reason": f"it sounded most like your own {pc} shots",
                "confidence": round(st["matched"] / st["checked"], 2), "checked": st["checked"],
                "matched": st["matched"]}
    contact, reason = rule_contact(features)
    confidence = RULES_CONFIDENCE
    if examples and len(examples) >= MIN_CHECKED:
        confidence = round(st["matched"] / len(examples), 2)
    return {"contact": contact, "method": "rules", "reason": reason, "confidence": confidence,
            "checked": st["checked"], "matched": st["matched"]}


def contact_suggestion(db: Session, swing: Swing, user_id: uuid.UUID | None) -> dict | None:
    """What the swing page shows: None once the golfer has a contact tag (theirs always wins), or
    when the swing has no usable impact sound. Read-only: never writes, tags or queues anything."""
    snd = swing.impact_sound
    if not snd or snd.get("status") != "ok" or user_id is None:
        return None
    if db.scalar(select(ShotOutcome.contact).where(ShotOutcome.swing_id == swing.id)) is not None:
        return None
    video = db.get(Video, swing.video_ids[0]) if swing.video_ids else None
    impact_t = _impact_time(db, swing, video) if video is not None else None
    if impact_t is not None and abs(snd["features"]["t"] - impact_t) > STALE_S:
        return None  # the click was found near an older impact; a re-listen is queued for it
    s = suggest(snd["features"], confirmed_examples(db, user_id, exclude=swing.id))
    if s is not None:
        s["t"] = snd["features"]["t"]
    return s


def sound_summary(db: Session, user_id: uuid.UUID) -> dict:
    """The Models page's impact-sound card for one golfer. Read-only: the same numbers suggest() uses
    (via method_stats), the sound status of each of their swings, and how often a suggestion that was
    on screen when they tagged contact matched the tag they kept."""
    st = method_stats(confirmed_examples(db, user_id))
    st.pop("_X", None)
    st.pop("_y", None)
    counts = st["counts"]
    ready = sorted((c for c in CONTACTS if counts[c] >= MIN_PER_CLASS))
    # Tags still needed before the learned model can be tried: fill the two closest contact types.
    closest = sorted(CONTACTS, key=lambda c: -counts[c])[:2]
    st["to_switch"] = sum(max(0, MIN_PER_CLASS - counts[c]) for c in closest)
    st["ready_types"] = ready
    st["min_per_class"] = MIN_PER_CLASS
    st["min_checked"] = MIN_CHECKED

    statuses = db.scalars(
        select(Swing.impact_sound).join(RecordingSession, RecordingSession.id == Swing.session_id)
        .where(RecordingSession.user_id == user_id)
    ).all()
    sound = {"found": 0, "no_click": 0, "no_audio": 0, "error": 0, "pending": 0}
    for s in statuses:
        status = (s or {}).get("status")
        key = {"ok": "found", "no_click": "no_click", "no_audio": "no_audio", "error": "error"}.get(status, "pending")
        sound[key] += 1
    st["sound"] = sound

    rows = db.execute(
        select(ShotOutcome.contact, ShotOutcome.suggested_contact, ShotOutcome.ai_fields)
        .join(Swing, Swing.id == ShotOutcome.swing_id)
        .join(RecordingSession, RecordingSession.id == Swing.session_id)
        .where(RecordingSession.user_id == user_id, ShotOutcome.suggested_contact.is_not(None),
               ShotOutcome.contact.is_not(None))
    ).all()
    shown = [(c, sug) for c, sug, ai in rows if "contact" not in (ai or [])]
    st["shown"] = {"n": len(shown), "kept": sum(1 for c, sug in shown if c == sug)}
    return st


# --- Pipeline stage -----------------------------------------------------------------------------


def _impact_time(db: Session, swing: Swing, video: Video) -> float | None:
    from app.pipeline.run import effective_events

    f = effective_events(db, swing.id).get(EventType.impact)
    if f is None or not video.fps:
        return None
    return float(f) / float(video.fps)


def analyze(db: Session, swing: Swing, video: Video, raw: Path) -> dict:
    """Detect the click in `raw` (the original upload) and store it on the swing. A decode failure
    is stored as "error", which is retried at the next start-up; no_audio and no_click are final."""
    try:
        x = extract_audio(raw)
        if x is None:
            result = {"status": "no_audio"}
        else:
            hit = detect_impact(x, _impact_time(db, swing, video))
            result = {"status": "ok", "features": asdict(hit)} if hit else {"status": "no_click"}
    except Exception as e:  # never fail a swing over its sound
        log.warning("impact sound failed for swing %s: %s", swing.id, e)
        result = {"status": "error"}
    result["version"] = VERSION
    swing.impact_sound = result
    db.commit()
    f = result.get("features") or {}
    log.info("impact sound for swing %s: %s%s", swing.id, result["status"],
             f" at {f['t']:.3f}s, {f['snr_db']} dB" if f else "")
    return result


def requeue_if_moved(db: Session, swing: Swing, video: Video | None) -> bool:
    """Re-listen when the impact event has moved away from the stored click (or no click was found
    near the old one). Called after a golfer's impact fix and after the event model re-detects."""
    from app import jobs

    snd = swing.impact_sound or {}
    if not snd or snd.get("status") == "no_audio" or video is None:
        return False
    impact_t = _impact_time(db, swing, video)
    if impact_t is None:
        return False
    t = (snd.get("features") or {}).get("t")
    if t is not None and abs(t - impact_t) <= STALE_S:
        return False
    queued = jobs.enqueue_once(db, jobs.JOB_IMPACT_SOUND, {"swing_id": str(swing.id)}) is not None
    db.commit()
    return queued


def analyze_swing(db: Session, swing_id: uuid.UUID, workdir: Path) -> dict | None:
    """Worker job: download the original upload and (re)analyze one swing's impact sound."""
    from app.storage import get_storage

    swing = db.get(Swing, swing_id)
    if swing is None:
        return None
    video = db.get(Video, swing.video_ids[0])
    if video is None or not video.file_uri:
        return None
    raw = workdir / f"raw{Path(video.file_uri).suffix.lower() or '.mp4'}"
    get_storage().download_file(video.file_uri, raw)
    return analyze(db, swing, video, raw)


def swings_needing_sound(db: Session) -> list[uuid.UUID]:
    """Swings with events but no impact-sound result from this version, or whose last try failed."""
    from app.models import SwingEvent

    has_events = select(SwingEvent.swing_id).distinct()
    rows = db.execute(select(Swing.id, Swing.impact_sound).where(Swing.id.in_(has_events))).all()
    return [sid for sid, snd in rows
            if not snd or snd.get("version") != VERSION or snd.get("status") == "error"]
