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

VERSION = "impact-sound 0.1.0"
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


def extract_audio(src: Path) -> np.ndarray | None:
    """Mono float32 samples at SR, or None when the file has no audio track (or it can't be read)."""
    from app.pipeline.ingest import ffmpeg_bin

    cmd = [ffmpeg_bin(), "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or len(proc.stdout) < 2 * SR // 10:
        return None
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0


def _envelope(x: np.ndarray) -> np.ndarray:
    n = max(0, (len(x) - WIN) // HOP + 1)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    idx = np.arange(n)[:, None] * HOP + np.arange(WIN)[None, :]
    return np.sqrt(np.mean(x[idx] ** 2, axis=1))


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
    # Candidates loudest first; take the first that looks like a strike.
    seg = env[lo:hi]
    for rel in np.argsort(seg)[::-1][:20]:
        p = lo + int(rel)
        peak = float(env[p])
        if peak <= 0:
            return None
        snr_db = 20 * np.log10(peak / background)
        if snr_db < MIN_SNR_DB:
            return None  # the rest are quieter still
        # Rise: walk back from the peak to where the envelope was under 10% of it.
        i = p
        while i > 0 and env[i - 1] < env[i] and env[i - 1] >= 0.1 * peak:
            i -= 1
        if i > 0 and env[i - 1] >= 0.1 * peak:
            continue  # not the top of a rise (a shoulder of a bigger sound)
        start = i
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


def suggest(features: dict, examples: list[tuple[dict, str]]) -> dict | None:
    """The suggestion for one click, given the golfer's confirmed examples (possibly none)."""
    contact, reason = rule_contact(features)
    rule_hits = sum(rule_contact(f)[0] == c for f, c in examples)
    out = {"contact": contact, "method": "rules", "reason": reason, "confidence": RULES_CONFIDENCE,
           "checked": len(examples), "matched": rule_hits}
    counts = {c: sum(1 for _, k in examples if k == c) for c in CONTACTS}
    kept = [(f, c) for f, c in examples if counts[c] >= MIN_PER_CLASS]
    if len({c for _, c in kept}) >= 2:
        X = np.stack([_vec(f) for f, _ in kept])
        y = [c for _, c in kept]
        loo = sum(_nearest_centroid(np.delete(X, i, 0), y[:i] + y[i + 1:], X[i]) == y[i] for i in range(len(y)))
        rule_kept = sum(rule_contact(f)[0] == c for f, c in kept)
        if loo > rule_kept:
            pc = _nearest_centroid(X, y, _vec(features))
            out = {"contact": pc, "method": "personal",
                   "reason": f"it sounded most like your own {pc} shots",
                   "confidence": round(loo / len(y), 2), "checked": len(y), "matched": int(loo)}
    if out["method"] == "rules" and examples:
        out["confidence"] = round(rule_hits / len(examples), 2) if len(examples) >= MIN_CHECKED else RULES_CONFIDENCE
    if out["checked"] >= MIN_CHECKED and out["matched"] / out["checked"] <= 0.5:
        return None  # no better than a coin flip on this golfer's own tags: say nothing
    return out


def contact_suggestion(db: Session, swing: Swing, user_id: uuid.UUID | None) -> dict | None:
    """What the swing page shows: None once the golfer has a contact tag (theirs always wins), or
    when the swing has no usable impact sound. Read-only: never writes, tags or queues anything."""
    snd = swing.impact_sound
    if not snd or snd.get("status") != "ok" or user_id is None:
        return None
    if db.scalar(select(ShotOutcome.contact).where(ShotOutcome.swing_id == swing.id)) is not None:
        return None
    s = suggest(snd["features"], confirmed_examples(db, user_id, exclude=swing.id))
    if s is not None:
        s["t"] = snd["features"]["t"]
    return s


# --- Pipeline stage -----------------------------------------------------------------------------


def _impact_time(db: Session, swing: Swing, video: Video) -> float | None:
    from app.pipeline.run import effective_events

    f = effective_events(db, swing.id).get(EventType.impact)
    if f is None or not video.fps:
        return None
    return float(f) / float(video.fps)


def analyze(db: Session, swing: Swing, video: Video, raw: Path) -> dict:
    """Detect the click in `raw` (the original upload) and store it on the swing."""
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
    return result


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
    """Swings with events but no impact-sound result from this version."""
    from app.models import SwingEvent

    has_events = select(SwingEvent.swing_id).distinct()
    rows = db.execute(select(Swing.id, Swing.impact_sound).where(Swing.id.in_(has_events))).all()
    return [sid for sid, snd in rows if not snd or snd.get("version") != VERSION]
