"""Review page: swings with unsure events or shaft checks, "accept the rest", untagged nudge."""

from datetime import datetime

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.auth import current_user, require_auth
from app.config import get_settings
from app.db import get_db
from app.models import RecordingSession, Swing, User
from app.review import accept_all, nudge_window_start, review_list, swing_name, untagged_swings
from app.schemas import ReviewSummary, ReviewSwing, UntaggedNudge

router = APIRouter(prefix="/api/review", tags=["review"], dependencies=[Depends(require_auth)])


def _row(db: Session, sw: Swing, reasons: list[str] | None = None) -> ReviewSwing:
    sess = db.get(RecordingSession, sw.session_id)
    return ReviewSwing(swing_id=sw.id, session_id=sw.session_id, session_name=sess.name if sess else None,
                       name=swing_name(db, sw), created_at=sw.created_at, reasons=reasons or [])


@router.get("", response_model=ReviewSummary)
def get_review(day_start: datetime | None = None, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """`day_start` is the golfer's local midnight (from the browser), for "swings from today"."""
    pending = review_list(db, user.id)
    since = nudge_window_start(day_start)
    untagged = untagged_swings(db, user.id, since)
    return ReviewSummary(
        count=len(pending),
        swings=[_row(db, sw, r) for sw, r in pending],
        untagged=UntaggedNudge(count=len(untagged), days=max(1, get_settings().untagged_nudge_days), since=since,
                               swings=[_row(db, sw) for sw in untagged]),
    )


@router.post("/accept-all")
def post_accept_all(db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Accept the models' answers for everything still on your review list. These count as
    auto-accepted (lower training weight, no retrain), not as your own checks."""
    return {"accepted": accept_all(db, user.id)}
