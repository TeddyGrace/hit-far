"""Multi-user auth: username + password (scrypt-hashed) -> signed, httpOnly session cookie.

There is no open sign-up. A new golfer joins with a one-use invite link an admin makes on the
Users page, or an admin adds them there (or with `python -m app.users`). The first user (the owner)
is an admin. Each golfer manages their own password and handedness on the Account page.
"""

import base64
import hashlib
import hmac
import logging
import re
import secrets
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from pydantic import BaseModel
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_db
from app.models import Dataset, Invite, Model, RecordingSession, User

log = logging.getLogger(__name__)

COOKIE_NAME = "hitfar_session"
router = APIRouter(prefix="/api/auth", tags=["auth"])

# scrypt at n=2^14, r=8 (16 MiB, ~50 ms): stdlib only, no extra dependency.
_N, _R, _P = 2**14, 8, 1

MIN_PASSWORD = 8
INVITE_TTL = timedelta(days=7)
_USERNAME_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,49}")


def normalize_username(name: str) -> str:
    """Usernames are case-insensitive: stored lower-case and trimmed."""
    return name.strip().lower()


def username_problem(name: str) -> str | None:
    """Why a (normalized) username can't be used, or None if it's fine."""
    if not _USERNAME_RE.fullmatch(name):
        return "username must be 1-50 characters: letters, digits, '.', '_' or '-'"
    return None


def password_problem(password: str) -> str | None:
    if len(password) < MIN_PASSWORD:
        return f"password must be at least {MIN_PASSWORD} characters"
    return None


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
    return f"scrypt${_N}${_R}${_P}${b64(salt)}${b64(dk)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt, dk = stored.split("$")
        if algo != "scrypt":
            return False
        want = base64.b64decode(dk)
        got = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p),
                             dklen=len(want))
    except ValueError:
        return False
    return hmac.compare_digest(got, want)


_DUMMY_HASH = hash_password(secrets.token_hex(16))  # equalises timing for unknown usernames


def _signer(s: Settings) -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(s.secret_key, salt="session")


def _password_version(user: User) -> str:
    """Changes whenever the password does, so a new password signs out every other browser."""
    return hashlib.sha256(user.password_hash.encode()).hexdigest()[:16]


def set_session_cookie(response: Response, user: User, s: Settings) -> None:
    response.set_cookie(
        COOKIE_NAME, _signer(s).dumps({"uid": str(user.id), "pwv": _password_version(user)}),
        max_age=s.session_max_age_s, httponly=True, secure=s.cookie_secure, samesite="lax", path="/",
    )


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def current_user(request: Request, db: Session = Depends(get_db), s: Settings = Depends(get_settings)) -> User:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(401, "not authenticated")
    try:
        data = _signer(s).loads(token, max_age=s.session_max_age_s)
    except (BadSignature, SignatureExpired):
        raise HTTPException(401, "session expired") from None
    try:
        user = db.get(User, uuid.UUID(data["uid"])) if isinstance(data, dict) and "uid" in data else None
    except ValueError:
        user = None
    if user is None:  # a pre-multi-user cookie, or the user was deleted
        raise HTTPException(401, "session expired")
    # Cookies from before password versions existed carry no "pwv" and stay valid until they expire.
    if "pwv" in data and not hmac.compare_digest(str(data["pwv"]), _password_version(user)):
        raise HTTPException(401, "session expired")  # the password changed since this login
    return user


# Router-level guard; FastAPI caches it per request, so endpoints can also take `current_user`.
require_auth = current_user


def require_admin(user: User = Depends(current_user)) -> User:
    if not user.is_admin:
        raise HTTPException(403, "only an admin can do that")
    return user


def bootstrap_users(db: Session, s: Settings) -> None:
    """On API start: with no users yet, create the owner (an admin) from APP_PASSWORD so the existing
    login keeps working; make sure someone is an admin; then give any rows from before users existed
    to the first user."""
    first = db.scalar(select(User).order_by(User.created_at).limit(1))
    if first is None:
        first = User(username=normalize_username(s.owner_username), password_hash=hash_password(s.app_password),
                     is_admin=True)
        db.add(first)
        db.flush()
        log.info("created user %r from APP_PASSWORD", first.username)
    elif db.scalar(select(User.id).where(User.is_admin).limit(1)) is None:
        first.is_admin = True  # nobody could manage users otherwise
    if s.owner_password_reset:
        if problem := password_problem(s.owner_password_reset):
            log.error("OWNER_PASSWORD_RESET ignored: %s", problem)
        else:
            first.password_hash = hash_password(s.owner_password_reset)
            first.is_admin = True
            log.warning("reset the password of owner %r from OWNER_PASSWORD_RESET; delete that variable now",
                        first.username)
    db.execute(update(RecordingSession).where(RecordingSession.user_id.is_(None)).values(user_id=first.id))
    db.execute(update(Dataset).where(Dataset.user_id.is_(None), Dataset.task == "outcome").values(user_id=first.id))
    db.execute(update(Model).where(Model.user_id.is_(None), Model.task.startswith("outcome_"))
               .values(user_id=first.id))
    db.commit()


class LoginIn(BaseModel):
    username: str
    password: str


@router.post("/login")
def login(body: LoginIn, response: Response, db: Session = Depends(get_db),
          s: Settings = Depends(get_settings)) -> dict:
    user = db.scalar(select(User).where(User.username == normalize_username(body.username)))
    ok = verify_password(body.password, user.password_hash if user else _DUMMY_HASH)
    if user is None or not ok:
        time.sleep(1.0)  # blunt brute-force damping; a handful of users, so latency is fine
        raise HTTPException(401, "wrong username or password")
    set_session_cookie(response, user, s)
    return me_out(user, s)


@router.post("/logout")
def logout(response: Response) -> dict:
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True}


def me_out(user: User, s: Settings) -> dict:
    return {"ok": True, "username": user.username, "is_admin": user.is_admin,
            "handedness": user.handedness or s.golfer_handedness, "default_handedness": s.golfer_handedness}


@router.get("/me")
def me(user: User = Depends(current_user), s: Settings = Depends(get_settings)) -> dict:
    return me_out(user, s)


# --- Account page: each golfer's own password and hand ----------------------------------------


class AccountPatch(BaseModel):
    handedness: Literal["right", "left"]


@router.patch("/me")
def update_me(body: AccountPatch, user: User = Depends(current_user), db: Session = Depends(get_db),
              s: Settings = Depends(get_settings)) -> dict:
    """Set the hand you swing with. Events and metrics depend on it, so a change re-detects events
    and recomputes metrics for all your swings, then retrains your outcome models."""
    before = user.handedness or s.golfer_handedness
    user.handedness = body.handedness
    queued = 0
    if body.handedness != before:
        from app.automation import queue_handedness_change

        queued = queue_handedness_change(db, user.id)
    db.commit()
    return {**me_out(user, s), "swings_queued": queued}


class PasswordIn(BaseModel):
    current_password: str
    new_password: str


@router.post("/password")
def change_password(body: PasswordIn, response: Response, user: User = Depends(current_user),
                    db: Session = Depends(get_db), s: Settings = Depends(get_settings)) -> dict:
    """Change your own password. Other browsers signed in as you are signed out; this one stays in."""
    if not verify_password(body.current_password, user.password_hash):
        time.sleep(1.0)
        raise HTTPException(403, "current password is wrong")
    if problem := password_problem(body.new_password):
        raise HTTPException(422, problem)
    user.password_hash = hash_password(body.new_password)
    db.commit()
    set_session_cookie(response, user, s)
    return me_out(user, s)


# --- Invites: an admin makes a one-use link; the new golfer picks a username and password --------


def new_invite(db: Session, created_by: User) -> tuple[Invite, str]:
    token = secrets.token_urlsafe(24)
    inv = Invite(token_hash=hash_token(token), created_by=created_by.id,
                 expires_at=datetime.now(timezone.utc) + INVITE_TTL)
    db.add(inv)
    db.flush()
    return inv, token


def _open_invite(db: Session, token: str) -> Invite | None:
    return db.scalar(select(Invite).where(Invite.token_hash == hash_token(token), Invite.used_at.is_(None),
                                          Invite.expires_at > datetime.now(timezone.utc)))


_BAD_INVITE = "this invite link is not valid: it may have been used, revoked or expired. Ask for a new one."


class InviteCheckIn(BaseModel):
    token: str


@router.post("/invite/check")
def check_invite(body: InviteCheckIn, db: Session = Depends(get_db)) -> dict:
    """The join page asks this before showing the form. The token travels in the body (it lives in
    the link's #fragment), so it never lands in a server or proxy log."""
    inv = _open_invite(db, body.token)
    if inv is None:
        time.sleep(1.0)  # no cheap guessing
        raise HTTPException(404, _BAD_INVITE)
    return {"ok": True, "expires_at": inv.expires_at}


class InviteAcceptIn(BaseModel):
    token: str
    username: str
    password: str


@router.post("/invite/accept")
def accept_invite(body: InviteAcceptIn, response: Response, db: Session = Depends(get_db),
                  s: Settings = Depends(get_settings)) -> dict:
    """Create your account from an invite and sign in. The invite is claimed and the user created
    in one transaction, so a link works exactly once even if it's submitted twice at the same time."""
    name = normalize_username(body.username)
    if problem := username_problem(name):
        raise HTTPException(422, problem)
    if problem := password_problem(body.password):
        raise HTTPException(422, problem)
    now = datetime.now(timezone.utc)
    claimed = db.scalar(
        update(Invite)
        .where(Invite.token_hash == hash_token(body.token), Invite.used_at.is_(None), Invite.expires_at > now)
        .values(used_at=now).returning(Invite.id))
    if claimed is None:
        db.rollback()
        time.sleep(1.0)
        raise HTTPException(404, _BAD_INVITE)
    if db.scalar(select(User.id).where(User.username == name)) is not None:
        db.rollback()  # the invite stays unused
        raise HTTPException(409, f"the username {name!r} is taken; pick another")
    user = User(username=name, password_hash=hash_password(body.password), is_admin=False)
    db.add(user)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, f"the username {name!r} is taken; pick another") from None
    db.execute(update(Invite).where(Invite.id == claimed).values(used_by=user.id))
    db.commit()
    log.info("user %r joined with an invite", user.username)
    set_session_cookie(response, user, s)
    return me_out(user, s)
