"""User management for admins (the web app's Users page): accounts, plus one-use invite links for new
golfers. Same account rules as `python -m app.users`."""

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session, aliased

from app.auth import (
    hash_password,
    new_invite,
    normalize_username,
    password_problem,
    require_admin,
    username_problem,
)
from app.db import get_db
from app.models import Invite, RecordingSession, User

router = APIRouter(prefix="/api/users", tags=["users"], dependencies=[Depends(require_admin)])


class UserOut(BaseModel):
    id: uuid.UUID
    username: str
    is_admin: bool
    handedness: str | None  # None: the deployment default
    created_at: datetime
    num_sessions: int


class UserCreate(BaseModel):
    username: str
    password: str
    is_admin: bool = False


class UserPatch(BaseModel):
    password: str | None = None
    is_admin: bool | None = None


def _sessions_owned(db: Session, user_id: uuid.UUID) -> int:
    return db.scalar(select(func.count()).select_from(RecordingSession).where(RecordingSession.user_id == user_id))


def _out(db: Session, u: User) -> UserOut:
    return UserOut(id=u.id, username=u.username, is_admin=u.is_admin, handedness=u.handedness,
                   created_at=u.created_at,
                   num_sessions=_sessions_owned(db, u.id))


def _get_or_404(db: Session, user_id: uuid.UUID) -> User:
    u = db.get(User, user_id)
    if u is None:
        raise HTTPException(404, "user not found")
    return u


def _check_password(pw: str) -> None:
    if problem := password_problem(pw):
        raise HTTPException(422, problem)


class InviteOut(BaseModel):
    id: uuid.UUID
    created_at: datetime
    expires_at: datetime
    created_by: str | None
    used_at: datetime | None
    used_by: str | None
    status: str  # open, used or expired


class InviteCreated(InviteOut):
    token: str  # shown once; only its hash is stored


def _invite_rows(db: Session, invite_id: uuid.UUID | None = None) -> list[InviteOut]:
    maker, joiner = aliased(User), aliased(User)
    q = (select(Invite, maker.username, joiner.username)
         .outerjoin(maker, maker.id == Invite.created_by).outerjoin(joiner, joiner.id == Invite.used_by)
         .order_by(Invite.created_at.desc()))
    q = q.where(Invite.id == invite_id) if invite_id else q.limit(50)
    now = datetime.now(timezone.utc)
    return [InviteOut(id=i.id, created_at=i.created_at, expires_at=i.expires_at, created_by=by,
                      used_at=i.used_at, used_by=used,
                      status="used" if i.used_at else ("expired" if i.expires_at <= now else "open"))
            for i, by, used in db.execute(q).all()]


@router.get("/invites", response_model=list[InviteOut])
def list_invites(db: Session = Depends(get_db)) -> list[InviteOut]:
    return _invite_rows(db)


@router.post("/invites", response_model=InviteCreated, status_code=201)
def create_invite(db: Session = Depends(get_db), me: User = Depends(require_admin)) -> InviteCreated:
    """A one-use link for a new golfer, valid for 7 days. They pick their own username and password;
    they join as a golfer (not an admin), with their own private sessions."""
    inv, token = new_invite(db, me)
    db.commit()
    return InviteCreated(**_invite_rows(db, inv.id)[0].model_dump(), token=token)


@router.delete("/invites/{invite_id}", status_code=204)
def revoke_invite(invite_id: uuid.UUID, db: Session = Depends(get_db)) -> None:
    inv = db.get(Invite, invite_id)
    if inv is None:
        raise HTTPException(404, "invite not found")
    if inv.used_at is not None:
        raise HTTPException(409, "this invite was already used; remove the user instead")
    db.delete(inv)
    db.commit()


@router.get("", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db)) -> list[UserOut]:
    return [_out(db, u) for u in db.scalars(select(User).order_by(User.created_at))]


@router.post("", response_model=UserOut, status_code=201)
def create_user(body: UserCreate, db: Session = Depends(get_db)) -> UserOut:
    name = normalize_username(body.username)
    if problem := username_problem(name):
        raise HTTPException(422, problem)
    _check_password(body.password)
    if db.scalar(select(User.id).where(User.username == name)) is not None:
        raise HTTPException(409, f"user {name!r} already exists")
    u = User(username=name, password_hash=hash_password(body.password), is_admin=body.is_admin)
    db.add(u)
    db.commit()
    return _out(db, u)


@router.patch("/{user_id}", response_model=UserOut)
def update_user(user_id: uuid.UUID, body: UserPatch, db: Session = Depends(get_db),
                me: User = Depends(require_admin)) -> UserOut:
    u = _get_or_404(db, user_id)
    if body.password is not None:
        _check_password(body.password)
        u.password_hash = hash_password(body.password)
    if body.is_admin is not None:
        if u.id == me.id and not body.is_admin:
            raise HTTPException(409, "you can't remove your own admin rights")
        u.is_admin = body.is_admin
    db.commit()
    return _out(db, u)


@router.delete("/{user_id}", status_code=204)
def delete_user(user_id: uuid.UUID, db: Session = Depends(get_db), me: User = Depends(require_admin)) -> None:
    u = _get_or_404(db, user_id)
    if u.id == me.id:
        raise HTTPException(409, "you can't delete yourself")
    if owned := _sessions_owned(db, u.id):
        raise HTTPException(409, f"{u.username!r} still owns {owned} sessions; delete them first")
    db.delete(u)
    db.commit()
