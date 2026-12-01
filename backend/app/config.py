from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://postgres@localhost:5432/hitfar"

    # Auth: users log in with username + password. On the first start with no users, an admin
    # OWNER_USERNAME user is created with APP_PASSWORD and given all existing data; after that
    # APP_PASSWORD is not used. Admins add users on the web app's Users page (or `python -m app.users`).
    app_password: str = "changeme"
    owner_username: str = "owner"
    # Account recovery: when set, every API start sets the owner's (the first user's) password to this.
    # Set it, wait for the redeploy, log in, then delete the variable.
    owner_password_reset: str | None = None
    secret_key: str = "dev-secret-change-me"
    session_max_age_s: int = 60 * 60 * 24 * 30
    cookie_secure: bool = False

    # Storage. "s3" for Railway Buckets / R2 / S3, "local" for dev + tests.
    storage_backend: Literal["s3", "local"] = "local"
    local_storage_dir: Path = Path("./.data/storage")
    s3_endpoint_url: str | None = Field(
        None, validation_alias=AliasChoices("S3_ENDPOINT_URL", "BUCKET_ENDPOINT")
    )
    s3_bucket: str | None = Field(None, validation_alias=AliasChoices("S3_BUCKET", "BUCKET_NAME"))
    s3_access_key_id: str | None = Field(
        None, validation_alias=AliasChoices("S3_ACCESS_KEY_ID", "BUCKET_ACCESS_KEY_ID")
    )
    s3_secret_access_key: str | None = Field(
        None,
        validation_alias=AliasChoices("S3_SECRET_ACCESS_KEY", "BUCKET_SECRET_ACCESS_KEY"),
    )
    s3_region: str = Field("auto", validation_alias=AliasChoices("S3_REGION", "BUCKET_REGION"))
    s3_addressing_style: Literal["virtual", "path", "auto"] = "virtual"
    # Public origin of the web app; used for bucket CORS so browsers can PUT presigned uploads.
    public_origin: str | None = None

    # Pipeline
    ffmpeg_bin: str | None = None  # defaults to the imageio-ffmpeg bundled binary
    pose_model_path: Path = Path("./.data/models/pose_landmarker_heavy.task")
    pose_model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
    )
    proxy_max_side: int = 1280
    golfer_handedness: Literal["right", "left"] = "right"

    # Diagnosis (Claude). The SDK reads ANTHROPIC_API_KEY from the environment.
    # Sonnet 5 at medium effort: vision + structured output at well under Opus cost. Set
    # DIAGNOSIS_MODEL=claude-opus-5 / DIAGNOSIS_EFFORT=high for the most thorough read.
    diagnosis_model: str = "claude-sonnet-5"
    diagnosis_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    diagnosis_timeout_s: float = 120.0

    # Training (event model). GolfDB: labels from GitHub, 160px clips from the authors' Drive link.
    golfdb_labels_url: str = "https://raw.githubusercontent.com/wmcnally/golfdb/master/data/golfDB.pkl"
    golfdb_videos_url: str = "https://drive.google.com/file/d/1uBwRxFxW04EqG87VCoX3l6vXeV5T5JYJ/view"
    train_workers: int | None = None  # pose-extraction processes; default = CPU count

    # Outcome models: retrain after this many outcome tags/edits. The LLM "explain in words" button
    # is off by default; the models, not the LLM, produce the findings.
    outcome_retrain_every: int = 3
    outcome_llm_explain: bool = False

    # Club detector (stage 2): once its data gate is met, retrain after this many new shaft checks,
    # or after this many new swings (at least a quarter more than the last run saw, so a large library
    # isn't retrained for every handful of swings).
    club_retrain_every: int = 10
    club_retrain_new_swings: int = 5

    # Event model: retrain on its own after this many changes to its training data since the last
    # run (a swing marked or unmarked "events reviewed", or an event fix on a reviewed swing).
    # Unreviewed swings aren't training data, so new swings alone don't trigger it.
    events_retrain_every: int = 3

    # Auto-accept (review). When a swing finishes processing, model results the models are sure of
    # are accepted without a human look ("auto-accepted, tap to fix"); the rest go on the Review page.
    # An event is accepted at or above this confidence (all 8 must be, for the swing's events).
    auto_accept_event_conf: float = 0.6
    # A shaft check (the shaft at each event frame) is accepted at or above this track confidence,
    # and, when the club detector is active, only if the line tracker agrees within this many degrees.
    auto_accept_club_conf: float = 0.8
    auto_accept_club_agree_deg: float = 6.0
    # Training weight of auto-accepted data (oversampling factor). Your own checks weigh 20 (events)
    # and 5 (shaft frames); unchecked tracker pseudo-labels weigh 1. Auto-accepts never trigger a
    # retrain and never go into held-out evaluation.
    auto_accept_event_weight: int = 5
    auto_accept_club_weight: int = 2
    # Untagged nudge: swings from today (1) or the last N days that have no outcome tag.
    untagged_nudge_days: int = 1

    # On API start, queue housekeeping jobs: metric recompute after a formula change, the first
    # event-model training run if no trained event model exists yet, and any retrain that's due.
    auto_start_jobs: bool = True

    # Worker
    worker_poll_interval_s: float = 2.0
    job_lock_timeout_s: int = 60 * 30

    web_dist_dir: Path = Path(__file__).resolve().parents[2] / "web" / "dist"


@lru_cache
def get_settings() -> Settings:
    return Settings()
