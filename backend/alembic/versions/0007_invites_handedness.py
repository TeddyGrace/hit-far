"""invites, per-golfer handedness, per-golfer duplicate check

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-01 16:00:00

- invites: one-use sign-up links an admin creates (only the token's SHA-256 is stored).
- users.handedness: NULL keeps the deployment default (GOLFER_HANDEDNESS), so existing users see
  no change until they pick a hand on the Account page.
- videos.checksum is no longer unique across the whole app: the pipeline refuses a duplicate only
  within one golfer's videos, so two golfers can upload the same clip.
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0007'
down_revision: str | None = '0006'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column('users', sa.Column('handedness', sa.String(5)))
    op.create_table(
        'invites',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('token_hash', sa.String(64), nullable=False, unique=True),
        sa.Column('created_by', postgresql.UUID(as_uuid=True), sa.ForeignKey('users.id', ondelete='SET NULL')),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('used_at', sa.DateTime(timezone=True)),
        sa.Column('used_by', postgresql.UUID(as_uuid=True), sa.ForeignKey('users.id', ondelete='SET NULL')),
    )
    op.drop_constraint('videos_checksum_key', 'videos', type_='unique')
    op.create_index('ix_videos_checksum', 'videos', ['checksum'])


def downgrade() -> None:
    op.drop_index('ix_videos_checksum', 'videos')
    op.create_unique_constraint('videos_checksum_key', 'videos', ['checksum'])
    op.drop_table('invites')
    op.drop_column('users', 'handedness')
