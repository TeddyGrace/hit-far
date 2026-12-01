"""swings.impact_sound: the club-ball click found in the upload's audio

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-01 23:45:00

Sound features of the impact click (or why there were none), used only to suggest a contact tag
that the golfer confirms with a tap. Existing swings are analyzed by an `impact_sound` job queued
at API start-up.
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0010'
down_revision: str | None = '0009'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column('swings', sa.Column('impact_sound', postgresql.JSONB(astext_type=sa.Text()), nullable=True))


def downgrade() -> None:
    op.drop_column('swings', 'impact_sound')
