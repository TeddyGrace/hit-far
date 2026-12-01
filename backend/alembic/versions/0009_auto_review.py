"""swings.auto_review: confidence-gated auto-accept of events and shaft checks

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-01 18:00:00

Holds the models' own confidence verdict per swing (auto-accepted vs unsure) and any bulk accept
from the Review page. Kept apart from labels, which stay human-only. Existing swings are assessed
by an `assess_swings` job queued at API start-up.
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0009'
down_revision: str | None = '0008'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column('swings', sa.Column('auto_review', postgresql.JSONB(astext_type=sa.Text()), nullable=True))


def downgrade() -> None:
    op.drop_column('swings', 'auto_review')
