"""shot_outcomes.suggested_contact: the sound's contact suggestion shown when contact was tagged

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-02 16:30:00

Records what the impact-sound suggestion said when the golfer first tagged contact with it on
screen, so a tag that agrees with a suggestion can be told apart from an independent one (and
weighed or left out later). Null when no suggestion was showing. Nothing reads it for training yet.
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = '0011'
down_revision: str | None = '0010'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column('shot_outcomes', sa.Column('suggested_contact', sa.String(10), nullable=True))


def downgrade() -> None:
    op.drop_column('shot_outcomes', 'suggested_contact')
