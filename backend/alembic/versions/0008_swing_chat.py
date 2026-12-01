"""swing chat: diagnosis turns, and shot-outcome tags set from the chat

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-01 17:30:00

- diagnoses.kind: "diagnosis" starts a conversation (key frames sent), "followup" continues it.
  Existing rows are diagnoses, so each one starts its own conversation.
- diagnoses.outcome_change: the shot-outcome tags a chat turn set (and what they replaced), so the
  golfer can undo them.
- shot_outcomes.ai_fields: which tag fields currently hold a value the chat set rather than the
  golfer. A hand-set tag is never overwritten by the chat unless the golfer asks in the chat.
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0008'
down_revision: str | None = '0007'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column('diagnoses', sa.Column('kind', sa.String(20), nullable=False, server_default='diagnosis'))
    op.add_column('diagnoses', sa.Column('outcome_change', postgresql.JSONB()))
    op.add_column('shot_outcomes', sa.Column('ai_fields', postgresql.JSONB()))


def downgrade() -> None:
    op.drop_column('shot_outcomes', 'ai_fields')
    op.drop_column('diagnoses', 'outcome_change')
    op.drop_column('diagnoses', 'kind')
