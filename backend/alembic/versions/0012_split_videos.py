"""videos.parent_video_id + segment columns: one clip per swing from a long upload

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-03 01:30:00

A long range video holding several swings is split into one clip per swing. Each clip is a video
row pointing at its upload, with its index and its start and end time (seconds) in the upload.
Existing videos are unchanged: they keep their one swing and have no parent.
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0012'
down_revision: str | None = '0011'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column('videos', sa.Column('parent_video_id', postgresql.UUID(as_uuid=True), nullable=True))
    op.add_column('videos', sa.Column('segment_index', sa.Integer(), nullable=True))
    op.add_column('videos', sa.Column('segment_start_s', sa.Float(), nullable=True))
    op.add_column('videos', sa.Column('segment_end_s', sa.Float(), nullable=True))
    op.create_foreign_key('videos_parent_video_id_fkey', 'videos', 'videos', ['parent_video_id'], ['id'],
                          ondelete='CASCADE')
    op.create_index('ix_videos_parent_video_id', 'videos', ['parent_video_id'])


def downgrade() -> None:
    op.drop_index('ix_videos_parent_video_id', table_name='videos')
    op.drop_constraint('videos_parent_video_id_fkey', 'videos', type_='foreignkey')
    op.drop_column('videos', 'segment_end_s')
    op.drop_column('videos', 'segment_start_s')
    op.drop_column('videos', 'segment_index')
    op.drop_column('videos', 'parent_video_id')
