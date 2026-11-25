"""add empty flags to detections

Revision ID: b9d0e1f2a3b4
Revises: a8c9d0e1f2a3
Create Date: 2026-11-25 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "b9d0e1f2a3b4"
down_revision: str | None = "a8c9d0e1f2a3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("detections") as batch_op:
        batch_op.add_column(
            sa.Column("is_empty", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch_op.add_column(sa.Column("empty_reason", sa.String(length=32), nullable=True))
        batch_op.create_index("ix_detections_is_empty", ["is_empty"])

    op.execute(
        """
        UPDATE detections
        SET is_empty = TRUE, empty_reason = 'no_objects'
        WHERE NOT EXISTS (
            SELECT 1 FROM detection_boxes
            WHERE detection_boxes.detection_id = detections.id
        )
        """
    )


def downgrade() -> None:
    with op.batch_alter_table("detections") as batch_op:
        batch_op.drop_index("ix_detections_is_empty")
        batch_op.drop_column("empty_reason")
        batch_op.drop_column("is_empty")
