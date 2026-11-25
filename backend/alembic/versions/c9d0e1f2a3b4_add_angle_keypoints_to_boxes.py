"""add angle and keypoints to detection boxes

Revision ID: c9d0e1f2a3b4
Revises: b9d0e1f2a3b4
Create Date: 2026-11-25
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c9d0e1f2a3b4"
down_revision: str | None = "b9d0e1f2a3b4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("detection_boxes", sa.Column("angle", sa.Float(), nullable=True))
    op.add_column("detection_boxes", sa.Column("keypoints", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("detection_boxes", "keypoints")
    op.drop_column("detection_boxes", "angle")
