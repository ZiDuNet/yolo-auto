"""add training options and metrics history

Revision ID: a8c9d0e1f2a3
Revises: a7b8c9d0e1f2
Create Date: 2026-11-25 11:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "a8c9d0e1f2a3"
down_revision: str | None = "a7b8c9d0e1f2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("training_jobs", sa.Column("metrics_history", sa.JSON(), nullable=True))
    op.add_column("training_jobs", sa.Column("options", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("training_jobs", "options")
    op.drop_column("training_jobs", "metrics_history")
