"""add_provider_mode

Revision ID: f6a7b8c9d0e1
Revises: e5f6a7b8c9d0
Create Date: 2026-11-24 13:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "f6a7b8c9d0e1"
down_revision: str | None = "e5f6a7b8c9d0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "provider_configs",
        sa.Column(
            "mode",
            sa.String(length=16),
            nullable=False,
            server_default="api",
        ),
    )
    op.execute(
        "UPDATE provider_configs SET mode = 'local' "
        "WHERE provider = 'locate_anything' AND (base_url IS NULL OR base_url = '')"
    )
    op.execute(
        "UPDATE provider_configs SET mode = 'off' "
        "WHERE provider = 'openai_compat' AND (base_url IS NULL OR base_url = '')"
    )


def downgrade() -> None:
    op.drop_column("provider_configs", "mode")
