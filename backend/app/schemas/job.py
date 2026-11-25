from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import ConfigDict, field_validator
from pydantic.alias_generators import to_camel

from .common import BaseSchema


class JobOut(BaseSchema):
    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        from_attributes=True,
    )

    id: uuid.UUID
    project_id: uuid.UUID | None = None
    kind: str
    title: str = ""
    status: str
    stage: str = ""
    progress: float = 0.0
    current: int = 0
    total: int = 0
    message: str = ""
    params: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    cancel_requested: bool = False
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @field_validator("created_at", "started_at", "finished_at", mode="before")
    @classmethod
    def _assume_utc(cls, value: datetime | None) -> datetime | None:
        if isinstance(value, datetime) and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value


class ArtifactOut(BaseSchema):
    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        from_attributes=True,
    )

    id: uuid.UUID
    job_id: uuid.UUID | None = None
    project_id: uuid.UUID | None = None
    kind: str
    name: str
    format: str = ""
    size_bytes: int = 0
    sha256: str = ""
    meta: dict[str, Any] | None = None
    download_url: str = ""
    created_at: datetime | None = None

    @field_validator("created_at", mode="before")
    @classmethod
    def _assume_utc(cls, value: datetime | None) -> datetime | None:
        if isinstance(value, datetime) and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value


class ToolRunIn(BaseSchema):
    params: dict[str, Any] = {}
    project_id: uuid.UUID | None = None
    title: str | None = None
