from __future__ import annotations

from fastapi import APIRouter

from ...schemas.common import APIResponse
from ...services.prompt_defaults import get_default_prompts

router = APIRouter(prefix="/api/v1", tags=["prompts"])


@router.get("/prompts/defaults")
def prompt_defaults() -> APIResponse:
    return APIResponse(data=get_default_prompts())
