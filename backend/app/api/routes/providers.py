"""Model-provider settings and model discovery endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException

from ...schemas.common import APIResponse, BaseSchema
from ...services import jev_service, modelscope_locate, openai_compat, provider_store

router = APIRouter(prefix="/api/v1/providers", tags=["providers"])

ProviderId = Literal[
    "typesafe",
    "openrouter",
    "openai_compat",
    "locate_anything",
    "modelscope",
]


class ProviderSaveIn(BaseSchema):
    provider: ProviderId
    mode: Literal["off", "api", "local"] = "api"
    base_url: str = ""
    api_key: str | None = None
    model: str = ""


class ProviderTestIn(BaseSchema):
    provider: ProviderId
    mode: Literal["off", "api", "local"] | None = None
    base_url: str = ""
    api_key: str | None = None
    model: str = ""


class ProviderModelsIn(BaseSchema):
    provider: ProviderId
    mode: Literal["off", "api", "local"] | None = None
    base_url: str = ""
    api_key: str | None = None


def _effective_values(
    provider: ProviderId,
    mode: str | None,
    base_url: str,
    api_key: str | None,
    model: str,
) -> tuple[str, str, str, str]:
    saved = provider_store.get_profile(provider)
    resolved_mode = mode or saved.mode
    resolved_base = (base_url or saved.base_url).strip()
    resolved_key = saved.api_key if not api_key else api_key.strip()
    resolved_model = (model or saved.model).strip()
    return resolved_mode, resolved_base, resolved_key, resolved_model


@router.get("")
def get_provider_settings() -> APIResponse:
    return APIResponse(data=provider_store.public_state())


@router.put("")
def save_provider_settings(body: ProviderSaveIn) -> APIResponse:
    base_url = body.base_url.strip()
    model = body.model.strip()
    if body.mode != "off" and not model:
        raise HTTPException(400, detail="Model is required")
    normalized_base = ""
    if base_url:
        try:
            if body.provider in ("typesafe", "openrouter"):
                normalized_base = jev_service.normalize_base_url(body.provider, base_url)
            elif body.provider == "modelscope":
                # ModelScope Studio is a Gradio app root, not an OpenAI /v1 URL.
                normalized_base = base_url.rstrip("/")
            else:
                normalized_base = openai_compat.normalize_base_url(base_url)
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
    if body.mode == "api" and not normalized_base:
        raise HTTPException(400, detail="Base URL is required")
    if body.mode == "local" and body.provider == "modelscope":
        raise HTTPException(400, detail="魔搭通道只支持 API 模式")
    if body.mode == "local" and body.provider != "locate_anything" and not normalized_base:
        raise HTTPException(
            400,
            detail="Base URL is required for a local deployment",
        )
    if body.mode == "local" and body.provider == "locate_anything":
        normalized_base = ""

    try:
        provider_store.save_profile(
            body.provider,
            base_url=normalized_base,
            model=model,
            mode=body.mode,
            api_key=body.api_key if body.api_key else None,
        )
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    return APIResponse(data=provider_store.public_state())


@router.post("/test")
def test_provider(body: ProviderTestIn) -> APIResponse:
    try:
        mode, base_url, api_key, model = _effective_values(
            body.provider, body.mode, body.base_url, body.api_key, body.model
        )
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    if mode == "off":
        return APIResponse(
            data={
                "ok": True,
                "modelCount": 0,
                "message": "该接入已关闭，不会参与预标注。",
                "model": model,
                "mode": mode,
            }
        )
    if body.provider == "locate_anything" and mode == "local":
        from ...services.locate_anything import get_model_status

        status = get_model_status()
        return APIResponse(
            data={
                "ok": True,
                "modelCount": 0,
                "message": "LocateAnything 使用本地权重；连接测试无需 Base URL。",
                "model": model or "nvidia/LocateAnything-3B",
                "local": True,
                "mode": mode,
                "status": status.get("state", "unloaded"),
            }
        )

    if body.provider == "modelscope":
        try:
            result = modelscope_locate.probe(base_url, api_key)
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        return APIResponse(
            data={
                "ok": True,
                "modelCount": 0,
                **result,
                "model": model,
                "mode": mode,
            }
        )
    if not base_url:
        raise HTTPException(400, detail="Base URL is required")

    if body.provider in ("typesafe", "openrouter"):
        try:
            result = jev_service.probe_decision_api(
                provider=body.provider,
                base_url=base_url,
                api_key=api_key,
                model=model,
            )
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        return APIResponse(
            data={
                "ok": True,
                "modelCount": 0,
                **result,
                "model": model,
                "mode": mode,
            }
        )

    if body.provider in ("openai_compat", "locate_anything"):
        try:
            result = openai_compat.fetch_models(base_url, api_key=api_key)
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        return APIResponse(
            data={
                "ok": True,
                "modelCount": len(result["models"]),
                "resolvedBaseUrl": result["resolvedBaseUrl"],
                "endpoint": result["endpoint"],
                "message": f"连接成功，发现 {len(result['models'])} 个模型。",
                "model": model,
                "mode": mode,
            }
        )

    try:
        result = openai_compat.probe_endpoint(base_url, api_key=api_key)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    return APIResponse(
        data={
            "ok": True,
            "modelCount": 0,
            **result,
            "model": model,
            "mode": mode,
        }
    )


@router.post("/models")
def discover_models(body: ProviderModelsIn) -> APIResponse:
    if body.provider not in ("openai_compat", "locate_anything"):
        raise HTTPException(
            400,
            detail="该提供方没有标准模型目录，请直接填写模型名。",
        )

    try:
        saved = provider_store.get_profile(body.provider)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    mode = body.mode or saved.mode
    if mode == "off":
        raise HTTPException(400, detail="该接入已关闭；请先选择 API 或本地模式。")
    if body.provider == "locate_anything" and mode == "local":
        raise HTTPException(
            400,
            detail="LocateAnything 本地权重没有远程模型目录；请切换到 API 模式。",
        )
    resolved_base = (body.base_url or saved.base_url).strip()
    resolved_key = (body.api_key or "").strip() or saved.api_key
    if not resolved_base:
        raise HTTPException(400, detail="Base URL is required")

    try:
        result = openai_compat.fetch_models(resolved_base, api_key=resolved_key)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    return APIResponse(data=result)
