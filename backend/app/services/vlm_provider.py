"""Visual-grounding provider selection: hosted Jev first, local VLM fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..core.config import settings
from ..core.exceptions import InferenceError
from . import jev_service
from .provider_store import (
    JEV_PROVIDERS,
    apply_active_to_settings,
    apply_profile_to_settings,
    get_active_config,
    get_default_jev_config,
    get_profile,
)

logger = logging.getLogger(__name__)


def _local_fallback_available() -> bool:
    profile = get_profile("locate_anything")
    if profile.mode != "local":
        return False
    model_dir = Path(settings.resolved_model_dir)
    if not (model_dir / "config.json").is_file():
        return False
    try:
        return settings.resolved_device != "cpu"
    except Exception:
        return False


def _augment_with_sam3(
    image_path: str | Path,
    result: dict[str, Any],
    categories: list[str],
) -> dict[str, Any]:
    several = result.get("several_categories") or []
    if not several:
        return result

    from .sam3_client import segment_sam3

    added = 0
    for category in several:
        try:
            proposals = segment_sam3(
                image_path,
                category,
                segmentation=False,
                threshold=0.5,
                mask_threshold=0.5,
            )
        except Exception:
            logger.exception("SAM3 multi-instance fallback failed for %s", category)
            continue
        for proposal in proposals:
            box = dict(proposal)
            box["class_name"] = category
            box.pop("mask_polygon", None)
            box.setdefault("confidence", 1.0)
            result["boxes"].append(box)
            added += 1

    result["boxes"] = jev_service.dedupe_boxes(result["boxes"])
    if added:
        result["used_sam3"] = True
        result["provider"] = "jev+sam3"
    return result


def detect_with_local_vlm(
    image_path: str | Path,
    categories: list[str],
    extra_state: Any = None,
    extra_instructions: str = "",
    category_instructions: dict[str, str] | None = None,
    disable_thinking: bool = True,
    prompt_template: str = "",
) -> dict[str, Any]:
    """Force the local LocateAnything model instead of Jev."""
    from .locate_anything import detect as local_detect

    profile = get_profile("locate_anything")
    if profile.mode == "off":
        raise InferenceError("LocateAnything 已在设置中关闭")
    if profile.mode != "local":
        raise InferenceError("LocateAnything 当前是 API 模式；请切换到本地模式后使用本地权重")
    result = local_detect(
        image_path,
        categories,
        prompt_template=prompt_template,
        extra_instructions=extra_instructions,
    )
    result["provider"] = "vlm"
    result["model_name"] = "LocateAnything-3B"
    result["used_sam3"] = False
    return result


def _detect_openai_profile(
    image_path: str | Path,
    categories: list[str],
    profile,
    *,
    disable_thinking: bool = True,
    extra_state: Any = None,
    extra_instructions: str = "",
    category_instructions: dict[str, str] | None = None,
    prompt_template: str = "",
    provider_name: str = "openai_compat",
) -> dict[str, Any]:
    if profile.mode == "off":
        raise InferenceError(f"{profile.provider} 已在设置中关闭")
    if not profile.base_url:
        raise InferenceError(f"Base URL is not configured for {profile.provider}")
    if not profile.model:
        raise InferenceError(f"Model is not configured for {profile.provider}")
    from .openai_compat import detect as compat_detect

    try:
        result = compat_detect(
            image_path,
            categories,
            profile=profile,
            disable_thinking=disable_thinking,
            extra_state=extra_state,
            extra_instructions=extra_instructions,
            category_instructions=category_instructions,
            prompt_template=prompt_template,
        )
    except InferenceError:
        raise
    except Exception as exc:
        logger.exception("OpenAI-compatible inference failed for %s", profile.provider)
        raise InferenceError(f"{provider_name} inference failed: {exc}") from exc
    result["provider"] = provider_name
    return result


def _detect_jev_profile(
    image_path: str | Path,
    categories: list[str],
    profile,
    *,
    extra_state: Any = None,
    extra_instructions: str = "",
    category_instructions: dict[str, str] | None = None,
    prompt_template: str = "",
    allow_fallback: bool = False,
) -> dict[str, Any]:
    if profile.mode == "off":
        raise InferenceError(f"{profile.provider} 已在设置中关闭")
    if profile.mode == "api" and not profile.api_key:
        raise InferenceError(f"{profile.provider} API key is not configured in Settings")
    apply_profile_to_settings(profile)
    prompt_note = (prompt_template or "").strip()
    jev_instructions = extra_instructions
    if prompt_note:
        jev_instructions = "\n\n".join(
            part for part in (extra_instructions.strip(), prompt_note) if part
        )
    try:
        result = jev_service.detect(
            image_path,
            categories,
            extra_state=extra_state,
            extra_instructions=jev_instructions,
            category_instructions=category_instructions,
        )
        if settings.resolved_jev_multi_instance == "sam3":
            result = _augment_with_sam3(image_path, result, categories)
        return result
    except jev_service.JevRequestError as exc:
        raise InferenceError(f"Jev request failed: {exc}", exc.status_code) from exc
    except jev_service.JevNotConfiguredError as exc:
        raise InferenceError(str(exc), exc.status_code) from exc
    except jev_service.JevUnavailableError as exc:
        if not allow_fallback or not settings.jev_fallback_to_local:
            raise InferenceError(f"Jev unavailable: {exc}", exc.status_code) from exc
        if not _local_fallback_available():
            raise InferenceError(
                f"Jev unavailable ({exc}); local LocateAnything weights are not available.",
                exc.status_code,
            ) from exc
        logger.warning("Jev unavailable (%s); falling back to local VLM", exc)
        result = detect_with_local_vlm(
            image_path,
            categories,
            extra_state,
            extra_instructions,
            category_instructions,
            prompt_template=prompt_template,
        )
        jev_service.mark_fallback()
        return result


def _active_locate_profile():
    profiles = [get_profile("locate_anything"), get_profile("modelscope")]
    active = next(
        (profile for profile in profiles if profile.is_active and profile.enabled),
        None,
    )
    modelscope = profiles[1]
    if (
        "modelscope.net" in profiles[0].base_url.lower()
        and modelscope.configured
        and (active is None or active.provider == "locate_anything")
    ):
        return modelscope
    return active or next(
        (profile for profile in profiles if profile.configured),
        profiles[0],
    )


def _detect_modelscope(
    image_path: str | Path,
    categories: list[str],
    profile,
) -> dict[str, Any]:
    if profile.mode == "off":
        raise InferenceError("LocateAnything · 魔搭 已在设置中关闭")
    if not profile.base_url:
        raise InferenceError("魔搭 Base URL 未配置")
    if not profile.api_key:
        raise InferenceError("魔搭访问令牌（ms- 开头）未配置")
    from .modelscope_locate import detect as modelscope_detect

    try:
        result = modelscope_detect(
            image_path,
            categories,
            base_url=profile.base_url,
            api_key=profile.api_key,
        )
    except InferenceError:
        raise
    except Exception as exc:
        logger.exception("ModelScope LocateAnything inference failed")
        raise InferenceError(f"魔搭 LocateAnything 推理失败：{exc}") from exc
    result["provider"] = "modelscope"
    result["model_name"] = profile.model or "locateanything-3b"
    return result


def detect_with_provider(
    image_path: str | Path,
    categories: list[str],
    disable_thinking: bool = True,
    extra_state: Any = None,
    extra_instructions: str = "",
    category_instructions: dict[str, str] | None = None,
    prompt_template: str = "",
    provider_override: str = "",
) -> dict[str, Any]:
    """Run an explicitly selected provider, or the active provider by default."""
    target = (provider_override or "").strip().lower()

    if target in ("modelscope", "modelscope_locate"):
        if (prompt_template or "").strip():
            logger.info(
                "ModelScope LocateAnything only accepts category names; "
                "custom prompt template is ignored."
            )
        return _detect_modelscope(
            image_path,
            categories,
            get_profile("modelscope"),
        )

    if target in ("vlm", "openai", "openai_compat"):
        profile = get_profile("openai_compat")
        return _detect_openai_profile(
            image_path,
            categories,
            profile,
            disable_thinking=disable_thinking,
            extra_state=extra_state,
            extra_instructions=extra_instructions,
            category_instructions=category_instructions,
            prompt_template=prompt_template,
            provider_name="openai_compat",
        )

    if target == "locate":
        profile = _active_locate_profile()
        if profile.provider == "modelscope":
            if (prompt_template or "").strip():
                logger.info(
                    "ModelScope LocateAnything only accepts category names; "
                    "custom prompt template is ignored."
                )
            return _detect_modelscope(image_path, categories, profile)
        target = "locate_anything"

    if target in ("locate_anything", "locateanything"):
        profile = get_profile("locate_anything")
        if profile.mode == "off":
            raise InferenceError("LocateAnything 已在设置中关闭")
        if profile.mode == "api":
            return _detect_openai_profile(
                image_path,
                categories,
                profile,
                disable_thinking=disable_thinking,
                extra_state=extra_state,
                extra_instructions=extra_instructions,
                category_instructions=category_instructions,
                prompt_template=prompt_template,
                provider_name="locate_anything",
            )
        result = detect_with_local_vlm(
            image_path,
            categories,
            extra_state,
            extra_instructions,
            category_instructions,
            prompt_template=prompt_template,
        )
        result["model_name"] = profile.model or "LocateAnything-3B"
        result["provider"] = "locate_anything"
        return result

    if target in JEV_PROVIDERS:
        profile = get_profile(target)
        return _detect_jev_profile(
            image_path,
            categories,
            profile,
            extra_state=extra_state,
            extra_instructions=extra_instructions,
            category_instructions=category_instructions,
            prompt_template=prompt_template,
        )

    if target == "jev":
        try:
            profile = get_default_jev_config()
        except ValueError as exc:
            raise InferenceError(str(exc)) from exc
        return _detect_jev_profile(
            image_path,
            categories,
            profile,
            extra_state=extra_state,
            extra_instructions=extra_instructions,
            category_instructions=category_instructions,
            prompt_template=prompt_template,
        )

    # Compatibility path for older clients that do not specify a provider.
    active = get_active_config()
    if active.mode == "off":
        raise InferenceError("当前没有启用的模型接入；请在设置中开启 Jev、VLM 或 LocateAnything")
    if active.provider in JEV_PROVIDERS:
        active = apply_active_to_settings()
        if settings.jev_configured:
            return _detect_jev_profile(
                image_path,
                categories,
                active,
                extra_state=extra_state,
                extra_instructions=extra_instructions,
                category_instructions=category_instructions,
                prompt_template=prompt_template,
                allow_fallback=True,
            )
        if not settings.jev_fallback_to_local:
            raise InferenceError("Jev API key not configured and JEV_FALLBACK_TO_LOCAL is disabled")
        result = detect_with_local_vlm(
            image_path,
            categories,
            extra_state,
            extra_instructions,
            category_instructions,
            prompt_template=prompt_template,
        )
        jev_service.mark_fallback()
        return result
    if active.provider == "locate_anything" and active.mode == "local":
        result = detect_with_local_vlm(
            image_path,
            categories,
            extra_state,
            extra_instructions,
            category_instructions,
            prompt_template=prompt_template,
        )
        result["provider"] = "locate_anything"
        result["model_name"] = active.model or "LocateAnything-3B"
        return result
    if active.provider == "modelscope":
        if (prompt_template or "").strip():
            logger.info(
                "ModelScope LocateAnything only accepts category names; "
                "custom prompt template is ignored."
            )
        return _detect_modelscope(image_path, categories, active)
    return _detect_openai_profile(
        image_path,
        categories,
        active,
        extra_state=extra_state,
        extra_instructions=extra_instructions,
        category_instructions=category_instructions,
        prompt_template=prompt_template,
        provider_name=active.provider,
    )
