"""Persisted model-provider profiles and runtime activation."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from ..core.config import settings
from ..core.database import SessionLocal
from ..models.provider import ProviderConfig

logger = logging.getLogger(__name__)

JEV_PROVIDERS = ("typesafe", "openrouter")
PROVIDER_IDS = (*JEV_PROVIDERS, "openai_compat", "locate_anything", "modelscope")
PROVIDER_MODES = ("off", "api", "local")
PROVIDER_LABELS = {
    "typesafe": "Jev · TypeSafe",
    "openrouter": "Jev · OpenRouter",
    "openai_compat": "VLM · OpenAI Compatible",
    "locate_anything": "LocateAnything",
    "modelscope": "LocateAnything · 魔搭",
}

_lock = threading.RLock()


@dataclass(frozen=True)
class ProviderProfile:
    provider: str
    base_url: str
    api_key: str
    model: str
    mode: str = "api"
    is_active: bool = False

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    @property
    def supports_local(self) -> bool:
        return self.provider != "modelscope"

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def remote(self) -> bool:
        return self.mode == "api"

    @property
    def configured(self) -> bool:
        if not self.enabled:
            return False
        if self.provider == "modelscope":
            return bool(self.base_url and self.api_key and self.model)
        if self.mode == "local":
            if self.provider == "locate_anything":
                return bool(self.model)
            return bool(self.base_url and self.model)
        if self.provider in JEV_PROVIDERS:
            return bool(self.base_url and self.api_key and self.model)
        return bool(self.base_url and self.model)

    @property
    def supports_model_list(self) -> bool:
        if self.mode == "off" or self.provider in JEV_PROVIDERS or self.provider == "modelscope":
            return False
        if self.provider == "openai_compat":
            return bool(self.base_url)
        return self.mode == "api" and bool(self.base_url)

    def public(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "label": PROVIDER_LABELS.get(self.provider, self.provider),
            "baseUrl": self.base_url,
            "model": self.model,
            "hasApiKey": self.has_api_key,
            "active": self.is_active,
            "enabled": self.enabled,
            "supportsLocal": self.supports_local,
            "supportsModelList": self.supports_model_list,
            "configured": self.configured,
            "mode": self.mode,
        }


def _env_profile(provider: str) -> ProviderProfile:
    if provider == "openrouter":
        return ProviderProfile(
            provider=provider,
            base_url="https://openrouter.ai",
            api_key=settings.openrouter_api_key.strip(),
            model=(
                settings.openrouter_jev_model.strip()
                or settings.jev_model.strip()
                or "~typesafe/jev-latest"
            ),
            mode="api",
        )
    if provider == "openai_compat":
        compat_base = settings.openai_compat_base_url.strip().rstrip("/")
        compat_model = settings.openai_compat_model.strip()
        return ProviderProfile(
            provider=provider,
            base_url=compat_base,
            api_key=settings.openai_compat_api_key.strip(),
            model=compat_model,
            mode="api" if compat_base and compat_model else "off",
        )
    if provider == "locate_anything":
        locate_base = settings.locate_anything_base_url.strip().rstrip("/")
        return ProviderProfile(
            provider=provider,
            base_url=locate_base,
            api_key=settings.locate_anything_api_key.strip(),
            model=(
                settings.locate_anything_model.strip()
                or settings.model_id.strip()
                or "nvidia/LocateAnything-3B"
            ),
            mode="api" if locate_base else "local",
        )
    if provider == "modelscope":
        from .modelscope_locate import DEFAULT_BASE_URL, DEFAULT_MODEL

        return ProviderProfile(
            provider=provider,
            base_url=settings.modelscope_base_url.strip().rstrip("/") or DEFAULT_BASE_URL,
            api_key=settings.modelscope_token.strip(),
            model=settings.modelscope_model.strip() or DEFAULT_MODEL,
            mode="api" if settings.modelscope_token.strip() else "off",
        )
    return ProviderProfile(
        provider="typesafe",
        base_url="https://jevmodel.org",
        api_key=settings.typesafe_api_key.strip(),
        model=(settings.typesafe_jev_model.strip() or settings.jev_model.strip() or "jev-1.14.0"),
        mode="api",
    )


def _load_rows() -> dict[str, ProviderProfile]:
    db = SessionLocal()
    try:
        rows = db.query(ProviderConfig).all()
        return {
            row.provider: ProviderProfile(
                provider=row.provider,
                base_url=row.base_url or "",
                api_key=row.api_key or "",
                model=row.model or "",
                mode=(
                    getattr(row, "mode", "")
                    or (
                        "local" if row.provider == "locate_anything" and not row.base_url else "api"
                    )
                ),
                is_active=bool(row.is_active),
            )
            for row in rows
        }
    except SQLAlchemyError as exc:
        # The table is created by Alembic at startup. Falling back to env makes
        # imports and early unit tests safe before migrations have run.
        logger.debug("Provider settings unavailable, using environment: %s", exc)
        return {}
    finally:
        db.close()


def list_profiles() -> list[ProviderProfile]:
    """Return every provider profile, filling unsaved providers from env."""
    with _lock:
        saved = _load_rows()

    base_profiles = {}
    for provider in PROVIDER_IDS:
        profile = saved.get(provider) or _env_profile(provider)
        if provider == "modelscope" and provider not in saved and not profile.api_key:
            legacy = saved.get("locate_anything")
            if (
                legacy
                and "modelscope.net" in legacy.base_url.lower()
                and legacy.api_key.startswith("ms-")
            ):
                from .modelscope_locate import DEFAULT_MODEL

                profile = ProviderProfile(
                    provider=provider,
                    base_url=legacy.base_url,
                    api_key=legacy.api_key,
                    model=DEFAULT_MODEL,
                    mode="api",
                )
        base_profiles[provider] = profile
    active_id = next(
        (
            provider
            for provider, profile in base_profiles.items()
            if profile.is_active and profile.enabled
        ),
        "",
    )
    if not active_id:
        enabled = [profile for profile in base_profiles.values() if profile.enabled]
        configured = [profile for profile in enabled if profile.configured]
        candidates = configured or enabled
        active_id = candidates[0].provider if candidates else ""

    profiles: list[ProviderProfile] = []
    for provider in PROVIDER_IDS:
        profile = base_profiles[provider]
        profiles.append(
            ProviderProfile(
                provider=profile.provider,
                base_url=profile.base_url,
                api_key=profile.api_key,
                model=profile.model,
                mode=profile.mode,
                is_active=provider == active_id,
            )
        )
    return profiles


def get_profile(provider: str) -> ProviderProfile:
    for profile in list_profiles():
        if profile.provider == provider:
            return profile
    raise ValueError(f"Unsupported provider: {provider}")


def get_active_config() -> ProviderProfile:
    profiles = list_profiles()
    return next((profile for profile in profiles if profile.is_active), profiles[0])


def get_default_jev_config() -> ProviderProfile:
    profiles = [
        profile
        for profile in (get_profile(provider) for provider in JEV_PROVIDERS)
        if profile.enabled
    ]
    if not profiles:
        raise ValueError("Jev 接入已关闭")
    active = next((profile for profile in profiles if profile.is_active), None)
    if active and active.configured:
        return active
    return next((profile for profile in profiles if profile.configured), profiles[0])


def save_profile(
    provider: str,
    *,
    base_url: str,
    model: str,
    mode: str = "api",
    api_key: str | None = None,
) -> ProviderProfile:
    """Upsert a provider profile with an explicit off/api/local mode.

    ``api_key=None`` preserves an existing key. An explicit empty string clears
    it. This lets the settings UI keep a password field blank while preserving
    a previously saved secret.
    """
    if provider not in PROVIDER_IDS:
        raise ValueError(f"Unsupported provider: {provider}")
    if mode not in PROVIDER_MODES:
        raise ValueError(f"Unsupported provider mode: {mode}")

    clean_model = model.strip()
    clean_base = base_url.strip().rstrip("/")
    if provider == "modelscope" and mode == "local":
        raise ValueError("魔搭通道只支持 API 模式")
    if mode != "off" and not clean_model:
        raise ValueError("Model is required")
    if mode == "api" and not clean_base:
        raise ValueError("Base URL is required for API mode")
    if mode == "local" and provider == "locate_anything":
        clean_base = ""
    if mode == "local" and provider != "locate_anything" and not clean_base:
        raise ValueError("Base URL is required for local deployment mode")

    current = get_profile(provider)
    resolved_key = current.api_key if api_key is None else api_key.strip()
    if provider == "modelscope" and mode == "api" and not resolved_key:
        raise ValueError("ModelScope 访问令牌是必填项")

    db = SessionLocal()
    try:
        if mode != "off":
            db.query(ProviderConfig).update({ProviderConfig.is_active: False})
        row = db.get(ProviderConfig, provider)
        if row is None:
            row = ProviderConfig(provider=provider)
            db.add(row)
        row.base_url = clean_base
        row.model = clean_model
        row.api_key = resolved_key
        row.mode = mode
        row.is_active = mode != "off"
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    apply_active_to_settings()
    return get_profile(provider)


def apply_profile_to_settings(profile: ProviderProfile) -> None:
    """Mirror a specific Jev profile into the legacy transport settings."""
    from .jev_service import normalize_base_url

    transport_key = profile.api_key or ("local" if profile.mode == "local" else "")
    transport_base = normalize_base_url(profile.provider, profile.base_url)
    with _lock:
        if profile.provider == "typesafe":
            settings.jev_provider = "typesafe"
            settings.typesafe_api_key = transport_key
            settings.typesafe_jev_model = profile.model
            settings.jev_base_url = transport_base
            settings.jev_model = ""
        elif profile.provider == "openrouter":
            settings.jev_provider = "openrouter"
            settings.openrouter_api_key = transport_key
            settings.openrouter_jev_model = profile.model
            settings.jev_base_url = transport_base
            settings.jev_model = ""


def apply_active_to_settings() -> ProviderProfile:
    """Mirror the active legacy Jev profile into pydantic settings.

    The pre-existing Jev transport reads credentials from ``settings``. Keeping
    those fields synchronized preserves that code path while the new UI owns
    persistence. Generic OpenAI-compatible VLM calls read the profile directly.
    """
    active = get_active_config()
    if active.provider in JEV_PROVIDERS:
        apply_profile_to_settings(active)
    return active


def public_state() -> dict[str, Any]:
    profiles = list_profiles()
    active = next((profile for profile in profiles if profile.is_active), None)
    if active is None:
        return {
            "activeProvider": "",
            "activeLabel": "未启用",
            "configured": False,
            "baseUrl": "",
            "model": "",
            "mode": "off",
            "profiles": [profile.public() for profile in profiles],
        }
    return {
        "activeProvider": active.provider,
        "activeLabel": PROVIDER_LABELS.get(active.provider, active.provider),
        "configured": active.configured,
        "baseUrl": active.base_url,
        "model": active.model,
        "mode": active.mode,
        "profiles": [profile.public() for profile in profiles],
    }
