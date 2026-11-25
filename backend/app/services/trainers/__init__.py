"""Trainer backend registry (plugin style)."""

from __future__ import annotations

import importlib
from typing import Any

from .base import TrainContext, TrainerBackend

__all__ = [
    "TrainContext",
    "TrainerBackend",
    "get_backend",
    "list_frameworks",
    "register",
]

_BACKENDS: dict[str, TrainerBackend] = {}


def register(backend: TrainerBackend) -> TrainerBackend:
    _BACKENDS[backend.name] = backend
    return backend


def _load(name: str) -> None:
    if name in _BACKENDS:
        return
    if name == "dfine":
        importlib.import_module(f"{__name__}.dfine_trainer")


def get_backend(name: str) -> TrainerBackend | None:
    key = (name or "ultralytics").strip().lower()
    _load(key)
    return _BACKENDS.get(key)


def list_frameworks() -> list[dict[str, Any]]:
    _load("dfine")
    items = [
        {
            "name": "ultralytics",
            "label": "Ultralytics YOLO",
            "supportsResume": True,
            "supportsClassify": True,
        }
    ]
    for backend in sorted(_BACKENDS.values(), key=lambda item: item.name):
        items.append(
            {
                "name": backend.name,
                "label": backend.label,
                "supportsResume": backend.supports_resume,
                "supportsClassify": False,
            }
        )
    return items
