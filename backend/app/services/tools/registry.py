"""Tool registry.

Tools are declared with a JSON-serialisable parameter schema so the frontend can
render the form generically. A tool is independent from any project: its input
can be a platform artifact or a user-uploaded file.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolSpec:
    name: str
    title: str
    description: str = ""
    category: str = "general"
    icon: str = "wrench"
    params: list[dict[str, Any]] = field(default_factory=list)
    handler: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "category": self.category,
            "icon": self.icon,
            "params": self.params,
        }


_TOOLS: dict[str, ToolSpec] = {}


def tool(
    name: str,
    *,
    title: str,
    description: str = "",
    category: str = "general",
    icon: str = "wrench",
    params: list[dict[str, Any]] | None = None,
):
    def decorator(handler):
        _TOOLS[name] = ToolSpec(
            name=name,
            title=title,
            description=description,
            category=category,
            icon=icon,
            params=params or [],
            handler=handler,
        )
        from ..jobs import register_handler

        register_handler(name, handler)
        return handler

    return decorator


def get_tool(name: str) -> ToolSpec | None:
    load_builtin_tools()
    return _TOOLS.get(name)


def list_tools() -> list[ToolSpec]:
    load_builtin_tools()
    return sorted(_TOOLS.values(), key=lambda item: (item.category, item.name))


_LOADED = False


def load_builtin_tools() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    for module in (
        "model_tools",
        "dataset_tools",
        "media_tools",
        "inference_tools",
        "rknn_tools",
    ):
        try:
            importlib.import_module(f"{__name__.rsplit('.', 1)[0]}.{module}")
        except ImportError as exc:  # optional dependency missing is fine
            if not str(exc).startswith("No module named"):
                raise
