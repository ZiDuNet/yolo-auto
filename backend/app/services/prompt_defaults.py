"""Effective default detection prompts, shown in the UI so they can be edited."""

from __future__ import annotations

from .openai_compat import default_prompt_template

LOCAL_LOCATE_TEMPLATE = (
    "Locate all the instances that matches the following description: {categories}."
)

JEV_QUESTIONS_TEMPLATE = (
    "Is at least one {categories} visible in `image`?\n\n"
    "the most prominent {categories} in `image`\n\n"
    "How many instances of {categories} are visible in `image`?"
)


def get_default_prompts() -> dict[str, str]:
    """Return the prompt currently used by each UI model tab."""
    return {
        "jev": JEV_QUESTIONS_TEMPLATE,
        "vlm": default_prompt_template(),
        "locate": LOCAL_LOCATE_TEMPLATE,
        "modelscope": LOCAL_LOCATE_TEMPLATE,
        "sam3": "{categories}",
    }
