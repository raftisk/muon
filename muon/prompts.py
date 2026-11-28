"""Fills `{{marker}}` prompt templates."""

import re
from collections.abc import Mapping
from pathlib import Path

MARKER_PATTERN = re.compile(r"\{\{(\w+)\}\}")


class PromptError(Exception):
    """A prompt file whose markers and values do not match."""


def fill_prompt(path: Path, values: Mapping[str, str]) -> str:
    """Replace each `{{marker}}` of the file with its value.

    Only markers are replaced, so the braces and `$` of Cypher examples stay as written.
    Raises `PromptError` when a marker has no value or a value has no marker.
    """
    text = path.read_text(encoding="utf-8")
    markers = set(MARKER_PATTERN.findall(text))
    missing = sorted(markers - values.keys())
    unused = sorted(values.keys() - markers)
    if missing or unused:
        raise PromptError(
            f"Prompt {path.name}: markers without a value {missing}, "
            f"values without a marker {unused}"
        )
    return MARKER_PATTERN.sub(lambda match: values[match.group(1)], text)
