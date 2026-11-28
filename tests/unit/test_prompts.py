from pathlib import Path

import pytest

from muon.prompts import PromptError, fill_prompt


def test_fill_prompt_replaces_markers_only(tmp_path: Path) -> None:
    path = tmp_path / "p.md"
    path.write_text("A {{one}} and {x: $y} and {{two}}", encoding="utf-8")

    assert fill_prompt(path, {"one": "1", "two": "{{one}}"}) == "A 1 and {x: $y} and {{one}}"


def test_fill_prompt_rejects_a_missing_and_an_extra_value(tmp_path: Path) -> None:
    path = tmp_path / "p.md"
    path.write_text("A {{one}}", encoding="utf-8")

    with pytest.raises(PromptError, match="two"):
        fill_prompt(path, {"one": "1", "two": "2"})
    with pytest.raises(PromptError, match="one"):
        fill_prompt(path, {})
