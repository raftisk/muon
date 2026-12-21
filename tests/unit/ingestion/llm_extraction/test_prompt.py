from pathlib import Path

import pytest

from muon.ingestion.llm_extraction import prompt
from muon.ingestion.llm_extraction.job import InputItem
from muon.ingestion.llm_extraction.prompt import build_messages, compute_prompt_hash
from muon.prompts import PromptError
from tests.unit.ingestion.llm_extraction.feebas_job import RESIDUE_TEXT, FeebasJob

SLICE_TEXT = "## Evolution\n\nThe slice text."


def test_the_messages_hold_the_slice_the_instructions_and_the_input() -> None:
    job = FeebasJob()

    system, user = build_messages(job, SLICE_TEXT, job.items[0])

    assert system["role"] == "system"
    assert SLICE_TEXT in str(system["content"])
    assert "1 Evolution record per method" in str(system["content"])
    assert "{{" not in str(system["content"])
    assert user["role"] == "user"
    assert RESIDUE_TEXT in str(user["content"])


def test_a_field_with_no_marker_is_an_error() -> None:
    job = FeebasJob()
    first = job.items[0]
    extra = InputItem(key=first.key, owner=first.owner, fields={**first.fields, "extra": "x"})

    with pytest.raises(PromptError, match="extra"):
        build_messages(job, SLICE_TEXT, extra)


SCHEMA = {"type": "object"}


def build_editable_job(folder: Path) -> FeebasJob:
    source = FeebasJob()
    job = FeebasJob()
    job.instructions_path = folder / "instructions.md"
    job.item_template_path = folder / "item.md"
    job.instructions_path.write_text(source.instructions_path.read_text("utf-8"), "utf-8")
    job.item_template_path.write_text(source.item_template_path.read_text("utf-8"), "utf-8")
    return job


def test_the_prompt_hash_is_the_same_on_a_repeat(tmp_path: Path) -> None:
    job = build_editable_job(tmp_path)

    first = compute_prompt_hash(job, SLICE_TEXT, SCHEMA)

    assert compute_prompt_hash(job, SLICE_TEXT, SCHEMA) == first


@pytest.mark.parametrize("edited", ["instructions", "item template"])
def test_an_edited_job_template_changes_the_prompt_hash(tmp_path: Path, edited: str) -> None:
    job = build_editable_job(tmp_path)
    first = compute_prompt_hash(job, SLICE_TEXT, SCHEMA)
    path = job.instructions_path if edited == "instructions" else job.item_template_path

    path.write_text(path.read_text("utf-8") + "\nOne more line.", "utf-8")

    assert compute_prompt_hash(job, SLICE_TEXT, SCHEMA) != first


def test_an_edited_generic_template_changes_the_prompt_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = build_editable_job(tmp_path)
    first = compute_prompt_hash(job, SLICE_TEXT, SCHEMA)
    edited = tmp_path / "extract.md"
    edited.write_text(prompt.EXTRACT_TEMPLATE.read_text("utf-8") + "\nOne more line.", "utf-8")

    monkeypatch.setattr(prompt, "EXTRACT_TEMPLATE", edited)

    assert compute_prompt_hash(job, SLICE_TEXT, SCHEMA) != first


@pytest.mark.parametrize(
    ("slice_text", "schema"), [(SLICE_TEXT + " More.", SCHEMA), (SLICE_TEXT, {"type": "array"})]
)
def test_the_slice_and_the_schema_change_the_prompt_hash(
    tmp_path: Path, slice_text: str, schema: dict[str, str]
) -> None:
    job = build_editable_job(tmp_path)

    first = compute_prompt_hash(job, SLICE_TEXT, SCHEMA)

    assert compute_prompt_hash(job, slice_text, schema) != first
