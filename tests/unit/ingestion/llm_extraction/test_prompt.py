import pytest

from muon.ingestion.llm_extraction.job import InputItem
from muon.ingestion.llm_extraction.prompt import build_messages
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
