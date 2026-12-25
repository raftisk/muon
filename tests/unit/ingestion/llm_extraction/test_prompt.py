from pathlib import Path

import pytest

from muon.ingestion.batch import NodeRecord, NodeRef
from muon.ingestion.llm_extraction import prompt
from muon.ingestion.llm_extraction.job import InputItem, SubjectFact, TextSection
from muon.ingestion.llm_extraction.prompt import (
    build_messages,
    build_user_message,
    compute_prompt_hash,
)
from tests.unit.ingestion.llm_extraction.feebas_job import PKMN, RESIDUE_TEXT, FeebasJob

SLICE_TEXT = "## Evolution\n\nThe slice text."
SCHEMA = {"type": "object"}
STATIC = InputItem(
    key="static",
    owner=NodeRef(class_iri=PKMN + "Ability", id="static"),
    name="Static",
    inherited=(
        SubjectFact(
            property_iri=PKMN + "introducedIn",
            target=NodeRecord(
                class_iri=PKMN + "Generation", id="generation-iii", name="Generation III"
            ),
        ),
    ),
    sections=(
        TextSection(path=("Effect", "In battle"), text="Contact may paralyze."),
        TextSection(path=("Effect", "In battle"), text="It has no other effect."),
        TextSection(path=("Effect", "In battle", "Generation III"), text="The chance is 1/3."),
    ),
)
STATIC_MESSAGE = """\
Subject: Static (Ability)
introducedIn: generation-iii

## Effect > In battle
Contact may paralyze.

It has no other effect.

## Effect > In battle > Generation III
The chance is 1/3."""


def test_the_messages_hold_the_slice_and_the_input() -> None:
    system, user = build_messages(SLICE_TEXT, FeebasJob().items[0])

    assert system["role"] == "system"
    assert SLICE_TEXT in str(system["content"])
    assert "{{" not in str(system["content"])
    assert user["role"] == "user"
    assert RESIDUE_TEXT in str(user["content"])


def test_the_user_message_holds_the_facts_and_1_heading_per_run_of_sections() -> None:
    assert build_user_message(STATIC) == STATIC_MESSAGE


def test_a_value_shows_as_it_is() -> None:
    item = STATIC.model_copy(
        update={"inherited": (SubjectFact(property_iri=PKMN + "probability", value=30),)}
    )

    assert "\nprobability: 30\n" in build_user_message(item)


def test_the_prompt_hash_is_the_same_on_a_repeat() -> None:
    assert compute_prompt_hash(SLICE_TEXT, SCHEMA) == compute_prompt_hash(SLICE_TEXT, SCHEMA)


def test_an_edited_template_changes_the_prompt_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = compute_prompt_hash(SLICE_TEXT, SCHEMA)
    edited = tmp_path / "extract.md"
    edited.write_text(prompt.EXTRACT_TEMPLATE.read_text("utf-8") + "\nOne more line.", "utf-8")

    monkeypatch.setattr(prompt, "EXTRACT_TEMPLATE", edited)

    assert compute_prompt_hash(SLICE_TEXT, SCHEMA) != first


def test_a_changed_layout_changes_the_prompt_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    first = compute_prompt_hash(SLICE_TEXT, SCHEMA)

    monkeypatch.setattr(prompt, "SECTION_PATH_SEPARATOR", " / ")

    assert compute_prompt_hash(SLICE_TEXT, SCHEMA) != first


@pytest.mark.parametrize(
    ("slice_text", "schema"), [(SLICE_TEXT + " More.", SCHEMA), (SLICE_TEXT, {"type": "array"})]
)
def test_the_slice_and_the_schema_change_the_prompt_hash(
    slice_text: str, schema: dict[str, str]
) -> None:
    assert compute_prompt_hash(slice_text, schema) != compute_prompt_hash(SLICE_TEXT, SCHEMA)
