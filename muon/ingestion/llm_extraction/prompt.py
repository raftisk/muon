"""Builds the messages of 1 call from the generic template, the slice and the input.

The system message is the same for every input of a job, so a provider can cache it. The
user message holds the subject and its text, and no instruction.
"""

import hashlib
import json
from collections.abc import Mapping
from itertools import groupby
from pathlib import Path
from typing import Any

from openai.types.chat import ChatCompletionMessageParam

from muon.ingestion.batch import NodeRecord, NodeRef
from muon.ingestion.llm_extraction.job import InputItem, SubjectFact, TextSection
from muon.ontology.model import extract_local_name
from muon.prompts import fill_prompt

EXTRACT_TEMPLATE = Path(__file__).parent / "prompts" / "extract.md"
PROMPT_LABEL_LENGTH = 8
SECTION_PATH_SEPARATOR = " > "
BLOCK_SEPARATOR = "\n\n"
# Its message is part of the prompt hash, so a change to the layout calls every input again.
LAYOUT_SAMPLE = InputItem(
    key="sample",
    owner=NodeRef(class_iri="urn:sample#Planet", id="sample"),
    name="Sample",
    inherited=(
        SubjectFact(property_iri="urn:sample#moonCount", value=2),
        SubjectFact(
            property_iri="urn:sample#orbits",
            target=NodeRecord(class_iri="urn:sample#Star", id="sample-star", name="Sample Star"),
        ),
    ),
    sections=(
        TextSection(path=("Climate",), text="First text."),
        TextSection(path=("Climate",), text="Second text."),
        TextSection(path=("Climate", "Winter"), text="Third text."),
    ),
)


def build_system_message(slice_text: str) -> str:
    return fill_prompt(EXTRACT_TEMPLATE, {"schema_slice": slice_text}).strip()


def build_user_message(item: InputItem) -> str:
    """Return the subject, 1 line per inherited fact and the texts under their headings."""
    head = [f"Subject: {item.name} ({extract_local_name(item.owner.class_iri)})"]
    head += [render_fact(fact) for fact in item.inherited]
    blocks = ["\n".join(head)]
    for path, sections in groupby(item.sections, key=lambda section: section.path):
        texts = BLOCK_SEPARATOR.join(section.text for section in sections)
        blocks.append(f"## {SECTION_PATH_SEPARATOR.join(path)}\n{texts}")
    return BLOCK_SEPARATOR.join(blocks)


def render_fact(fact: SubjectFact) -> str:
    value = fact.value if fact.target is None else fact.target.id
    return f"{extract_local_name(fact.property_iri)}: {value}"


def compute_prompt_hash(slice_text: str, schema: Mapping[str, Any]) -> str:
    """Hash everything the model sees except the input: the system message, the layout of
    the user message and the draft schema."""
    # A list keeps the 3 parts apart, so no 2 different requests share 1 hash input.
    parts = [build_system_message(slice_text), build_user_message(LAYOUT_SAMPLE), schema]
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def build_messages(slice_text: str, item: InputItem) -> list[ChatCompletionMessageParam]:
    return [
        {"role": "system", "content": build_system_message(slice_text)},
        {"role": "user", "content": build_user_message(item)},
    ]
