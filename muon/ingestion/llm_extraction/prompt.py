"""Builds the messages of 1 call from the generic template, the job templates and the input.

The system message is the same for every input of a job, so a provider can cache it.
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from openai.types.chat import ChatCompletionMessageParam

from muon.ingestion.llm_extraction.job import InputItem, Job
from muon.prompts import fill_prompt

EXTRACT_TEMPLATE = Path(__file__).parent / "prompts" / "extract.md"
PROMPT_LABEL_LENGTH = 8


def build_system_message(job: Job, slice_text: str) -> str:
    instructions = job.instructions_path.read_text(encoding="utf-8")
    return fill_prompt(
        EXTRACT_TEMPLATE, {"schema_slice": slice_text, "job_instructions": instructions.strip()}
    )


def build_user_message(job: Job, item: InputItem) -> str:
    return fill_prompt(job.item_template_path, item.fields)


def compute_prompt_hash(job: Job, slice_text: str, schema: Mapping[str, Any]) -> str:
    """Hash everything the model sees except the input: the system message, the item
    template and the draft schema."""
    # A list keeps the 3 parts apart, so no 2 different requests share 1 hash input.
    parts = [
        build_system_message(job, slice_text),
        job.item_template_path.read_text(encoding="utf-8"),
        schema,
    ]
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def build_messages(job: Job, slice_text: str, item: InputItem) -> list[ChatCompletionMessageParam]:
    return [
        {"role": "system", "content": build_system_message(job, slice_text)},
        {"role": "user", "content": build_user_message(job, item)},
    ]
