"""Builds the messages of 1 call from the generic template, the job templates and the input.

The system message is the same for every input of a job, so a provider can cache it.
"""

from pathlib import Path

from openai.types.chat import ChatCompletionMessageParam

from muon.ingestion.llm_extraction.job import InputItem, Job
from muon.prompts import fill_prompt

EXTRACT_TEMPLATE = Path(__file__).parent / "prompts" / "extract.md"


def build_system_message(job: Job, slice_text: str) -> str:
    instructions = job.instructions_path.read_text(encoding="utf-8")
    return fill_prompt(
        EXTRACT_TEMPLATE, {"schema_slice": slice_text, "job_instructions": instructions.strip()}
    )


def build_user_message(job: Job, item: InputItem) -> str:
    return fill_prompt(job.item_template_path, item.fields)


def build_messages(job: Job, slice_text: str, item: InputItem) -> list[ChatCompletionMessageParam]:
    return [
        {"role": "system", "content": build_system_message(job, slice_text)},
        {"role": "user", "content": build_user_message(job, item)},
    ]
