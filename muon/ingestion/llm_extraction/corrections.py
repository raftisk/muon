"""Hand-written records of an entry, added to its stored answers when they are planned.

A record has the fields the model fills in, and goes through the same form, mapper and
shape check as a model answer. The stored answers do not change. To replace a record, reject
its id and write the right one here.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import get_args, get_origin

from pydantic import BaseModel, ValidationError

from muon.ingestion.batch import GraphBatch
from muon.ingestion.llm_extraction.draft import QUOTE_FIELD, RECORD_DESCRIPTION_FIELD
from muon.ingestion.llm_extraction.job import InputItem
from muon.ingestion.llm_extraction.mapper import MapTools, format_extracted_by, map_draft
from muon.ingestion.llm_extraction.run import PreparedJob
from muon.ingestion.policy import check_policy
from muon.plugins import CorrectedRecord

MANUAL_AUTHOR = "manual"
REQUIRED_FIELDS = frozenset({QUOTE_FIELD, RECORD_DESCRIPTION_FIELD})


class CorrectionError(Exception):
    """A hand-written record that the job cannot store."""


def map_corrections(
    prepared: PreparedJob, corrected: Sequence[CorrectedRecord]
) -> Mapping[str, GraphBatch]:
    """Return 1 batch per input key that has hand-written records.

    Every key is an input of the job. Raises `CorrectionError` for a record that does not
    fit the form, and for a record or link that the mapper leaves out.
    """
    by_key: dict[str, list[CorrectedRecord]] = defaultdict(list)
    for record in corrected:
        by_key[record.key].append(record)
    items = {item.key: item for item in prepared.job.load_items()}
    return {key: map_key(prepared, items[key], records) for key, records in by_key.items()}


def map_key(
    prepared: PreparedJob, item: InputItem, corrected: Sequence[CorrectedRecord]
) -> GraphBatch:
    job = prepared.job
    extracted_by = format_extracted_by(job.name, prepared.prompt_label, MANUAL_AUTHOR)
    tools = MapTools(prepared.slice_, job, prepared.checker, extracted_by, prepared.versions)
    mapped = map_draft(build_draft(prepared, item.key, corrected), item, tools)
    problems = [f"{note.field} {note.value}: {note.cause}" for note in mapped.notes]
    batch = job.build_batch(item, mapped)
    if batch is not None:
        problems.extend(violation.message for violation in check_policy(batch, job.policy))
    if problems or batch is None:
        raise CorrectionError(f"corrected records of {item.key}: {'; '.join(problems)}")
    return batch


def build_draft(prepared: PreparedJob, key: str, corrected: Sequence[CorrectedRecord]) -> BaseModel:
    """Return the records as the answer of a model."""
    draft: dict[str, list[object]] = {name: [] for name in prepared.draft_model.model_fields}
    classes = {class_term.name for class_term in prepared.slice_.classes}
    for record in corrected:
        if record.class_name not in classes:
            raise CorrectionError(f"corrected record of {key}: unknown class {record.class_name}")
        empty = list_empty_fields(prepared.draft_model, record.class_name)
        draft[record.class_name].append({**empty, **record.fields})
    try:
        return prepared.draft_model.model_validate(draft)
    except ValidationError as error:
        raise CorrectionError(f"corrected records of {key}: {error}") from error


def list_empty_fields(draft_model: type[BaseModel], class_name: str) -> Mapping[str, object]:
    """Return the empty value per field of the class. The quote and the description have
    none, so that a record without them does not fit the form."""
    (record_model,) = get_args(draft_model.model_fields[class_name].annotation)
    return {
        name: [] if get_origin(field.annotation) is list else None
        for name, field in record_model.model_fields.items()
        if name not in REQUIRED_FIELDS
    }
