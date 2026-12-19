"""Runs a job: calls the model for the inputs with no answer yet and stores each result.

Map: `prepare_job` resolves a job against the ontology. `run_direct` and `run_batch` call
the model and end each input in `finish_item`. Both collect a pending batch first, and both
rewrite the ledger and the report. `plan_job` hands the stored batches to the planner and
calls no model.
"""

import asyncio
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import openai
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion, ParsedChatCompletion
from pydantic import BaseModel, ValidationError

from muon.config import LLMSettings
from muon.ingestion.changes import RunScope
from muon.ingestion.llm_extraction.draft import (
    PROPOSALS_FIELD,
    STAYS_IN_TEXT_FIELD,
    build_draft_model,
    build_draft_schema,
)
from muon.ingestion.llm_extraction.job import InputItem, Job, check_job, compute_input_hash
from muon.ingestion.llm_extraction.mapper import (
    ExtractionState,
    decide_state,
    format_extracted_by,
    map_draft,
)
from muon.ingestion.llm_extraction.prompt import build_messages
from muon.ingestion.llm_extraction.slice import (
    SchemaSlice,
    SliceSources,
    build_slice,
    render_slice_text,
)
from muon.ingestion.llm_extraction.store import (
    Artifact,
    ArtifactUsage,
    CallMode,
    PendingBatch,
    Prices,
    RunReport,
    build_ledger,
    build_report,
    compute_cost,
    delete_pending,
    read_artifact,
    read_artifacts,
    read_pending,
    read_prices,
    should_skip,
    write_artifact,
    write_ledger,
    write_pending,
    write_report,
)
from muon.ingestion.plan import PlanContext, PlanHeader, plan_run
from muon.ingestion.policy import check_policy
from muon.ingestion.state import EXTRACTION_PREFIX, Contribution, Unit
from muon.llm.batch import (
    DEFAULT_POLL_INTERVAL_SECONDS,
    BatchOutput,
    BatchOutputError,
    BatchStateError,
    build_chat_line,
    fetch_batch_results,
    parse_chat_output,
    submit_batch,
    wait_for_batch,
)

CHARS_PER_TOKEN = 4
PLANNED_STATES = frozenset({ExtractionState.EXTRACTED, ExtractionState.PARTIAL})
EMPTY_DRAFT_REASON = "empty draft: no record, proposal or stays-in-text entry"
NO_OUTPUT_REASON = "batch line: the batch returned no output for it"


class RunError(Exception):
    """A run cannot start. The message names what is wrong."""


class ProgressSink(Protocol):
    def start(self, total: int) -> None: ...

    def advance(self, key: str, state: ExtractionState) -> None: ...


@dataclass(frozen=True)
class PreparedJob:
    """A job resolved against the ontology: everything its calls share."""

    job: Job
    slice_: SchemaSlice
    slice_text: str
    slice_hash: str
    draft_model: type[BaseModel]
    schema: Mapping[str, Any]


@dataclass(frozen=True)
class RunContext:
    client: AsyncOpenAI
    prepared: PreparedJob
    settings: LLMSettings
    folder: Path
    progress: ProgressSink


@dataclass(frozen=True)
class CallFailure:
    """A call with no usable answer. `completion` holds the response when there is one."""

    reason: str
    completion: ChatCompletion | None = None


@dataclass(frozen=True)
class CallRecord:
    """1 call that ended: the input it was built from and how it was made."""

    item: InputItem
    mode: CallMode
    slice_hash: str


@dataclass(frozen=True)
class Estimate:
    items: int
    input_tokens: int
    output_tokens: int
    cost: float | None


def prepare_job(job: Job, sources: SliceSources) -> PreparedJob:
    """Check the job and build its slice, draft model, schema and slice hash."""
    check_job(job, sources.model)
    slice_ = build_slice(job.slice_spec, sources)
    slice_text = render_slice_text(slice_, job.rule_rows, job.stays_in_text_rows)
    draft_model = build_draft_model(slice_, tuple(job.stays_in_text_rows))
    schema = build_draft_schema(draft_model)
    hashed = slice_text + json.dumps(schema, sort_keys=True)
    return PreparedJob(
        job=job,
        slice_=slice_,
        slice_text=slice_text,
        slice_hash=hashlib.sha256(hashed.encode()).hexdigest(),
        draft_model=draft_model,
        schema=schema,
    )


def select_items(
    prepared: PreparedJob, folder: Path, item_keys: Sequence[str]
) -> tuple[InputItem, ...]:
    """Return the inputs to call: those of `item_keys`, or all, minus the skipped ones.

    Raises `RunError` for a key the job does not have.
    """
    items = prepared.job.load_items()
    unknown = sorted(set(item_keys) - {item.key for item in items})
    if unknown:
        raise RunError(f"Job {prepared.job.name!r} has no input with key {', '.join(unknown)}")
    return tuple(
        item
        for item in items
        if (not item_keys or item.key in item_keys)
        and not should_skip(read_artifact(folder, item.key), compute_input_hash(item))
    )


def finish_item(
    context: RunContext,
    call: CallRecord,
    outcome: ParsedChatCompletion[BaseModel] | CallFailure,
) -> Artifact:
    """Map the answer of 1 call, check its batch and write the artifact."""
    prepared = context.prepared
    job = prepared.job
    artifact = Artifact(
        key=call.item.key,
        input_hash=compute_input_hash(call.item),
        slice_hash=call.slice_hash,
        job=job.name,
        prompt_version=job.prompt_version,
        model=context.settings.model,
        mode=call.mode,
        messages=tuple(
            dict(message) for message in build_messages(job, prepared.slice_text, call.item)
        ),
        state=ExtractionState.FAILED,
    )
    if isinstance(outcome, CallFailure):
        artifact = artifact.model_copy(
            update={"failure": outcome.reason, **read_response(outcome.completion)}
        )
    else:
        update = {**read_response(outcome), **read_answer(context, call.item, outcome)}
        artifact = artifact.model_copy(update=update)
    write_artifact(context.folder, artifact)
    context.progress.advance(artifact.key, artifact.state)
    return artifact


def read_response(completion: ChatCompletion | None) -> dict[str, Any]:
    """Return the artifact fields that come from the raw response, if there is one."""
    if completion is None:
        return {}
    response = completion.model_dump(
        mode="json", exclude={"choices": {"__all__": {"message": {"parsed"}}}}
    )
    usage = completion.usage
    if usage is None:
        return {"response": response}
    prompt = usage.prompt_tokens_details
    output = usage.completion_tokens_details
    return {
        "response": response,
        "usage": ArtifactUsage(
            input_tokens=usage.prompt_tokens,
            cached_input_tokens=(prompt.cached_tokens or 0) if prompt else 0,
            output_tokens=usage.completion_tokens,
            reasoning_tokens=(output.reasoning_tokens or 0) if output else 0,
        ),
    }


def read_answer(
    context: RunContext, item: InputItem, completion: ParsedChatCompletion[BaseModel]
) -> dict[str, Any]:
    """Return the artifact fields that come from the answer: draft, records, batch, state."""
    job = context.prepared.job
    message = completion.choices[0].message
    if message.refusal is not None:
        return {"failure": f"refusal: {message.refusal}"}
    draft = message.parsed
    if draft is None:
        return {"failure": EMPTY_DRAFT_REASON}
    extracted_by = format_extracted_by(job.name, job.prompt_version, context.settings.model)
    mapped = map_draft(draft, context.prepared.slice_, job, extracted_by)
    state = decide_state(
        mapped,
        len(getattr(draft, PROPOSALS_FIELD)),
        len(getattr(draft, STAYS_IN_TEXT_FIELD)),
    )
    batch = job.build_batch(item, mapped)
    violations = () if batch is None else check_policy(batch, job.policy)
    return {
        "draft": draft.model_dump(mode="json"),
        "records": mapped.records,
        "notes": mapped.notes,
        "batch": batch,
        "violations": violations,
        "state": ExtractionState.REJECTED if violations else state,
        "failure": EMPTY_DRAFT_REASON if state is ExtractionState.FAILED else None,
    }


async def run_direct(
    context: RunContext,
    items: Sequence[InputItem],
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
) -> RunReport:
    """Call the model once per input, at most `concurrency` at a time."""
    items = await collect_pending(context, items, poll_interval)
    for item in items:
        # A template error raises here, outside the task group that would wrap it.
        build_messages(context.prepared.job, context.prepared.slice_text, item)
    context.progress.start(len(items))
    limit = asyncio.Semaphore(context.settings.concurrency)

    async def call_and_finish(item: InputItem) -> None:
        async with limit:
            outcome = await call_model(context, item)
        call = CallRecord(item, CallMode.DIRECT, context.prepared.slice_hash)
        finish_item(context, call, outcome)

    async with asyncio.TaskGroup() as tasks:
        for item in items:
            tasks.create_task(call_and_finish(item))
    return write_summaries(context)


async def call_model(
    context: RunContext, item: InputItem
) -> ParsedChatCompletion[BaseModel] | CallFailure:
    prepared = context.prepared
    try:
        return await context.client.chat.completions.parse(
            model=context.settings.model,
            messages=build_messages(prepared.job, prepared.slice_text, item),
            response_format=prepared.draft_model,
        )
    except openai.APIError as error:
        return CallFailure(f"api error: {error}")
    except (
        openai.LengthFinishReasonError,
        openai.ContentFilterFinishReasonError,
        ValidationError,
    ) as error:
        return describe_parse_failure(error)


def describe_parse_failure(
    error: openai.LengthFinishReasonError | openai.ContentFilterFinishReasonError | ValidationError,
) -> CallFailure:
    if isinstance(error, openai.LengthFinishReasonError):
        return CallFailure(f"length: {error}", error.completion)
    if isinstance(error, openai.ContentFilterFinishReasonError):
        return CallFailure(f"content filter: {error}")
    return CallFailure(f"invalid draft: {error}")


def estimate_run(
    prepared: PreparedJob,
    items: Sequence[InputItem],
    artifacts: Sequence[Artifact],
    prices: Prices | None,
) -> Estimate:
    """Estimate a Batch API run from the request text and the stored answers of the job."""
    schema_length = len(json.dumps(prepared.schema))
    characters = sum(
        schema_length
        + sum(
            len(str(message.get("content", "")))
            for message in build_messages(prepared.job, prepared.slice_text, item)
        )
        for item in items
    )
    measured = [
        artifact.usage.output_tokens for artifact in artifacts if artifact.usage.output_tokens
    ]
    per_item = sum(measured) / len(measured) if measured else prepared.job.expected_output_tokens
    usage = ArtifactUsage(
        input_tokens=math.ceil(characters / CHARS_PER_TOKEN),
        output_tokens=math.ceil(per_item * len(items)),
    )
    cost = None if prices is None else compute_cost(usage, prices, CallMode.BATCH)
    return Estimate(
        items=len(items),
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cost=cost,
    )


def format_estimate(estimate: Estimate) -> str:
    cost = "no price set" if estimate.cost is None else f"cost about {estimate.cost:.4f}"
    return (
        f"{estimate.items} inputs, about {estimate.input_tokens} input and "
        f"{estimate.output_tokens} output tokens, {cost}"
    )


async def run_batch(
    context: RunContext,
    items: Sequence[InputItem],
    confirm: Callable[[str], bool],
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
) -> RunReport:
    """Submit the inputs as 1 batch after `confirm` accepts the estimate, and collect it."""
    items = await collect_pending(context, items, poll_interval)
    if not items:
        return write_summaries(context)
    estimate = estimate_run(
        context.prepared, items, read_artifacts(context.folder), read_prices(context.settings)
    )
    if not confirm(format_estimate(estimate)):
        return write_summaries(context)
    pending = await submit_items(context, items)
    await collect_batch(context, pending, poll_interval)
    return write_summaries(context)


async def submit_items(context: RunContext, items: Sequence[InputItem]) -> PendingBatch:
    prepared = context.prepared
    lines = [
        build_chat_line(
            item.key,
            {
                "model": context.settings.model,
                "messages": build_messages(prepared.job, prepared.slice_text, item),
            },
            prepared.draft_model,
        )
        for item in items
    ]
    batch = await submit_batch(context.client, lines)
    pending = PendingBatch(batch_id=batch.id, slice_hash=prepared.slice_hash, inputs=tuple(items))
    write_pending(context.folder, pending)
    return pending


async def collect_pending(
    context: RunContext, items: Sequence[InputItem], poll_interval: float
) -> tuple[InputItem, ...]:
    """Collect a batch an earlier run left, and return the inputs it did not answer.

    An input the batch just failed waits for the next run.
    """
    pending = read_pending(context.folder)
    if pending is None:
        return tuple(items)
    await collect_batch(context, pending, poll_interval)
    collected = {item.key: compute_input_hash(item) for item in pending.inputs}
    return tuple(item for item in items if collected.get(item.key) != compute_input_hash(item))


async def collect_batch(context: RunContext, pending: PendingBatch, poll_interval: float) -> None:
    """Wait for the batch, store 1 artifact per input and delete the pending file."""
    context.progress.start(len(pending.inputs))
    batch = await wait_for_batch(context.client, pending.batch_id, poll_interval)
    try:
        outputs = {
            output.custom_id: output for output in await fetch_batch_results(context.client, batch)
        }
        missing_reason = NO_OUTPUT_REASON
    except BatchStateError as error:
        outputs = {}
        missing_reason = f"batch: {error}"
    for item in pending.inputs:
        output = outputs.get(item.key)
        outcome = (
            CallFailure(missing_reason) if output is None else read_batch_output(context, output)
        )
        finish_item(context, CallRecord(item, CallMode.BATCH, pending.slice_hash), outcome)
    delete_pending(context.folder)


def read_batch_output(
    context: RunContext, output: BatchOutput
) -> ParsedChatCompletion[BaseModel] | CallFailure:
    try:
        return parse_chat_output(output, context.prepared.draft_model)
    except BatchOutputError as error:
        return CallFailure(f"api error: {error}")
    except (
        openai.LengthFinishReasonError,
        openai.ContentFilterFinishReasonError,
        ValidationError,
    ) as error:
        return describe_parse_failure(error)


def write_summaries(context: RunContext) -> RunReport:
    """Rewrite the ledger and the report from the artifacts of the folder."""
    artifacts = read_artifacts(context.folder)
    write_ledger(context.folder, build_ledger(context.prepared.job.load_items(), artifacts))
    report = build_report(artifacts, context.prepared.slice_hash, read_prices(context.settings))
    write_report(context.folder, report)
    return report


async def plan_job(
    prepared: PreparedJob, folder: Path, plan_context: PlanContext, item_keys: Sequence[str]
) -> tuple[PlanHeader | None, tuple[str, ...]]:
    """Plan the stored batches, 1 unit per artifact in key order.

    A finished artifact replaces what the job wrote for its key before, also when it gives
    no batch. Returns the plan, or `None` when no artifact is finished, and the keys of
    `item_keys` with no artifact.
    """
    job = prepared.job
    artifacts = read_artifacts(folder)
    missing = tuple(sorted(set(item_keys) - {artifact.key for artifact in artifacts}))
    finished = [
        artifact
        for artifact in artifacts
        if artifact.state in PLANNED_STATES and (not item_keys or artifact.key in item_keys)
    ]
    if not finished:
        return None, missing
    producer = f"{EXTRACTION_PREFIX}{job.name}"
    contributions = [
        Contribution(Unit(producer, artifact.key), (artifact.batch,), job.policy)
        for artifact in finished
        if artifact.batch is not None
    ]
    scope = RunScope(producer, frozenset(artifact.key for artifact in finished))
    return await plan_run(plan_context, contributions, scope), missing
