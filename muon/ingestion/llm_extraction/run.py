"""Runs a job: calls the model for the inputs with no answer yet and stores each result.

Map: `prepare_job` resolves a job against the ontology. `run_direct` and `run_batch` call
the model and end each input in `finish_item`. Both collect a pending batch first, and both
end in `finish_run`, which scores the folder against the gold set and writes the run report.
`plan_job` hands the stored batches to the planner and calls no model.
"""

import asyncio
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, cast

import openai
from openai import AsyncOpenAI
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessageParam,
    ParsedChatCompletion,
)
from openai.types.chat.completion_create_params import CompletionCreateParamsNonStreaming
from pydantic import BaseModel, ValidationError

from muon.config import ExtractionSettings
from muon.ingestion.changes import RunScope
from muon.ingestion.llm_extraction.draft import (
    PROPOSALS_FIELD,
    build_draft_model,
    build_draft_schema,
)
from muon.ingestion.llm_extraction.gold import GoldScore, GoldSet, score_gold
from muon.ingestion.llm_extraction.job import InputItem, Job, check_job, compute_input_hash
from muon.ingestion.llm_extraction.mapper import (
    RECORD_STATES,
    REPLACING_STATES,
    ExtractionState,
    MapTools,
    ShapeChecker,
    build_shape_checker,
    decide_state,
    format_extracted_by,
    map_draft,
)
from muon.ingestion.llm_extraction.prompt import (
    PROMPT_LABEL_LENGTH,
    build_messages,
    compute_prompt_hash,
)
from muon.ingestion.llm_extraction.report import (
    HOST_KEY,
    EvaluationInput,
    FolderCounts,
    RunReportInput,
    RunSummary,
    summarize_run,
    write_evaluation,
    write_run_report,
)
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
    delete_pending,
    read_artifact,
    read_artifacts,
    read_pending,
    should_skip,
    write_artifact,
    write_pending,
)
from muon.ingestion.plan import PlanContext, PlanHeader, plan_run
from muon.ingestion.policy import check_policy
from muon.ingestion.state import EXTRACTION_PREFIX, Contribution, Unit
from muon.llm.batch import (
    DEFAULT_POLL_INTERVAL_SECONDS,
    BatchOutput,
    BatchOutputError,
    BatchStateError,
    build_chat_request,
    parse_chat_output,
    read_batch_results,
    submit_batch,
    wait_for_batch,
)
from muon.llm.cost import read_charged_cost, share_batch_cost
from muon.plugins import UniverseManifest

CHARS_PER_TOKEN = 4
NO_DRAFT_REASON = "no draft: the response holds no parsed answer"
NO_OUTPUT_REASON = "batch request: the batch returned no output for it"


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
    prompt_hash: str
    draft_model: type[BaseModel]
    schema: Mapping[str, Any]
    checker: ShapeChecker

    @property
    def prompt_label(self) -> str:
        return self.prompt_hash[:PROMPT_LABEL_LENGTH]


@dataclass(frozen=True)
class RunContext:
    """What 1 run shares. `started_at` is in UTC and names the run report."""

    client: AsyncOpenAI
    prepared: PreparedJob
    settings: ExtractionSettings
    folder: Path
    progress: ProgressSink
    started_at: datetime
    gold: GoldSet | None = None


@dataclass(frozen=True)
class RunOutcome:
    """The items a run finished and its report, or no report when it finished none.

    `score` and `evaluation_path` are set when the job has a gold set.
    """

    summary: RunSummary
    report_path: Path | None
    score: GoldScore | None = None
    evaluation_path: Path | None = None


@dataclass(frozen=True)
class CallFailure:
    """A call with no usable answer. `completion` holds the response when there is one."""

    reason: str
    completion: ChatCompletion | None = None


@dataclass(frozen=True)
class CallRecord:
    """1 call that ended: the input it was built from and how it was made.

    `cost` and `host` come from the batch of the call. They hold when the answer names none.
    """

    item: InputItem
    mode: CallMode
    cost: float | None = None
    host: str | None = None


@dataclass(frozen=True)
class Estimate:
    items: int
    input_tokens: int
    output_tokens: int
    cost: float | None


def prepare_job(job: Job, sources: SliceSources, manifest: UniverseManifest) -> PreparedJob:
    """Check the job and build its slice, draft model, schema, prompt hash and checker."""
    check_job(job, sources.model)
    slice_ = build_slice(job.slice_spec, sources)
    slice_text = render_slice_text(slice_)
    draft_model = build_draft_model(slice_)
    schema = build_draft_schema(draft_model)
    return PreparedJob(
        job=job,
        slice_=slice_,
        slice_text=slice_text,
        prompt_hash=compute_prompt_hash(slice_text, schema),
        draft_model=draft_model,
        schema=schema,
        checker=build_shape_checker(sources, manifest, job.policy.owned_classes),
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
        owner=call.item.owner,
        input_hash=compute_input_hash(call.item),
        job=job.name,
        prompt_hash=prepared.prompt_hash,
        model=context.settings.model,
        reasoning=context.settings.reasoning,
        mode=call.mode,
        messages=tuple(dict(message) for message in build_messages(prepared.slice_text, call.item)),
        state=ExtractionState.FAILED,
    )
    if isinstance(outcome, CallFailure):
        artifact = artifact.model_copy(
            update={"failure": outcome.reason, **read_response(outcome.completion, call)}
        )
    else:
        update = {**read_response(outcome, call), **read_answer(context, call.item, outcome)}
        artifact = artifact.model_copy(update=update)
    write_artifact(context.folder, artifact)
    context.progress.advance(artifact.key, artifact.state)
    return artifact


def read_response(completion: ChatCompletion | None, call: CallRecord) -> dict[str, Any]:
    """Return the artifact fields that come from the raw response, if there is one."""
    if completion is None:
        return {}
    response = completion.model_dump(
        mode="json", exclude={"choices": {"__all__": {"message": {"parsed"}}}}
    )
    if call.host is not None:
        response = {HOST_KEY: call.host, **response}
    usage = completion.usage
    if usage is None:
        return {"response": response}
    charged = read_charged_cost(usage)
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
        "cost": call.cost if charged is None else charged,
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
        return {"failure": NO_DRAFT_REASON}
    extracted_by = format_extracted_by(
        job.name, context.prepared.prompt_label, context.settings.model_label
    )
    tools = MapTools(context.prepared.slice_, job, context.prepared.checker, extracted_by)
    mapped = map_draft(draft, item, tools)
    state = decide_state(mapped, len(getattr(draft, PROPOSALS_FIELD)))
    batch = job.build_batch(item, mapped)
    violations = () if batch is None else check_policy(batch, job.policy)
    return {
        "draft": draft.model_dump(mode="json"),
        "records": mapped.records,
        "notes": mapped.notes,
        "batch": batch,
        "violations": violations,
        "state": ExtractionState.REJECTED if violations else state,
    }


async def run_direct(
    context: RunContext,
    items: Sequence[InputItem],
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
) -> RunOutcome:
    """Call the model once per input, at most `concurrency` at a time."""
    collected, items = await collect_pending(context, items, poll_interval)
    for item in items:
        # A template error raises here, outside the task group that would wrap it.
        build_messages(context.prepared.slice_text, item)
    context.progress.start(len(items))
    limit = asyncio.Semaphore(context.settings.concurrency)

    async def call_and_finish(item: InputItem) -> Artifact:
        async with limit:
            outcome = await call_model(context, item)
        call = CallRecord(item, CallMode.DIRECT)
        return finish_item(context, call, outcome)

    async with asyncio.TaskGroup() as tasks:
        calls = [tasks.create_task(call_and_finish(item)) for item in items]
    return finish_run(context, [*collected, *(call.result() for call in calls)])


def build_call_params(
    settings: ExtractionSettings, messages: Iterable[ChatCompletionMessageParam]
) -> CompletionCreateParamsNonStreaming:
    """Return the parameters of 1 call, direct or batch. An unset level is left out."""
    params: CompletionCreateParamsNonStreaming = {"model": settings.model, "messages": messages}
    if settings.reasoning is not None:
        params["reasoning_effort"] = settings.reasoning
    return params


async def call_model(
    context: RunContext, item: InputItem
) -> ParsedChatCompletion[BaseModel] | CallFailure:
    prepared = context.prepared
    params = build_call_params(context.settings, build_messages(prepared.slice_text, item))
    try:
        return await context.client.chat.completions.parse(
            **cast(dict[str, Any], params), response_format=prepared.draft_model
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
) -> Estimate:
    """Estimate a run from the request text and the stored answers of the job.

    The cost is the mean of the stored costs, and `None` when no answer has one.
    """
    schema_length = len(json.dumps(prepared.schema))
    characters = sum(
        schema_length
        + sum(
            len(str(message.get("content", "")))
            for message in build_messages(prepared.slice_text, item)
        )
        for item in items
    )
    measured = [
        artifact.usage.output_tokens for artifact in artifacts if artifact.usage.output_tokens
    ]
    per_item = sum(measured) / len(measured) if measured else prepared.job.expected_output_tokens
    costs = [artifact.cost for artifact in artifacts if artifact.cost is not None]
    return Estimate(
        items=len(items),
        input_tokens=math.ceil(characters / CHARS_PER_TOKEN),
        output_tokens=math.ceil(per_item * len(items)),
        cost=sum(costs) / len(costs) * len(items) if costs else None,
    )


def format_estimate(estimate: Estimate) -> str:
    tokens = (
        f"{estimate.items} inputs, about {estimate.input_tokens} input and "
        f"{estimate.output_tokens} output tokens"
    )
    return tokens if estimate.cost is None else f"{tokens}, cost about {estimate.cost:.4f}"


async def run_batch(
    context: RunContext,
    items: Sequence[InputItem],
    confirm: Callable[[str], bool],
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
) -> RunOutcome:
    """Submit the inputs as 1 batch after `confirm` accepts the estimate, and collect it."""
    collected, items = await collect_pending(context, items, poll_interval)
    if not items:
        return finish_run(context, collected)
    estimate = estimate_run(context.prepared, items, read_artifacts(context.folder))
    if not confirm(format_estimate(estimate)):
        return finish_run(context, collected)
    pending = await submit_items(context, items)
    answered = await collect_batch(context, pending, poll_interval)
    return finish_run(context, [*collected, *answered])


async def submit_items(context: RunContext, items: Sequence[InputItem]) -> PendingBatch:
    prepared = context.prepared
    requests = [
        build_chat_request(
            item.key,
            build_call_params(context.settings, build_messages(prepared.slice_text, item)),
            prepared.draft_model,
        )
        for item in items
    ]
    batch = await submit_batch(context.client, requests)
    pending = PendingBatch(batch_id=batch.id, inputs=tuple(items))
    write_pending(context.folder, pending)
    return pending


async def collect_pending(
    context: RunContext, items: Sequence[InputItem], poll_interval: float
) -> tuple[tuple[Artifact, ...], tuple[InputItem, ...]]:
    """Collect a batch an earlier run left. Return its artifacts and the inputs it did not
    answer.

    An input the batch just failed waits for the next run.
    """
    pending = read_pending(context.folder)
    if pending is None:
        return (), tuple(items)
    artifacts = await collect_batch(context, pending, poll_interval)
    collected = {item.key: compute_input_hash(item) for item in pending.inputs}
    remaining = (item for item in items if collected.get(item.key) != compute_input_hash(item))
    return artifacts, tuple(remaining)


async def collect_batch(
    context: RunContext, pending: PendingBatch, poll_interval: float
) -> tuple[Artifact, ...]:
    """Wait for the batch, store 1 artifact per input and delete the pending file."""
    context.progress.start(len(pending.inputs))
    batch = await wait_for_batch(context.client, pending.batch_id, poll_interval)
    try:
        outputs = {output.custom_id: output for output in read_batch_results(batch)}
        missing_reason = NO_OUTPUT_REASON
    except BatchStateError as error:
        outputs = {}
        missing_reason = f"batch: {error}"
    outcomes = {
        item.key: read_batch_output(context, outputs[item.key])
        if item.key in outputs
        else CallFailure(missing_reason)
        for item in pending.inputs
    }
    usages = {key: read_usage(outcome) for key, outcome in outcomes.items()}
    costs = share_batch_cost(batch.usage, usages)
    artifacts = []
    for item in pending.inputs:
        call = CallRecord(item, CallMode.BATCH, costs.get(item.key), batch.provider)
        artifacts.append(finish_item(context, call, outcomes[item.key]))
    delete_pending(context.folder)
    return tuple(artifacts)


def read_usage(outcome: ChatCompletion | CallFailure) -> CompletionUsage | None:
    completion = outcome.completion if isinstance(outcome, CallFailure) else outcome
    return None if completion is None else completion.usage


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


def count_folder(prepared: PreparedJob, folder: Path) -> FolderCounts:
    """Count the inputs of the job by what the folder holds for their current text."""
    items = prepared.job.load_items()
    answered = failed = 0
    for item in items:
        artifact = read_artifact(folder, item.key)
        input_hash = compute_input_hash(item)
        if should_skip(artifact, input_hash):
            answered += 1
        elif artifact is not None and artifact.input_hash == input_hash:
            failed += 1
    return FolderCounts(
        inputs=len(items),
        answered=answered,
        failed=failed,
        unanswered=len(items) - answered - failed,
    )


def finish_run(context: RunContext, artifacts: Sequence[Artifact]) -> RunOutcome:
    """Sum the artifacts of the run, score the folder and write the reports.

    A run that finished nothing writes no run report, but still writes the evaluation.
    """
    summary = summarize_run(artifacts)
    score, evaluation_path = evaluate_folder(context)
    if not artifacts:
        return RunOutcome(summary, None, score, evaluation_path)
    report = RunReportInput(
        universe=context.prepared.job.universe,
        job=context.prepared.job.name,
        model=context.settings.model,
        reasoning=context.settings.reasoning_label,
        prompt_label=context.prepared.prompt_label,
        started_at=context.started_at,
        artifacts=artifacts,
        summary=summary,
        folder=count_folder(context.prepared, context.folder),
        score=score,
    )
    report_path = write_run_report(context.folder, report)
    return RunOutcome(summary, report_path, score, evaluation_path)


def evaluate_folder(context: RunContext) -> tuple[GoldScore | None, Path | None]:
    """Score the stored answers and write `evaluation.md`, when the job has a gold set."""
    if context.gold is None:
        return None, None
    job = context.prepared.job
    score = score_gold(context.gold, job.load_items(), context.folder)
    report = EvaluationInput(
        job=job.name,
        model=context.settings.model,
        reasoning=context.settings.reasoning_label,
        prompt_label=context.prepared.prompt_label,
        score=score,
    )
    return score, write_evaluation(context.folder, report)


async def plan_job(
    prepared: PreparedJob, folder: Path, plan_context: PlanContext, item_keys: Sequence[str]
) -> tuple[PlanHeader | None, tuple[str, ...]]:
    """Plan the stored batches, 1 unit per artifact in key order.

    An artifact in 1 of `REPLACING_STATES` replaces what the job wrote for its key before,
    also when it holds no record. Returns the plan, or `None` when there is no such
    artifact, and the keys of `item_keys` with no artifact.
    """
    job = prepared.job
    artifacts = read_artifacts(folder)
    missing = tuple(sorted(set(item_keys) - {artifact.key for artifact in artifacts}))
    finished = [
        artifact
        for artifact in artifacts
        if artifact.state in REPLACING_STATES and (not item_keys or artifact.key in item_keys)
    ]
    if not finished:
        return None, missing
    producer = f"{EXTRACTION_PREFIX}{job.name}"
    contributions = [
        Contribution(Unit(producer, artifact.key), (artifact.batch,), job.policy)
        for artifact in finished
        if artifact.state in RECORD_STATES and artifact.batch is not None
    ]
    scope = RunScope(producer, frozenset(artifact.key for artifact in finished))
    return await plan_run(plan_context, contributions, scope), missing
