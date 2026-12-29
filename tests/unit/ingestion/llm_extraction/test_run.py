import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from muon.ingestion.batch import GraphBatch
from muon.ingestion.llm_extraction.gold import GoldSet, load_gold_set
from muon.ingestion.llm_extraction.job import InputItem, MappedDraft
from muon.ingestion.llm_extraction.mapper import EXTRACTED_BY, ExtractionState
from muon.ingestion.llm_extraction.run import (
    PreparedJob,
    RunError,
    RunOutcome,
    estimate_run,
    format_estimate,
    run_batch,
    run_direct,
    select_items,
)
from muon.ingestion.llm_extraction.store import (
    Artifact,
    CallMode,
    read_artifact,
    read_artifacts,
    read_pending,
    resolve_job_folder,
)
from muon.llm.batch import BatchSubmitError, build_response_format
from tests.unit.ingestion.llm_extraction.feebas_job import FeebasJob, build_text_item
from tests.unit.ingestion.llm_extraction.gold_fakes import FEEBAS_GOLD, write_gold
from tests.unit.ingestion.llm_extraction.run_fakes import (
    BATCH_ID,
    CACHED_TOKENS,
    FEEBAS,
    KEYS,
    OUTPUT_TOKENS,
    PROMPT_TOKENS,
    STARTED_AT,
    FakeProvider,
    RecordingProgress,
    build_answer,
    build_client,
    build_context,
    build_items,
    build_settings,
    prepare_feebas,
)
from tests.unit.llm.fakes import MOCK_BASE_URL, output_row

NO_WAIT = 0.0
STOP_AFTER_SECONDS = 0.2
LONG_POLL_SECONDS = 60.0
ANSWER_COST = 0.25


@pytest.fixture(scope="module")
def base() -> PreparedJob:
    return prepare_feebas()


@pytest.fixture
def prepared(base: PreparedJob) -> PreparedJob:
    job = FeebasJob()
    job.items = build_items()
    return replace(base, job=job)


async def run(
    provider: FakeProvider,
    folder: Path,
    prepared: PreparedJob,
    keys: tuple[str, ...] = (),
    gold: GoldSet | None = None,
    **settings: str,
) -> RunOutcome:
    async with build_client(provider) as client:
        context = replace(build_context(client, folder, prepared, **settings), gold=gold)
        return await run_direct(context, select_items(prepared, folder, keys), NO_WAIT)


async def run_as_batch(
    provider: FakeProvider,
    folder: Path,
    prepared: PreparedJob,
    progress: RecordingProgress | None = None,
    poll_interval: float = NO_WAIT,
    gold: GoldSet | None = None,
    **settings: str,
) -> RunOutcome:
    async with build_client(provider) as client:
        context = replace(
            build_context(client, folder, prepared, **settings),
            gold=gold,
            progress=progress or RecordingProgress(),
        )
        return await run_batch(context, select_items(prepared, folder, ()), poll_interval)


def read_files(folder: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


async def test_a_direct_run_calls_once_per_input(tmp_path: Path, prepared: PreparedJob) -> None:
    provider = FakeProvider()

    outcome = await run(provider, tmp_path, prepared)

    assert sorted(provider.chat_keys) == list(KEYS)
    assert len(list((tmp_path / "items").iterdir())) == len(KEYS)
    assert outcome.summary.states["partial"] == len(KEYS)
    assert outcome.summary.tokens.input_tokens == len(KEYS) * PROMPT_TOKENS
    assert outcome.summary.tokens.cached_input_tokens == len(KEYS) * CACHED_TOKENS
    artifact = read_artifact(tmp_path, KEYS[0])
    assert artifact is not None
    assert artifact.batch is not None
    assert artifact.response is not None
    assert artifact.draft is not None


async def test_a_second_run_calls_nothing_and_keeps_every_byte(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    await run(FakeProvider(), tmp_path, prepared)
    first = read_files(tmp_path)
    provider = FakeProvider()

    await run(provider, tmp_path, prepared)

    assert provider.chat_keys == []
    assert read_files(tmp_path) == first


async def test_a_changed_input_is_the_only_one_called(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    await run(FakeProvider(), tmp_path, prepared)
    prepared.job.items = build_items({KEYS[1]: f"note {KEYS[1]} changed"})
    provider = FakeProvider()

    await run(provider, tmp_path, prepared)

    assert provider.chat_keys == [KEYS[1]]


async def test_a_failed_call_is_stored_and_retried_alone(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    outcome = await run(FakeProvider(failing_keys={KEYS[1]}), tmp_path, prepared)

    artifact = read_artifact(tmp_path, KEYS[1])
    assert artifact is not None
    assert artifact.state is ExtractionState.FAILED
    assert artifact.failure is not None
    assert "boom" in artifact.failure
    assert outcome.summary.states["partial"] == len(KEYS) - 1
    provider = FakeProvider()
    await run(provider, tmp_path, prepared)
    assert provider.chat_keys == [KEYS[1]]


async def test_a_provider_error_in_a_200_answer_fails_its_input_only(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    keys = tuple(f"item{number}" for number in range(10))
    prepared.job.items = tuple(build_text_item(key, FEEBAS, f"note {key}") for key in keys)
    on_choice = build_answer()
    on_choice["choices"][0]["error"] = {"code": 429, "message": "slow down"}
    errors = {keys[2]: {"error": {"code": 503, "message": "host is down"}}, keys[7]: on_choice}

    outcome = await run(FakeProvider(answers=errors), tmp_path, prepared)

    assert outcome.summary.states["partial"] == 8
    assert outcome.summary.states["failed"] == 2
    for key, code, message in ((keys[2], "503", "host is down"), (keys[7], "429", "slow down")):
        artifact = read_artifact(tmp_path, key)
        assert artifact is not None
        assert artifact.state is ExtractionState.FAILED
        assert artifact.failure is not None
        assert code in artifact.failure
        assert message in artifact.failure
    provider = FakeProvider()
    await run(provider, tmp_path, prepared)
    assert sorted(provider.chat_keys) == [keys[2], keys[7]]


async def test_a_new_prompt_hash_uses_its_own_folder_and_calls_every_input(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    edited = replace(prepared, prompt_hash="f" * 64)
    old_folder, new_folder = (
        resolve_job_folder(tmp_path, job.job, job.prompt_label, build_settings())
        for job in (prepared, edited)
    )
    await run(FakeProvider(), old_folder, prepared)
    first = read_files(old_folder)
    provider = FakeProvider()

    await run(provider, new_folder, edited)

    assert sorted(provider.chat_keys) == list(KEYS)
    assert read_files(old_folder) == first
    assert {artifact.prompt_hash for artifact in read_artifacts(new_folder)} == {"f" * 64}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"finish_reason": "length"}, "length"),
        ({"finish_reason": "content_filter"}, "content filter"),
        ({"message": {"role": "assistant", "content": None, "refusal": "no"}}, "refusal"),
        ({"message": {"role": "assistant", "content": "{}", "refusal": None}}, "invalid draft"),
    ],
)
async def test_an_unusable_answer_is_failed_with_its_reason(
    tmp_path: Path, prepared: PreparedJob, change: dict[str, object], reason: str
) -> None:
    answer = build_answer()
    answer["choices"][0].update(change)

    await run(FakeProvider(answers={KEYS[0]: answer}), tmp_path, prepared, (KEYS[0],))

    artifact = read_artifact(tmp_path, KEYS[0])
    assert artifact is not None
    assert artifact.state is ExtractionState.FAILED
    assert artifact.failure is not None
    assert artifact.failure.startswith(reason)


async def test_an_empty_answer_stays_in_text_and_is_not_called_again(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    empty = json.dumps({"Evolution": [], "unmodelled": [], "proposals": []})
    await run(FakeProvider(answers={KEYS[0]: build_answer(empty)}), tmp_path, prepared, KEYS[:1])
    provider = FakeProvider()

    await run(provider, tmp_path, prepared, KEYS[:1])

    artifact = read_artifact(tmp_path, KEYS[0])
    assert artifact is not None
    assert artifact.state is ExtractionState.STAYS_IN_TEXT
    assert artifact.failure is None
    assert artifact.batch is None
    assert provider.chat_keys == []


async def test_an_unknown_key_is_named(tmp_path: Path, prepared: PreparedJob) -> None:
    with pytest.raises(RunError, match="nope"):
        select_items(prepared, tmp_path, ("nope",))


class UnownedBatchJob(FeebasJob):
    """A job whose builder claims a scope its policy does not allow."""

    def build_batch(self, item: InputItem, mapped: MappedDraft) -> GraphBatch | None:
        batch = super().build_batch(item, mapped)
        assert batch is not None
        return batch.model_copy(update={"can_create_stubs": True})


async def test_a_batch_that_breaks_the_policy_is_rejected(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    job = UnownedBatchJob()
    job.items = build_items()

    outcome = await run(FakeProvider(), tmp_path, replace(prepared, job=job), (KEYS[0],))

    artifact = read_artifact(tmp_path, KEYS[0])
    assert artifact is not None
    assert artifact.state is ExtractionState.REJECTED
    assert [violation.rule_id for violation in artifact.violations] == ["P2"]
    assert outcome.summary.states["rejected"] == 1


async def test_a_batch_run_estimates_submits_once_and_stores(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    provider = FakeProvider()
    progress = RecordingProgress()

    outcome = await run_as_batch(provider, tmp_path, prepared, progress)

    (estimate,) = progress.messages
    assert estimate.startswith(f"{len(KEYS)} inputs")
    assert provider.submit_count == 1
    assert [request["custom_id"] for request in provider.submitted_requests] == list(KEYS)
    sent = provider.submitted_requests[0]["body"]["response_format"]
    assert sent == build_response_format(prepared.draft_model)
    assert outcome.summary.states["partial"] == len(KEYS)
    assert {artifact.mode for artifact in read_artifacts(tmp_path)} == {CallMode.BATCH}
    assert read_pending(tmp_path) is None
    assert provider.chat_keys == []


def list_bodies(provider: FakeProvider, is_batch: bool) -> list[dict[str, Any]]:
    return (
        [request["body"] for request in provider.submitted_requests]
        if is_batch
        else provider.chat_bodies
    )


def list_stamps(artifact: Artifact) -> set[object]:
    return {record.node.properties[EXTRACTED_BY] for record in artifact.records}


@pytest.mark.parametrize("is_batch", [False, True])
async def test_an_unset_level_is_not_sent(
    tmp_path: Path, prepared: PreparedJob, is_batch: bool
) -> None:
    provider = FakeProvider()

    await (run_as_batch if is_batch else run)(provider, tmp_path, prepared)

    bodies = list_bodies(provider, is_batch)
    assert len(bodies) == len(KEYS)
    assert not any("reasoning_effort" in body for body in bodies)
    for artifact in read_artifacts(tmp_path):
        assert artifact.reasoning is None
        assert list_stamps(artifact) == {f"feebas-evolution:{prepared.prompt_label}:test-model"}


@pytest.mark.parametrize("is_batch", [False, True])
async def test_a_set_level_is_sent_stored_and_stamped(
    tmp_path: Path, prepared: PreparedJob, is_batch: bool
) -> None:
    provider = FakeProvider()

    outcome = await (run_as_batch if is_batch else run)(
        provider, tmp_path, prepared, reasoning="high"
    )

    bodies = list_bodies(provider, is_batch)
    assert [body["reasoning_effort"] for body in bodies] == ["high"] * len(KEYS)
    for artifact in read_artifacts(tmp_path):
        assert artifact.reasoning == "high"
        assert list_stamps(artifact) == {
            f"feebas-evolution:{prepared.prompt_label}:test-model@high"
        }
    assert outcome.report_path is not None
    assert "model test-model, reasoning high," in outcome.report_path.read_text("utf-8")


async def test_a_connection_with_no_batch_api_is_named_and_leaves_no_pending_file(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    with pytest.raises(BatchSubmitError, match=MOCK_BASE_URL):
        await run_as_batch(FakeProvider(has_batch_api=False), tmp_path, prepared)

    assert read_pending(tmp_path) is None


async def test_a_direct_run_announces_its_estimate_once(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    async with build_client(FakeProvider()) as client:
        progress = RecordingProgress()
        context = replace(build_context(client, tmp_path, prepared), progress=progress)
        await run_direct(context, build_items(), NO_WAIT)
        await run_direct(context, select_items(prepared, tmp_path, ()), NO_WAIT)

    (estimate,) = progress.messages
    assert estimate.startswith(f"{len(KEYS)} inputs")


async def test_a_stopped_batch_run_resumes_with_no_second_submit(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    provider = FakeProvider(pending_polls=1)

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(STOP_AFTER_SECONDS):
            await run_as_batch(provider, tmp_path, prepared, poll_interval=LONG_POLL_SECONDS)

    pending = read_pending(tmp_path)
    assert pending is not None
    assert pending.batch_id == BATCH_ID
    assert [item.key for item in pending.inputs] == list(KEYS)
    progress = RecordingProgress()
    outcome = await run_as_batch(provider, tmp_path, prepared, progress)
    assert provider.submit_count == 1
    assert progress.messages == []
    assert outcome.summary.states["partial"] == len(KEYS)
    assert read_pending(tmp_path) is None


async def test_a_failed_batch_request_fails_that_input_only(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    provider = FakeProvider(failing_keys={KEYS[2]})

    outcome = await run_as_batch(provider, tmp_path, prepared)

    assert outcome.summary.states["failed"] == 1
    assert outcome.summary.states["partial"] == len(KEYS) - 1


async def test_a_failed_batch_fails_every_input_and_clears_the_pending_file(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    outcome = await run_as_batch(FakeProvider(batch_status="failed"), tmp_path, prepared)

    assert outcome.summary.states["failed"] == len(KEYS)
    assert read_pending(tmp_path) is None


async def test_a_failed_batch_gives_its_message_to_every_input(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    provider = FakeProvider(batch_status="failed", batch_fields={"error": {"message": "no batch"}})

    await run_as_batch(provider, tmp_path, prepared)

    assert all("no batch" in str(artifact.failure) for artifact in read_artifacts(tmp_path))


async def test_an_expired_batch_keeps_its_finished_answers(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    finished = [output_row(KEYS[0], 200, build_answer())]
    provider = FakeProvider(batch_status="expired", batch_fields={"results": finished})

    outcome = await run_as_batch(provider, tmp_path, prepared)

    assert outcome.summary.states["partial"] == 1
    assert outcome.summary.states["failed"] == len(KEYS) - 1
    assert read_pending(tmp_path) is None


async def test_a_batch_run_reports_the_charged_cost_and_the_host(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    provider = FakeProvider(failing_keys={KEYS[2]}, batch_fields={"usage": {"cost": 0.5}})

    outcome = await run_as_batch(provider, tmp_path, prepared)

    assert [artifact.cost for artifact in read_artifacts(tmp_path)] == [0.25, 0.25, None]
    assert outcome.summary.cost == 0.5
    assert outcome.summary.without_cost == 0
    assert outcome.report_path is not None
    assert "Hosts: Host A." in outcome.report_path.read_text("utf-8")


async def test_the_cost_and_host_of_a_batch_answer_win(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    answer = build_answer() | {"provider": "Host B"}
    answer["usage"]["cost"] = ANSWER_COST
    provider = FakeProvider(
        answers=dict.fromkeys(KEYS, answer), batch_fields={"usage": {"cost": 9.0}}
    )

    outcome = await run_as_batch(provider, tmp_path, prepared)

    assert outcome.summary.cost == len(KEYS) * ANSWER_COST
    assert {(artifact.response or {})["provider"] for artifact in read_artifacts(tmp_path)} == {
        "Host B"
    }


async def test_a_batch_with_no_cost_leaves_its_answers_without_one(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    outcome = await run_as_batch(FakeProvider(), tmp_path, prepared)

    assert outcome.summary.cost is None
    assert outcome.summary.without_cost == len(KEYS)


def list_entries(folder: Path) -> set[str]:
    return {path.name for path in folder.iterdir()}


def list_reports(folder: Path) -> list[Path]:
    return sorted((folder / "runs").glob("*.md"))


async def test_a_direct_run_writes_1_report_and_a_run_with_nothing_to_do_writes_none(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    first = await run(FakeProvider(), tmp_path, prepared)
    report = tmp_path / "runs" / f"{STARTED_AT:%Y%m%d-%H%M%S}.md"

    assert first.report_path == report
    assert "mode direct." in report.read_text("utf-8")
    assert f"Inputs {len(KEYS)}, answered {len(KEYS)}" in report.read_text("utf-8")
    report.unlink()
    provider = FakeProvider()

    second = await run(provider, tmp_path, prepared)

    assert provider.chat_keys == []
    assert second.report_path is None
    assert list_reports(tmp_path) == []


@pytest.mark.parametrize("is_batch", [False, True])
async def test_a_run_writes_no_json_summary(
    tmp_path: Path, prepared: PreparedJob, is_batch: bool
) -> None:
    await (run_as_batch if is_batch else run)(FakeProvider(), tmp_path, prepared)

    assert list_entries(tmp_path) == {"items", "runs"}
    assert len(list_reports(tmp_path)) == 1


async def test_a_pending_batch_and_direct_inputs_give_1_report(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    provider = FakeProvider(pending_polls=1)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(STOP_AFTER_SECONDS):
            await run_as_batch(provider, tmp_path, prepared, poll_interval=LONG_POLL_SECONDS)
    assert list_reports(tmp_path) == []
    prepared.job.items = build_items({KEYS[1]: f"note {KEYS[1]} changed"})

    outcome = await run(provider, tmp_path, prepared)

    assert provider.chat_keys == [KEYS[1]]
    assert outcome.report_path is not None
    assert "mode batch, direct." in outcome.report_path.read_text("utf-8")
    assert list_reports(tmp_path) == [outcome.report_path]


async def test_the_estimate_uses_the_job_default_with_no_stored_answer(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    items = build_items()
    async with build_client(FakeProvider()) as client:
        context = build_context(client, tmp_path, prepared)

        estimate = estimate_run(context, items)

    assert estimate.output_tokens == len(items) * prepared.job.expected_output_tokens
    assert estimate.input_tokens > 0
    assert estimate.cost is None
    assert format_estimate(estimate).endswith("output tokens")


async def test_the_estimate_uses_the_mean_of_the_stored_answers(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    answer = build_answer()
    answer["usage"]["cost"] = ANSWER_COST
    outcome = await run(FakeProvider(answers={KEYS[0]: answer}), tmp_path, prepared, (KEYS[0],))
    async with build_client(FakeProvider()) as client:
        context = build_context(client, tmp_path, prepared)

        estimate = estimate_run(context, build_items()[1:])

    assert outcome.summary.cost == ANSWER_COST

    assert estimate.output_tokens == 2 * OUTPUT_TOKENS
    assert estimate.cost == 2 * ANSWER_COST
    assert format_estimate(estimate).endswith("cost about 0.5000")


def load_feebas_gold(folder: Path, prepared: PreparedJob, text: str = FEEBAS_GOLD) -> GoldSet:
    gold = load_gold_set(write_gold(folder, text), prepared.job, prepared.slice_)
    assert gold is not None
    return gold


@pytest.mark.parametrize("is_batch", [False, True])
async def test_a_run_with_a_gold_set_returns_and_writes_its_score(
    tmp_path: Path, prepared: PreparedJob, is_batch: bool
) -> None:
    folder = tmp_path / "job"
    gold = load_feebas_gold(tmp_path, prepared)

    if is_batch:
        outcome = await run_as_batch(FakeProvider(), folder, prepared, gold=gold)
    else:
        outcome = await run(FakeProvider(), folder, prepared, gold=gold)

    assert outcome.score is not None
    assert outcome.score.precision.total == 1
    assert outcome.evaluation_path == folder / "evaluation.md"
    assert "precision" in outcome.evaluation_path.read_text("utf-8")
    assert outcome.report_path is not None
    assert "## Gold" in outcome.report_path.read_text("utf-8")


async def test_a_second_run_rescores_an_edited_gold_set_with_no_call(
    tmp_path: Path, prepared: PreparedJob
) -> None:
    folder = tmp_path / "job"
    gold = load_feebas_gold(tmp_path, prepared)
    await run(FakeProvider(), folder, prepared, gold=gold)
    first = read_files(folder)
    provider = FakeProvider()

    await run(provider, folder, prepared, gold=gold)

    assert read_files(folder) == first
    edited = load_feebas_gold(tmp_path, prepared, FEEBAS_GOLD.replace('"trade"', '"level"'))
    outcome = await run(provider, folder, prepared, gold=edited)
    assert provider.chat_keys == []
    assert outcome.report_path is None
    assert read_files(folder)["evaluation.md"] != first["evaluation.md"]
