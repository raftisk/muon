from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from muon.ingestion.changes import RunScope
from muon.ingestion.llm_extraction import run
from muon.ingestion.llm_extraction.mapper import ExtractionState
from muon.ingestion.llm_extraction.run import PreparedJob, plan_job, run_direct
from muon.ingestion.llm_extraction.store import read_artifact, write_artifact
from muon.ingestion.plan import PlanContext
from muon.ingestion.state import Contribution, Unit
from tests.unit.ingestion.llm_extraction.feebas_job import FeebasJob
from tests.unit.ingestion.llm_extraction.run_fakes import (
    KEYS,
    FakeProvider,
    build_client,
    build_context,
    build_items,
    prepare_feebas,
)

PLAN_CONTEXT = cast(PlanContext, object())
HEADER = object()


@pytest.fixture(scope="module")
def prepared() -> PreparedJob:
    job = FeebasJob()
    job.items = build_items()
    return replace(prepare_feebas(), job=job)


@pytest.fixture
def planned(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    calls: list[Any] = []

    async def record_plan(
        context: PlanContext, contributions: Sequence[Contribution], scope: RunScope
    ) -> object:
        calls.extend(contributions)
        return HEADER

    monkeypatch.setattr(run, "plan_run", record_plan)
    return calls


async def store_answers(folder: Path, prepared: PreparedJob, provider: FakeProvider) -> None:
    async with build_client(provider) as client:
        context = build_context(client, folder, prepared)
        await run_direct(context, build_items())


async def test_the_plan_takes_the_answered_batches_with_the_policy(
    tmp_path: Path, prepared: PreparedJob, planned: list[Any]
) -> None:
    provider = FakeProvider()
    await store_answers(tmp_path, prepared, provider)
    calls = len(provider.chat_keys)

    header, missing = await plan_job(prepared, tmp_path, PLAN_CONTEXT, ())

    assert header is HEADER
    assert missing == ()
    assert len(provider.chat_keys) == calls
    assert [item.unit for item in planned] == [
        Unit("extract-feebas_evolution", key) for key in KEYS
    ]
    assert {item.policy for item in planned} == {prepared.job.policy}


@pytest.mark.parametrize(
    "state",
    [
        ExtractionState.STAYS_IN_TEXT,
        ExtractionState.GAP,
        ExtractionState.FAILED,
        ExtractionState.REJECTED,
    ],
)
async def test_other_states_are_not_planned(
    tmp_path: Path, prepared: PreparedJob, planned: list[Any], state: ExtractionState
) -> None:
    await store_answers(tmp_path, prepared, FakeProvider())
    artifact = read_artifact(tmp_path, KEYS[0])
    assert artifact is not None
    write_artifact(tmp_path, artifact.model_copy(update={"state": state}))

    await plan_job(prepared, tmp_path, PLAN_CONTEXT, ())

    assert [item.unit.page for item in planned] == list(KEYS[1:])


async def test_missing_keys_are_listed_and_the_rest_planned(
    tmp_path: Path, prepared: PreparedJob, planned: list[Any]
) -> None:
    await store_answers(tmp_path, prepared, FakeProvider())

    header, missing = await plan_job(prepared, tmp_path, PLAN_CONTEXT, (KEYS[1], "nope"))

    assert header is HEADER
    assert missing == ("nope",)
    assert len(planned) == 1


async def test_no_answered_batch_gives_no_plan(
    tmp_path: Path, prepared: PreparedJob, planned: list[Any]
) -> None:
    header, missing = await plan_job(prepared, tmp_path, PLAN_CONTEXT, ("nope",))

    assert header is None
    assert missing == ("nope",)
    assert planned == []
