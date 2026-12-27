from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from muon.config import DEFAULT_ONTOLOGY_DIR
from muon.ingestion.changes import RunScope, compute_changes
from muon.ingestion.llm_extraction import run
from muon.ingestion.llm_extraction.mapper import ExtractionState
from muon.ingestion.llm_extraction.run import PreparedJob, plan_job, run_direct
from muon.ingestion.llm_extraction.store import read_artifact, write_artifact
from muon.ingestion.plan import PlanContext
from muon.ingestion.state import Contribution, Unit, build_desired_state
from muon.ontology.materializer import LabelMaterializer
from muon.ontology.model import load_ontology_model
from tests.fixtures.memory_graph import EMPTY_STATE, apply_in_memory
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


class RecordedPlan:
    """What `plan_job` handed to the planner."""

    def __init__(self) -> None:
        self.contributions: list[Contribution] = []
        self.scope: RunScope | None = None

    @property
    def pages(self) -> list[str]:
        return [item.unit.page for item in self.contributions]


@pytest.fixture
def planned(monkeypatch: pytest.MonkeyPatch) -> RecordedPlan:
    recorded = RecordedPlan()

    async def record_plan(
        context: PlanContext, contributions: Sequence[Contribution], scope: RunScope
    ) -> object:
        recorded.contributions = list(contributions)
        recorded.scope = scope
        return HEADER

    monkeypatch.setattr(run, "plan_run", record_plan)
    return recorded


async def store_answers(folder: Path, prepared: PreparedJob, provider: FakeProvider) -> None:
    async with build_client(provider) as client:
        context = build_context(client, folder, prepared)
        await run_direct(context, build_items())


async def test_the_plan_takes_the_answered_batches_with_the_policy(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    provider = FakeProvider()
    await store_answers(tmp_path, prepared, provider)
    calls = len(provider.chat_keys)

    header, missing = await plan_job(prepared, tmp_path, PLAN_CONTEXT, ())

    assert header is HEADER
    assert missing == ()
    assert len(provider.chat_keys) == calls
    assert [item.unit for item in planned.contributions] == [
        Unit("extract-feebas-evolution", key) for key in KEYS
    ]
    assert {item.policy for item in planned.contributions} == {prepared.job.policy}


async def store_state(folder: Path, state: ExtractionState) -> None:
    """Give the first stored answer another state. An answer with no records has no batch."""
    artifact = read_artifact(folder, KEYS[0])
    assert artifact is not None
    write_artifact(folder, artifact.model_copy(update={"state": state, "batch": None}))


@pytest.mark.parametrize("state", [ExtractionState.STAYS_IN_TEXT, ExtractionState.GAP])
async def test_an_answer_with_no_records_is_in_the_scope_only(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan, state: ExtractionState
) -> None:
    await store_answers(tmp_path, prepared, FakeProvider())
    await store_state(tmp_path, state)

    await plan_job(prepared, tmp_path, PLAN_CONTEXT, ())

    assert planned.pages == list(KEYS[1:])
    assert planned.scope is not None
    assert planned.scope.replaced == set(KEYS)


@pytest.mark.parametrize("state", [ExtractionState.FAILED, ExtractionState.REJECTED])
async def test_an_unusable_answer_is_not_in_the_scope(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan, state: ExtractionState
) -> None:
    await store_answers(tmp_path, prepared, FakeProvider())
    await store_state(tmp_path, state)

    await plan_job(prepared, tmp_path, PLAN_CONTEXT, ())

    assert planned.pages == list(KEYS[1:])
    assert planned.scope is not None
    assert planned.scope.replaced == set(KEYS[1:])


async def test_an_answer_with_no_records_deletes_the_old_node(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    provider = FakeProvider()
    async with build_client(provider) as client:
        await run_direct(build_context(client, tmp_path, prepared), build_items()[:1])
    await plan_job(prepared, tmp_path, PLAN_CONTEXT, ())
    materializer = LabelMaterializer(load_ontology_model(DEFAULT_ONTOLOGY_DIR, "pkmn"))
    assert planned.scope is not None
    desired = build_desired_state(planned.contributions, materializer)
    graph = apply_in_memory(EMPTY_STATE, compute_changes(EMPTY_STATE, desired, planned.scope))

    await store_state(tmp_path, ExtractionState.GAP)
    await plan_job(prepared, tmp_path, PLAN_CONTEXT, ())
    empty = build_desired_state(planned.contributions, materializer)
    changes = compute_changes(graph, empty, planned.scope)

    assert "feebas:milotic:gen5" in {deleted.key.id for deleted in changes.node_deletes}
    assert changes.node_creates == ()


async def test_missing_keys_are_listed_and_the_rest_planned(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    await store_answers(tmp_path, prepared, FakeProvider())

    header, missing = await plan_job(prepared, tmp_path, PLAN_CONTEXT, (KEYS[1], "nope"))

    assert header is HEADER
    assert missing == ("nope",)
    assert planned.pages == [KEYS[1]]


async def test_no_answered_batch_gives_no_plan(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    header, missing = await plan_job(prepared, tmp_path, PLAN_CONTEXT, ("nope",))

    assert header is None
    assert missing == ("nope",)
    assert planned.scope is None
