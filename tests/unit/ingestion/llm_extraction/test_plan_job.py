import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from muon.config import DEFAULT_ONTOLOGY_DIR
from muon.ingestion.changes import RunScope, compute_changes
from muon.ingestion.llm_extraction import planning
from muon.ingestion.llm_extraction.job import InputItem
from muon.ingestion.llm_extraction.mapper import ExtractionState
from muon.ingestion.llm_extraction.planning import PlanOutcome, PlanRequest, plan_job
from muon.ingestion.llm_extraction.run import PreparedJob, RunError, run_direct
from muon.ingestion.llm_extraction.store import read_artifact, write_artifact
from muon.ingestion.plan import PlanContext, PlanHeader
from muon.ingestion.state import Contribution, Unit, build_desired_state
from muon.ontology.materializer import LabelMaterializer
from muon.ontology.model import load_ontology_model
from muon.plugins import CorrectedRecord
from tests.fixtures.memory_graph import EMPTY_STATE, apply_in_memory
from tests.unit.ingestion.llm_extraction.feebas_job import FeebasJob
from tests.unit.ingestion.llm_extraction.run_fakes import (
    KEYS,
    FakeProvider,
    build_answer,
    build_client,
    build_context,
    build_items,
    prepare_feebas,
)
from tests.unit.ingestion.llm_extraction.test_draft import WORKED_EXAMPLE

PLAN_CONTEXT = cast(PlanContext, object())
HEADER = cast(PlanHeader, object())
TRADED_ID = "feebas:milotic:gen5"
LEVELED_ID = "feebas:milotic"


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

    monkeypatch.setattr(planning, "plan_run", record_plan)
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

    outcome = await plan_job(prepared, tmp_path, PLAN_CONTEXT, PlanRequest())

    assert outcome == PlanOutcome(HEADER, (), (), (), (), ())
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

    await plan_job(prepared, tmp_path, PLAN_CONTEXT, PlanRequest())

    assert planned.pages == list(KEYS[1:])
    assert planned.scope is not None
    assert planned.scope.replaced == set(KEYS)


@pytest.mark.parametrize("state", [ExtractionState.FAILED, ExtractionState.REJECTED])
async def test_an_unusable_answer_is_not_in_the_scope(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan, state: ExtractionState
) -> None:
    await store_answers(tmp_path, prepared, FakeProvider())
    await store_state(tmp_path, state)

    outcome = await plan_job(prepared, tmp_path, PLAN_CONTEXT, PlanRequest())

    is_refused = state is ExtractionState.REJECTED
    assert outcome.refused == (KEYS[:1] if is_refused else ())
    assert outcome.unanswered == (() if is_refused else KEYS[:1])
    assert planned.pages == list(KEYS[1:])
    assert planned.scope is not None
    assert planned.scope.replaced == set(KEYS[1:])


async def test_an_answer_with_no_records_deletes_the_old_node(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    provider = FakeProvider()
    async with build_client(provider) as client:
        await run_direct(build_context(client, tmp_path, prepared), build_items()[:1])
    await plan_job(prepared, tmp_path, PLAN_CONTEXT, PlanRequest())
    materializer = LabelMaterializer(load_ontology_model(DEFAULT_ONTOLOGY_DIR, "pkmn"))
    assert planned.scope is not None
    desired = build_desired_state(planned.contributions, materializer)
    graph = apply_in_memory(EMPTY_STATE, compute_changes(EMPTY_STATE, desired, planned.scope))

    await store_state(tmp_path, ExtractionState.GAP)
    await plan_job(prepared, tmp_path, PLAN_CONTEXT, PlanRequest())
    empty = build_desired_state(planned.contributions, materializer)
    changes = compute_changes(graph, empty, planned.scope)

    assert "feebas:milotic:gen5" in {deleted.key.id for deleted in changes.node_deletes}
    assert changes.node_creates == ()


async def test_only_the_requested_inputs_are_planned(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    await store_answers(tmp_path, prepared, FakeProvider())

    outcome = await plan_job(prepared, tmp_path, PLAN_CONTEXT, PlanRequest(item_keys=(KEYS[1],)))

    assert outcome.header is HEADER
    assert planned.pages == [KEYS[1]]


async def test_an_unknown_key_stops_the_plan(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    with pytest.raises(RunError, match="nope"):
        await plan_job(prepared, tmp_path, PLAN_CONTEXT, PlanRequest(item_keys=("nope",)))

    assert planned.scope is None


async def test_no_current_answer_gives_no_plan(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    outcome = await plan_job(prepared, tmp_path, PLAN_CONTEXT, PlanRequest())

    assert outcome.header is None
    assert outcome.unanswered == KEYS
    assert planned.scope is None


def replace_items(prepared: PreparedJob, items: tuple[InputItem, ...]) -> PreparedJob:
    job = FeebasJob()
    job.items = items
    return replace(prepared, job=job)


async def test_an_answer_to_a_changed_text_is_left_out(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    await store_answers(tmp_path, prepared, FakeProvider())
    changed = replace_items(prepared, build_items({KEYS[0]: "another text"}))

    outcome = await plan_job(changed, tmp_path, PLAN_CONTEXT, PlanRequest())

    assert outcome.unanswered == (KEYS[0],)
    assert outcome.orphaned == ()
    assert planned.pages == list(KEYS[1:])
    assert planned.scope is not None
    assert planned.scope.replaced == set(KEYS[1:])


async def test_an_answer_with_no_input_is_named_and_left_out(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    await store_answers(tmp_path, prepared, FakeProvider())
    fewer = replace_items(prepared, build_items()[1:])

    outcome = await plan_job(fewer, tmp_path, PLAN_CONTEXT, PlanRequest())

    assert outcome.orphaned == (KEYS[0],)
    assert outcome.unanswered == ()
    assert planned.pages == list(KEYS[1:])


def build_answer_with_2_records() -> dict[str, Any]:
    traded = WORKED_EXAMPLE["Evolution"][0]
    leveled = {
        **traded,
        "evoTrigger": "level",
        "minLevel": 20,
        "requires": [],
        "introducedIn": "generation-iii",
    }
    return build_answer(json.dumps({**WORKED_EXAMPLE, "Evolution": [traded, leveled]}))


async def store_first(folder: Path, prepared: PreparedJob, answer: dict[str, Any]) -> None:
    provider = FakeProvider(answers={KEYS[0]: answer})
    async with build_client(provider) as client:
        await run_direct(build_context(client, folder, prepared), build_items()[:1])


async def test_a_rejected_record_leaves_the_batch_with_its_edges_and_stubs(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    await store_first(tmp_path, prepared, build_answer_with_2_records())
    stored = read_artifact(tmp_path, KEYS[0])

    outcome = await plan_job(
        prepared, tmp_path, PLAN_CONTEXT, PlanRequest(rejected={TRADED_ID: "wrong"})
    )

    assert outcome.rejected_ids == (TRADED_ID,)
    assert outcome.unmatched_ids == ()
    ((batch,),) = [item.batches for item in planned.contributions]
    assert {node.id for node in batch.nodes} == {LEVELED_ID, "feebas", "milotic", "generation-iii"}
    assert {edge.start.id for edge in batch.edges} == {LEVELED_ID}
    assert read_artifact(tmp_path, KEYS[0]) == stored


async def test_an_answer_with_every_record_rejected_deletes_the_old_node(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    await store_first(tmp_path, prepared, build_answer())
    await plan_job(prepared, tmp_path, PLAN_CONTEXT, PlanRequest())
    materializer = LabelMaterializer(load_ontology_model(DEFAULT_ONTOLOGY_DIR, "pkmn"))
    assert planned.scope is not None
    desired = build_desired_state(planned.contributions, materializer)
    graph = apply_in_memory(EMPTY_STATE, compute_changes(EMPTY_STATE, desired, planned.scope))

    await plan_job(prepared, tmp_path, PLAN_CONTEXT, PlanRequest(rejected={TRADED_ID: "wrong"}))
    empty = build_desired_state(planned.contributions, materializer)
    changes = compute_changes(graph, empty, planned.scope)

    assert planned.contributions == []
    assert planned.scope.replaced == {KEYS[0]}
    assert TRADED_ID in {deleted.key.id for deleted in changes.node_deletes}
    assert changes.node_creates == ()


async def test_an_unmatched_id_is_compared_with_every_current_answer(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    await store_first(tmp_path, prepared, build_answer_with_2_records())
    async with build_client(FakeProvider()) as client:
        await run_direct(build_context(client, tmp_path, prepared), build_items()[1:])
    request = PlanRequest(
        item_keys=(KEYS[1],), rejected={LEVELED_ID: "in another answer", "gone": "old"}
    )

    outcome = await plan_job(prepared, tmp_path, PLAN_CONTEXT, request)

    assert outcome.unmatched_ids == ("gone",)
    assert outcome.rejected_ids == ()


def build_corrected(key: str) -> CorrectedRecord:
    fields = {**WORKED_EXAMPLE["Evolution"][0], "minLevel": 20}
    return CorrectedRecord.model_validate(
        {"key": key, "class": "Evolution", "reason": "The level is missing.", "fields": fields}
    )


async def test_a_hand_written_record_is_planned_with_the_answer_of_its_key(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    await store_answers(tmp_path, prepared, FakeProvider())
    await store_state(tmp_path, ExtractionState.GAP)
    corrected = (build_corrected(KEYS[0]), build_corrected(KEYS[1]))

    outcome = await plan_job(prepared, tmp_path, PLAN_CONTEXT, PlanRequest(corrected=corrected))

    assert outcome.corrected_count == len(corrected)
    assert planned.pages == list(KEYS)
    assert [len(item.batches) for item in planned.contributions] == [1, 2, 1]


async def test_a_hand_written_record_of_an_unknown_input_stops_the_plan(
    tmp_path: Path, prepared: PreparedJob, planned: RecordedPlan
) -> None:
    with pytest.raises(RunError, match="nope"):
        await plan_job(
            prepared, tmp_path, PLAN_CONTEXT, PlanRequest(corrected=(build_corrected("nope"),))
        )
