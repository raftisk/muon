"""Planning and applying against a fake graph client: the plan files and the gates."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from muon.ingestion.batch import EdgeRecord, GraphBatch, NodeRecord
from muon.ingestion.changes import RunScope
from muon.ingestion.plan import (
    CENSUS_STAGE,
    CHANGES_FILE_NAME,
    LOAD_STAGE,
    PLAN_FILE_NAME,
    READ_STAGE,
    VALIDATE_STAGE,
    WRITE_PLAN_STAGE,
    WRITE_STAGE,
    ApplyContext,
    ApplyError,
    PlanContext,
    PlanError,
    PlanHeader,
    PlanProgress,
    apply_plan,
    build_plan_dir,
    plan_run,
    read_contribution,
    read_plan_header,
)
from muon.ingestion.policy import WritePolicy
from muon.ingestion.runner import CREATE_EDGES, CREATE_NODES, Runner
from muon.ingestion.state import Contribution, Unit
from muon.ontology.materializer import LabelMaterializer
from muon.ontology.model import load_ontology_model
from muon.validation import ValidationReport, Violation
from tests.fixtures.toy_ontology import TOY_UNIVERSE, copy_toy_ontology
from tests.unit.ingestion.recording_client import RecordingGraphClient

TOY = "https://w3id.org/muon/muontoy#"
TOY_GADGET = TOY + "ToyGadget"
TOY_COLOR = TOY + "ToyColor"
HAS_COLOR = TOY + "hasColor"
PRODUCER = "bulbapedia-species"
REJECTED_ID = "bad"

RED = NodeRecord(class_iri=TOY_COLOR, id="red", name="Red")
# A policy that owns nothing, so every batch with a scope breaks it.
EMPTY_POLICY = WritePolicy(
    job="toy_job",
    owned_classes=frozenset(),
    owner_properties=frozenset(),
    required_owner_properties=frozenset(),
    edge_properties=frozenset(),
)


class RejectingValidator:
    """Rejects every batch whose first node has the id `REJECTED_ID`."""

    async def validate(self, batch: GraphBatch) -> ValidationReport:
        if batch.nodes[0].id != REJECTED_ID:
            return ValidationReport()
        return ValidationReport(violations=(Violation(rule_id="S1", message="no number"),))


def build_contribution(page: str, node_id: str, policy: WritePolicy | None = None) -> Contribution:
    gadget = NodeRecord(
        class_iri=TOY_GADGET, id=node_id, name=node_id, properties={TOY + "serial": 7}
    )
    owners = GraphBatch(
        universe=TOY_UNIVERSE, scope=frozenset({TOY_GADGET}), nodes=(gadget,), edges=()
    )
    links = GraphBatch(
        universe=TOY_UNIVERSE,
        scope=frozenset(),
        nodes=(gadget.model_copy(update={"properties": {}}), RED),
        edges=(EdgeRecord(property_iri=HAS_COLOR, start=gadget.node_ref, end=RED.node_ref),),
    )
    return Contribution(Unit(PRODUCER, page), (owners, links), policy)


@pytest.fixture
def ontology_dir(tmp_path: Path) -> Path:
    directory = copy_toy_ontology(tmp_path / "ontology")
    shapes_dir = directory / "shapes"
    shapes_dir.mkdir()
    (shapes_dir / f"{TOY_UNIVERSE}.shacl.ttl").write_text("", encoding="utf-8")
    return directory


def build_runner(client: RecordingGraphClient, ontology_dir: Path) -> Runner:
    model = load_ontology_model(ontology_dir, TOY_UNIVERSE)
    return Runner(client, LabelMaterializer(model))


@pytest.fixture
def context(tmp_path: Path, ontology_dir: Path) -> PlanContext:
    client = RecordingGraphClient()
    runner = build_runner(client, ontology_dir)
    return PlanContext(
        client=client,
        runner=runner,
        validator=RejectingValidator(),
        materializer=runner.materializer,
        ontology_dir=ontology_dir,
        universe=TOY_UNIVERSE,
        run_label="toy",
        root=tmp_path / "plans",
    )


async def plan(context: PlanContext, *contributions: Contribution) -> PlanHeader:
    scope = RunScope(PRODUCER, frozenset(item.unit.page for item in contributions))
    return await plan_run(context, contributions, scope)


def build_apply_context(
    context: PlanContext, header: PlanHeader, client: RecordingGraphClient
) -> ApplyContext:
    runner = build_runner(client, context.ontology_dir)
    return ApplyContext(
        runner=runner,
        materializer=runner.materializer,
        ontology_dir=context.ontology_dir,
        plan_dir=build_plan_dir(context.root, header),
    )


async def test_a_plan_writes_its_folder_and_nothing_to_the_graph(context: PlanContext) -> None:
    contribution = build_contribution("1", "alpha")

    header = await plan(context, contribution)

    plan_dir = build_plan_dir(context.root, header)
    lines = (plan_dir / CHANGES_FILE_NAME).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["kind"] for line in lines] == [
        "node_creates",
        "node_creates",
        "edge_creates",
    ]
    assert read_plan_header(plan_dir) == header
    assert read_contribution(plan_dir, 1) == contribution
    assert header.totals.nodes["ToyGadget"].added == 1
    assert header.totals.relationships["HAS_COLOR"].added == 1
    assert header.totals.properties["ToyGadget"].added == 2
    assert isinstance(context.client, RecordingGraphClient)
    assert context.client.calls == []


@pytest.mark.parametrize(
    "rejected",
    [build_contribution("2", REJECTED_ID), build_contribution("2", "beta", EMPTY_POLICY)],
    ids=["validator", "policy"],
)
async def test_a_rejected_page_is_left_out_of_the_run(
    context: PlanContext, rejected: Contribution
) -> None:
    header = await plan(context, build_contribution("1", "alpha"), rejected)

    assert header.replaced == ("1",)
    assert header.units == 1
    assert [rejection.page for rejection in header.rejected] == ["2"]


async def test_a_plan_reports_its_stages_in_order(context: PlanContext) -> None:
    events: list[PlanProgress] = []
    recording = replace(context, on_progress=events.append)

    await plan(recording, build_contribution("1", "alpha"), build_contribution("2", "beta"))

    stages = list(dict.fromkeys(event.stage for event in events))
    assert stages == [VALIDATE_STAGE, READ_STAGE, WRITE_PLAN_STAGE]
    for stage in (VALIDATE_STAGE, WRITE_PLAN_STAGE):
        last = [event for event in events if event.stage == stage][-1]
        assert last.done == last.total == 2


async def test_apply_writes_the_changes_of_an_unchanged_graph(context: PlanContext) -> None:
    header = await plan(context, build_contribution("1", "alpha"))
    client = RecordingGraphClient()

    await apply_plan(build_apply_context(context, header, client))

    assert [query for query in client.writes if query in (CREATE_NODES, CREATE_EDGES)] == [
        CREATE_NODES,
        CREATE_EDGES,
    ]


async def test_apply_reports_its_stages_in_order(context: PlanContext) -> None:
    header = await plan(context, build_contribution("1", "alpha"))
    events: list[PlanProgress] = []
    apply_context = replace(
        build_apply_context(context, header, RecordingGraphClient()), on_progress=events.append
    )

    await apply_plan(apply_context)

    stages = list(dict.fromkeys(event.stage for event in events))
    assert stages == [LOAD_STAGE, READ_STAGE, WRITE_STAGE, CENSUS_STAGE]
    writes = [event for event in events if event.stage == WRITE_STAGE]
    assert writes[-1].done == writes[-1].total


async def test_apply_refuses_a_plan_that_the_graph_no_longer_gives(
    context: PlanContext,
) -> None:
    header = await plan(context, build_contribution("1", "alpha"))
    stored = {
        "labels": ["ToyColor", "Concept", "Entity", TOY_UNIVERSE],
        "properties": {"id": "red", "name": "Red", "_owners": [f"{PRODUCER}/1"]},
    }
    client = RecordingGraphClient(read_records=[[stored]])
    events: list[PlanProgress] = []
    apply_context = replace(build_apply_context(context, header, client), on_progress=events.append)

    with pytest.raises(ApplyError, match="the graph changed"):
        await apply_plan(apply_context)

    assert client.calls == []
    assert {event.stage for event in events} == {LOAD_STAGE, READ_STAGE}


async def test_apply_refuses_a_plan_made_with_other_shapes(context: PlanContext) -> None:
    header = await plan(context, build_contribution("1", "alpha"))
    shapes = context.ontology_dir / "shapes" / f"{TOY_UNIVERSE}.shacl.ttl"
    shapes.write_text("# changed\n", encoding="utf-8")

    with pytest.raises(ApplyError, match="shapes changed"):
        await apply_plan(build_apply_context(context, header, RecordingGraphClient()))


def test_a_folder_without_a_plan_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(PlanError, match=PLAN_FILE_NAME):
        read_plan_header(tmp_path)
