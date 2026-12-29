"""Plan and apply against the live Neo4j in `.env`.

Every test writes `muontoy` nodes only, and the shared `toy_runner` fixture purges that
universe afterwards. The Validator is a fake that accepts every batch.
"""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, LiteralString

import pytest

from muon.graph import GraphQueryError, Neo4jGraphClient, WriteSummary
from muon.ingestion.batch import EdgeRecord, GraphBatch, NodeRecord
from muon.ingestion.bulbapedia.ingest import PageRun, resolve_run_scope
from muon.ingestion.bulbapedia.pages import PagePin
from muon.ingestion.bulbapedia.runs import PageResult, PageStatus
from muon.ingestion.changes import RunScope
from muon.ingestion.plan import (
    ApplyContext,
    ApplyError,
    PlanContext,
    PlanHeader,
    apply_plan,
    build_plan_dir,
    plan_run,
)
from muon.ingestion.runner import Runner
from muon.ingestion.state import Contribution, Unit
from muon.validation import ValidationReport
from tests.fixtures.toy_ontology import TOY_UNIVERSE

pytestmark = pytest.mark.integration

TOY = "https://w3id.org/muon/muontoy#"
TOY_GADGET = TOY + "ToyGadget"
TOY_WIDGET = TOY + "ToyWidget"
TOY_COLOR = TOY + "ToyColor"
HAS_COLOR = TOY + "hasColor"
PRODUCER = "bulbapedia-move"

RED = NodeRecord(class_iri=TOY_COLOR, id="red", name="Red")

READ_NODE_IDS: LiteralString = "MATCH (n:$($universe)) RETURN n.id AS id"


class AcceptingValidator:
    async def validate(self, batch: GraphBatch) -> ValidationReport:
        return ValidationReport()


def build_page(page: int, *widget_ids: str) -> Contribution:
    """A page that owns 1 widget per id and links each to `RED`."""
    widgets = tuple(
        NodeRecord(class_iri=TOY_WIDGET, id=widget_id, name=widget_id) for widget_id in widget_ids
    )
    owners = GraphBatch(
        universe=TOY_UNIVERSE, scope=frozenset({TOY_WIDGET}), nodes=widgets, edges=()
    )
    links = GraphBatch(
        universe=TOY_UNIVERSE,
        scope=frozenset(),
        nodes=(*widgets, RED),
        edges=tuple(
            EdgeRecord(property_iri=HAS_COLOR, start=widget.node_ref, end=RED.node_ref)
            for widget in widgets
        ),
    )
    return Contribution(Unit(PRODUCER, str(page)), (owners, links))


@pytest.fixture
def context(toy_runner: Runner, graph_client: Neo4jGraphClient, tmp_path: Path) -> PlanContext:
    shapes_dir = tmp_path / "shapes"
    shapes_dir.mkdir()
    (shapes_dir / f"{TOY_UNIVERSE}.shacl.ttl").write_text("", encoding="utf-8")
    return PlanContext(
        client=graph_client,
        runner=toy_runner,
        validator=AcceptingValidator(),
        materializer=toy_runner.materializer,
        ontology_dir=tmp_path,
        universe=TOY_UNIVERSE,
        run_label="toy",
        root=tmp_path / "plans",
    )


async def plan(
    context: PlanContext,
    run_label: str,
    *pages: Contribution,
    scope: RunScope | None = None,
) -> PlanHeader:
    scope = scope or RunScope(PRODUCER, frozenset(page.unit.page for page in pages))
    return await plan_run(replace(context, run_label=run_label), pages, scope)


def build_apply_context(
    context: PlanContext, header: PlanHeader, runner: Runner | None = None
) -> ApplyContext:
    return ApplyContext(
        runner=runner or context.runner,
        materializer=context.materializer,
        ontology_dir=context.ontology_dir,
        plan_dir=build_plan_dir(context.root, header),
    )


async def apply(context: PlanContext, header: PlanHeader) -> None:
    await apply_plan(build_apply_context(context, header))


async def read_node_ids(client: Neo4jGraphClient) -> set[str]:
    records = await client.execute_read(READ_NODE_IDS, {"universe": TOY_UNIVERSE})
    return {record["id"] for record in records}


async def test_1_plan_and_1_apply_leave_an_empty_second_plan(
    toy_runner: Runner, context: PlanContext
) -> None:
    census_before = await toy_runner.count_universe()

    header = await plan(context, "first", build_page(1, "w1"))
    assert await toy_runner.count_universe() == census_before
    await apply(context, header)
    second = await plan(context, "second", build_page(1, "w1"))

    assert header.totals.nodes["ToyWidget"].added == 1
    assert (second.totals.nodes, second.totals.relationships) == ({}, {})


async def test_a_plan_made_before_another_write_is_refused(
    graph_client: Neo4jGraphClient, context: PlanContext
) -> None:
    stale = await plan(context, "stale", build_page(1, "w1"))
    await apply(context, await plan(context, "other", build_page(1, "w2")))

    with pytest.raises(ApplyError, match="the graph changed"):
        await apply(context, stale)

    assert await read_node_ids(graph_client) == {"w2", "red"}


class FailingClient:
    """The live client, except that its write number `failing_write` raises."""

    def __init__(self, client: Neo4jGraphClient, failing_write: int) -> None:
        self.client = client
        self.failing_write = failing_write
        self.writes = 0

    async def execute_read(
        self,
        query: LiteralString,
        parameters: Mapping[str, Any] | None = None,
        max_records: int | None = None,
    ) -> list[dict[str, Any]]:
        return await self.client.execute_read(query, parameters, max_records)

    async def execute_write(
        self, query: LiteralString, parameters: Mapping[str, Any] | None = None
    ) -> WriteSummary:
        if "UNWIND" in query:
            self.writes += 1
            if self.writes == self.failing_write:
                raise GraphQueryError("the write failed")
        return await self.client.execute_write(query, parameters)


async def test_a_half_written_apply_is_finished_by_a_new_plan(
    graph_client: Neo4jGraphClient, context: PlanContext
) -> None:
    header = await plan(context, "first", build_page(1, "w1"))
    # The 1st change statement creates the nodes and the 2nd the relationships.
    failing = Runner(FailingClient(graph_client, failing_write=2), context.materializer)

    with pytest.raises(GraphQueryError):
        await apply_plan(build_apply_context(context, header, failing))
    with pytest.raises(ApplyError):
        await apply(context, header)
    await apply(context, await plan(context, "again", build_page(1, "w1")))
    last = await plan(context, "last", build_page(1, "w1"))

    assert (last.totals.nodes, last.totals.relationships) == ({}, {})


def build_page_run(*results: tuple[int, PageStatus]) -> PageRun:
    pages = tuple(
        PageResult(title=str(page), page_id=page, revision_id=1, status=status, reason=None)
        for page, status in results
    )
    return PageRun("move", pages, ())


async def test_a_title_run_leaves_other_pages_and_a_failed_page_keeps_its_data(
    graph_client: Neo4jGraphClient, context: PlanContext
) -> None:
    pages = (build_page(1, "w1"), build_page(2, "w2"), build_page(3, "w3"))
    await apply(context, await plan(context, "first", *pages))

    titled = resolve_run_scope(build_page_run((1, PageStatus.PARSED)), (), ("1",), frozenset())
    await apply(context, await plan(context, "titled", build_page(1, "w1b"), scope=titled))
    assert await read_node_ids(graph_client) == {"w1b", "w2", "w3", "red"}

    pins = tuple(PagePin(title=str(n), page_id=n, revision_id=1, sha1="0" * 40) for n in (1, 2))
    full_run = build_page_run((1, PageStatus.PARSED), (2, PageStatus.FAILED))
    full = resolve_run_scope(full_run, pins, (), await context.runner.list_units(PRODUCER))
    header = await plan(context, "full", build_page(1, "w1b"), scope=full)
    await apply(context, header)

    # Page 3 is no longer pinned, so its data goes.
    assert header.totals.nodes["ToyWidget"].removed == 1
    assert await read_node_ids(graph_client) == {"w1b", "w2", "red"}
