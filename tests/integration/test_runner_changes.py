"""The read and write of change sets, against the live Neo4j in `.env`.

Every test writes `muontoy` nodes only, and the shared `toy_runner` fixture purges that
universe afterwards.
"""

from pathlib import Path

import pytest

from muon.graph import Neo4jGraphClient
from muon.ingestion.batch import EdgeRecord, GraphBatch, NodeRecord
from muon.ingestion.changes import ChangeSet, RunScope, compute_changes
from muon.ingestion.runner import Runner
from muon.ingestion.seed import seed_universe
from muon.ingestion.state import (
    Contribution,
    NodeKey,
    Unit,
    build_desired_state,
)
from tests.fixtures.toy_ontology import TOY_UNIVERSE

pytestmark = pytest.mark.integration

TOY = "https://w3id.org/muon/muontoy#"
TOY_GADGET = TOY + "ToyGadget"
TOY_WIDGET = TOY + "ToyWidget"
TOY_COLOR = TOY + "ToyColor"
HAS_COLOR = TOY + "hasColor"
SERIAL = TOY + "serial"
NICKNAME = TOY + "nickname"
PARSER = "bulbapedia-species"
OTHER = "bulbapedia-anime"

RED = NodeRecord(class_iri=TOY_COLOR, id="red", name="Red")
BLUE = NodeRecord(class_iri=TOY_COLOR, id="blue", name="Blue")


def build_page(
    producer: str, widget: NodeRecord, colors: tuple[NodeRecord, ...] = ()
) -> Contribution:
    """A widget page: 1 batch with the widget and 1 that links it to `colors`."""
    owners = GraphBatch(
        universe=TOY_UNIVERSE, scope=frozenset({widget.class_iri}), nodes=(widget,), edges=()
    )
    links = GraphBatch(
        universe=TOY_UNIVERSE,
        scope=frozenset(),
        nodes=(widget.model_copy(update={"properties": {}}), *colors),
        edges=tuple(
            EdgeRecord(property_iri=HAS_COLOR, start=widget.node_ref, end=color.node_ref)
            for color in colors
        ),
    )
    return Contribution(unit=Unit(producer, "1"), batches=(owners, links))


def build_widget(**properties: str | int) -> NodeRecord:
    return NodeRecord(
        class_iri=TOY_WIDGET,
        id="alpha",
        name="Alpha",
        properties={TOY + name: value for name, value in properties.items()},
    )


async def plan(runner: Runner, page: Contribution) -> ChangeSet:
    scope = RunScope(page.unit.producer, frozenset({page.unit.page}))
    desired = build_desired_state([page], runner.materializer)
    return compute_changes(await runner.read_state(desired, scope), desired, scope)


async def run(runner: Runner, page: Contribution) -> ChangeSet:
    changes = await plan(runner, page)
    await runner.write_changes(changes)
    return changes


async def test_a_written_page_reads_back_as_no_change(toy_runner: Runner) -> None:
    page = build_page(PARSER, build_widget(serial=1, nickname="Al"), (RED,))

    changes = await run(toy_runner, page)

    assert len(changes.node_creates) == 2
    assert (await plan(toy_runner, page)).is_empty
    assert await toy_runner.list_units(PARSER) == {"1"}


async def test_a_removed_property_and_relationship_go_and_others_stay(
    toy_runner: Runner,
) -> None:
    await run(toy_runner, build_page(PARSER, build_widget(serial=0), (RED,)))
    await run(toy_runner, build_page(OTHER, build_widget(nickname="Al"), (BLUE,)))

    changes = await run(toy_runner, build_page(PARSER, build_widget()))

    assert [change.key.id for change in changes.node_deletes] == ["red"]
    scope = RunScope(OTHER, frozenset({"1"}))
    desired = build_desired_state([], toy_runner.materializer)
    state = await toy_runner.read_state(desired, scope)
    widget = state.nodes[NodeKey("ToyWidget", "alpha")]
    assert widget.labels == ("Entity", "Object", "ToyGadget", "ToyWidget", "muontoy")
    assert widget.properties == {"id": "alpha", "name": "Alpha", "nickname": "Al"}
    assert [(key.start.id, key.end.id) for key in state.edges] == [("alpha", "blue")]
    assert (
        await plan(toy_runner, build_page(OTHER, build_widget(nickname="Al"), (BLUE,)))
    ).is_empty


async def test_removing_a_page_leaves_the_universe_as_it_was(toy_runner: Runner) -> None:
    await run(toy_runner, build_page(PARSER, build_widget(serial=1), (RED,)))
    scope = RunScope(PARSER, frozenset({"1"}))
    desired = build_desired_state([], toy_runner.materializer)

    changes = compute_changes(await toy_runner.read_state(desired, scope), desired, scope)
    await toy_runner.write_changes(changes)

    census = await toy_runner.count_universe()
    assert (census.labels, census.relationship_types) == ({}, {})


async def test_a_seed_keeps_what_another_producer_set_on_an_abox_node(
    toy_runner: Runner, graph_client: Neo4jGraphClient, tmp_path: Path
) -> None:
    await seed_universe(graph_client, tmp_path, TOY_UNIVERSE, ())
    await graph_client.execute_write(
        "MATCH (n:$($universe):ToyColor) SET n.note = 'kept', n._fields = n._fields + 'other|note'",
        {"universe": TOY_UNIVERSE},
    )

    report = await seed_universe(graph_client, tmp_path, TOY_UNIVERSE, ())

    records = await graph_client.execute_read(
        "MATCH (n:$($universe):ToyColor) RETURN n.note AS note", {"universe": TOY_UNIVERSE}
    )
    assert records
    assert {record["note"] for record in records} == {"kept"}
    assert (report.properties_set, report.nodes_created, report.nodes_deleted) == (0, 0, 0)
