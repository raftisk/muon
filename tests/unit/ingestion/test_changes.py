"""The delete and merge rules, 1 test per case, on a graph held in memory."""

from collections.abc import Mapping
from pathlib import Path

import pytest

from muon.ingestion.batch import EdgeRecord, GraphBatch, NodeRecord, PropertyValue
from muon.ingestion.changes import (
    ChangeSet,
    ConflictError,
    Loss,
    RunScope,
    compute_changes,
    hash_changes,
    list_removal_candidates,
)
from muon.ingestion.state import (
    Contribution,
    EdgeKey,
    GraphState,
    NodeKey,
    NodeState,
    Unit,
    build_desired_state,
)
from muon.ontology.materializer import LabelMaterializer
from muon.ontology.model import load_ontology_model
from tests.fixtures.memory_graph import EMPTY_STATE, apply_in_memory
from tests.fixtures.toy_ontology import TOY_UNIVERSE, copy_toy_ontology

TOY = "https://w3id.org/muon/muontoy#"
SERIAL = TOY + "serial"
NICKNAME = TOY + "nickname"
HAS_COLOR = TOY + "hasColor"
PAIRS_WITH = TOY + "pairsWith"
PARSER = "bulbapedia-species"
OTHER = "bulbapedia-anime"
EXTRACTION = "extract-residue"


@pytest.fixture(scope="module")
def materializer(tmp_path_factory: pytest.TempPathFactory) -> LabelMaterializer:
    ontology_dir: Path = copy_toy_ontology(tmp_path_factory.mktemp("ontology"))
    return LabelMaterializer(load_ontology_model(ontology_dir, TOY_UNIVERSE))


def gadget(node_id: str, name: str = "", **properties: PropertyValue) -> NodeRecord:
    return NodeRecord(
        class_iri=TOY + "ToyGadget",
        id=node_id,
        name=name or node_id.title(),
        properties={TOY + key: value for key, value in properties.items()},
    )


def color(node_id: str, name: str = "") -> NodeRecord:
    return NodeRecord(class_iri=TOY + "ToyColor", id=node_id, name=name or node_id.title())


def edge(start: NodeRecord, end: NodeRecord, property_iri: str = HAS_COLOR) -> EdgeRecord:
    return EdgeRecord(property_iri=property_iri, start=start.node_ref, end=end.node_ref)


def page(
    producer: str,
    page_id: str,
    owned: tuple[NodeRecord, ...] = (),
    stubs: tuple[NodeRecord, ...] = (),
    edges: tuple[EdgeRecord, ...] = (),
) -> Contribution:
    owner_pass = build_batch(owned, ())
    refs = tuple(node.model_copy(update={"properties": {}}) for node in (*owned, *stubs))
    link_pass = build_batch((), refs, edges)
    return Contribution(unit=Unit(producer, page_id), batches=(owner_pass, link_pass))


def build_batch(
    owned: tuple[NodeRecord, ...],
    stubs: tuple[NodeRecord, ...],
    edges: tuple[EdgeRecord, ...] = (),
) -> GraphBatch:
    """Build 1 pass. A batch splits owners from stubs by class, so each pass holds 1 kind."""
    return GraphBatch(
        universe=TOY_UNIVERSE,
        scope=frozenset(node.class_iri for node in owned),
        nodes=(*owned, *stubs),
        edges=edges,
    )


class Graph:
    """A graph in memory that runs are planned and applied on."""

    def __init__(self, materializer: LabelMaterializer) -> None:
        self.materializer = materializer
        self.state = EMPTY_STATE

    def plan(
        self, producer: str, *pages: Contribution, replaced: tuple[str, ...] = ()
    ) -> ChangeSet:
        scope = RunScope(producer, frozenset(replaced or (item.unit.page for item in pages)))
        desired = build_desired_state(pages, self.materializer)
        return compute_changes(self.state, desired, scope)

    def run(self, producer: str, *pages: Contribution, replaced: tuple[str, ...] = ()) -> ChangeSet:
        changes = self.plan(producer, *pages, replaced=replaced)
        self.state = apply_in_memory(self.state, changes)
        return changes

    def node(self, node_id: str, label: str = "ToyGadget") -> NodeState:
        return self.state.nodes[NodeKey(label, node_id)]

    def ids(self) -> set[str]:
        return {key.id for key in self.state.nodes}

    def edge_ids(self) -> set[tuple[str, str]]:
        return {(key.start.id, key.end.id) for key in self.state.edges}


@pytest.fixture
def graph(materializer: LabelMaterializer) -> Graph:
    return Graph(materializer)


ALPHA = gadget("alpha", serial=1, nickname="Al")
BARE_ALPHA = gadget("alpha", serial=1)
RED = color("red")
ALPHA_PAGE = page(PARSER, "1", owned=(ALPHA,), stubs=(RED,), edges=(edge(ALPHA, RED),))


def read_properties(state: NodeState) -> Mapping[str, object]:
    return dict(state.properties)


# Scenario 1: run again with nothing changed.
def test_a_second_run_on_the_same_input_changes_nothing(graph: Graph) -> None:
    graph.run(PARSER, ALPHA_PAGE)

    assert graph.run(PARSER, ALPHA_PAGE).is_empty


def test_a_run_with_several_passes_is_complete_after_1_apply(graph: Graph) -> None:
    graph.run("seed", page("seed", "abox", owned=(RED,)))
    contribution = page(PARSER, "1", (ALPHA,), (color("red", "Rouge"),), (edge(ALPHA, RED),))

    graph.run(PARSER, contribution)

    assert graph.run(PARSER, contribution).is_empty
    assert graph.node("red", "ToyColor").properties["name"] == "Red"


# Scenario 2: another producer adds data, then the parser runs again.
def test_a_node_and_relationship_of_another_producer_stay(graph: Graph) -> None:
    graph.run(PARSER, ALPHA_PAGE)
    chunk = color("anime-note")
    graph.run(OTHER, page(OTHER, "9", (chunk,), (gadget("alpha"),), (edge(ALPHA, chunk),)))

    graph.run(PARSER, ALPHA_PAGE)

    assert "anime-note" in graph.ids()
    assert ("alpha", "anime-note") in graph.edge_ids()


def test_a_property_of_another_producer_keeps_its_value(graph: Graph) -> None:
    graph.run(PARSER, page(PARSER, "1", owned=(BARE_ALPHA,)))
    graph.run(OTHER, page(OTHER, "9", owned=(gadget("alpha", nickname="Sprite"),)))

    graph.run(PARSER, page(PARSER, "1", owned=(BARE_ALPHA,)))

    assert graph.node("alpha").properties["nickname"] == "Sprite"


def test_a_node_of_an_extraction_job_and_its_relationships_stay(graph: Graph) -> None:
    graph.run(PARSER, ALPHA_PAGE)
    found = gadget("evolution", serial=5)
    links = (edge(ALPHA, found, PAIRS_WITH), edge(found, ALPHA, PAIRS_WITH))
    graph.run(EXTRACTION, page(EXTRACTION, "1:a", (found,), (gadget("alpha"),), links))

    graph.run(PARSER, ALPHA_PAGE)

    assert {("alpha", "evolution"), ("evolution", "alpha")} <= graph.edge_ids()


def test_a_relationship_2_producers_list_stays_while_1_lists_it(graph: Graph) -> None:
    graph.run(PARSER, ALPHA_PAGE)
    graph.run(OTHER, page(OTHER, "9", stubs=(ALPHA, RED), edges=(edge(ALPHA, RED),)))

    graph.run(PARSER, page(PARSER, "1", owned=(ALPHA,)))

    assert ("alpha", "red") in graph.edge_ids()
    graph.run(OTHER, replaced=("9",))
    assert graph.edge_ids() == set()


def test_an_unmarked_property_of_an_unchanged_node_stays(graph: Graph) -> None:
    graph.run(PARSER, ALPHA_PAGE)
    key = NodeKey("ToyGadget", "alpha")
    node = graph.state.nodes[key]
    embedded = node.model_copy(update={"properties": {**node.properties, "embedding": [0.1]}})
    graph.state = GraphState(nodes={**graph.state.nodes, key: embedded}, edges=graph.state.edges)

    assert graph.run(PARSER, ALPHA_PAGE).is_empty
    assert graph.node("alpha").properties["embedding"] == [0.1]


# Scenario 3: a parser or a page changes.
def test_a_property_the_producer_no_longer_gives_goes(graph: Graph) -> None:
    graph.run(PARSER, ALPHA_PAGE)

    graph.run(PARSER, page(PARSER, "1", (BARE_ALPHA,), (RED,), (edge(ALPHA, RED),)))

    assert "nickname" not in graph.node("alpha").properties


def test_a_node_and_relationship_no_longer_produced_are_listed_and_go(graph: Graph) -> None:
    beta = gadget("beta")
    graph.run(PARSER, page(PARSER, "1", (ALPHA, beta), (RED,), (edge(ALPHA, RED),)))

    changes = graph.run(PARSER, page(PARSER, "1", owned=(ALPHA,)))

    assert {change.key.id for change in changes.node_deletes} == {"beta", "red"}
    assert [change.key.end.id for change in changes.edge_deletes] == ["red"]
    assert graph.ids() == {"alpha"}


def test_a_new_node_is_the_only_change_beside_unchanged_ones(graph: Graph) -> None:
    graph.run(PARSER, page(PARSER, "1", owned=(ALPHA,)))

    changes = graph.run(PARSER, page(PARSER, "1", owned=(gadget("new"), ALPHA)))

    assert [change.key.id for change in changes.node_creates] == ["new"]
    assert not changes.node_updates


def test_a_deleted_node_lists_what_other_producers_wrote_on_it(graph: Graph) -> None:
    graph.run(PARSER, page(PARSER, "1", owned=(BARE_ALPHA,)))
    graph.run(OTHER, page(OTHER, "9", owned=(gadget("alpha", nickname="Sprite"),)))
    graph.run("seed", page("seed", "abox", stubs=(ALPHA, RED), edges=(edge(ALPHA, RED),)))
    node = graph.node("alpha")
    sole = node.model_copy(update={"owners": (f"{PARSER}/1",)})
    graph.state = GraphState(
        nodes={**graph.state.nodes, NodeKey("ToyGadget", "alpha"): sole}, edges=graph.state.edges
    )

    changes = graph.run(PARSER, replaced=("1",))

    deleted = next(change for change in changes.node_deletes if change.key.id == "alpha")
    link = EdgeKey("HAS_COLOR", NodeKey("ToyGadget", "alpha"), NodeKey("ToyColor", "red"))
    assert deleted.losses == {
        OTHER: Loss(properties=("name", "nickname")),
        "seed": Loss(relationships=(link,)),
    }
    assert graph.ids() == set()


def test_an_owned_node_the_run_still_references_becomes_a_stub(graph: Graph) -> None:
    beta = gadget("beta", serial=2)
    link = edge(ALPHA, beta, PAIRS_WITH)
    graph.run(PARSER, page(PARSER, "1", (ALPHA,), (beta,), (link,)), page(PARSER, "2", (beta,)))

    graph.run(PARSER, page(PARSER, "1", (ALPHA,), (beta,), (link,)), replaced=("1", "2"))

    stub = graph.node("beta")
    assert (stub.owners, stub.fields) == ((), ())
    assert read_properties(stub) == {"id": "beta", "name": "Beta"}


# Scenario 4: a page is removed or renamed, or a run is limited.
def test_the_data_of_a_replaced_page_with_no_contribution_goes(graph: Graph) -> None:
    graph.run(PARSER, ALPHA_PAGE)

    graph.run(PARSER, replaced=("1",))

    assert graph.ids() == set()


def test_a_page_the_run_does_not_replace_keeps_its_data(graph: Graph) -> None:
    beta = gadget("beta")
    graph.run(PARSER, ALPHA_PAGE, page(PARSER, "2", owned=(beta,)))

    changes = graph.run(PARSER, page(PARSER, "2", owned=(beta,)))

    assert changes.is_empty


# Shared ownership and differences.
def test_a_node_2_pages_own_merges_and_stays_while_1_owns_it(graph: Graph) -> None:
    first = page(PARSER, "1", owned=(gadget("alpha", serial=1),))
    second = page(PARSER, "2", owned=(gadget("alpha", nickname="Al"),))
    graph.run(PARSER, first, second)
    assert graph.node("alpha").owners == (f"{PARSER}/1", f"{PARSER}/2")

    graph.run(PARSER, first, replaced=("1",))
    assert graph.node("alpha").properties["nickname"] == "Al"

    graph.run(PARSER, replaced=("1",))
    assert graph.node("alpha").owners == (f"{PARSER}/2",)


def test_a_source_value_beats_an_extraction_value_in_both_orders(graph: Graph) -> None:
    source = page(PARSER, "1", owned=(gadget("alpha", nickname="Source"),))
    job = page(EXTRACTION, "1:a", owned=(gadget("alpha", nickname="Guess"),))
    graph.run(EXTRACTION, job)

    changes = graph.run(PARSER, source)

    (difference,) = changes.differences
    assert (difference.kept, difference.dropped) == ("Source", "Guess")
    again = graph.run(EXTRACTION, job)
    assert again.is_empty
    assert [item.kept for item in again.differences] == ["Source"]
    graph.run(PARSER, page(PARSER, "1", owned=(gadget("alpha"),)))
    assert "nickname" not in graph.node("alpha").properties


@pytest.mark.parametrize("producer", [OTHER, PARSER])
def test_2_source_values_are_a_conflict(graph: Graph, producer: str) -> None:
    graph.run(PARSER, page(PARSER, "1", owned=(gadget("alpha", serial=1),)))
    clash = gadget("alpha", serial=2)

    with pytest.raises(ConflictError, match="serial"):
        if producer == PARSER:
            graph.plan(
                PARSER,
                page(PARSER, "1", owned=(gadget("alpha", serial=1),)),
                page(PARSER, "2", owned=(clash,)),
            )
        else:
            graph.plan(OTHER, page(OTHER, "9", owned=(clash,)))


def test_a_stub_goes_with_its_last_relationship(graph: Graph) -> None:
    graph.run(PARSER, ALPHA_PAGE)
    graph.run(OTHER, page(OTHER, "9", stubs=(ALPHA, RED), edges=(edge(ALPHA, RED),)))

    graph.run(PARSER, page(PARSER, "1", owned=(ALPHA,)))
    assert "red" in graph.ids()

    changes = graph.run(OTHER, replaced=("9",))
    assert [change.key.id for change in changes.node_deletes] == ["red"]


def test_removal_candidates_are_deleted_nodes_and_stubs_that_lose_a_relationship(
    graph: Graph, materializer: LabelMaterializer
) -> None:
    graph.run(PARSER, ALPHA_PAGE)
    scope = RunScope(PARSER, frozenset({"1"}))

    candidates = list_removal_candidates(graph.state, build_desired_state((), materializer), scope)

    assert candidates == {NodeKey("ToyGadget", "alpha"), NodeKey("ToyColor", "red")}


def test_2_contribution_orders_give_1_state(materializer: LabelMaterializer) -> None:
    pages = [
        ALPHA_PAGE,
        page(PARSER, "2", stubs=(ALPHA, color("red", "Crimson")), edges=(edge(ALPHA, RED),)),
        page(PARSER, "3", owned=(gadget("beta"),)),
    ]

    forward = build_desired_state(pages, materializer)
    backward = build_desired_state(reversed(pages), materializer)

    assert forward == backward
    scope = RunScope(PARSER, frozenset({"1", "2", "3"}))
    assert hash_changes(compute_changes(EMPTY_STATE, forward, scope)) == hash_changes(
        compute_changes(EMPTY_STATE, backward, scope)
    )
