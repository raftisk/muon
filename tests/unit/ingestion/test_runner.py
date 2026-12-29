from dataclasses import replace
from pathlib import Path

import pytest

from muon.graph import WriteSummary
from muon.ingestion import runner
from muon.ingestion.batch import EdgeRecord, GraphBatch, NodeRecord
from muon.ingestion.changes import ChangeSet, NodeCreate
from muon.ingestion.runner import (
    PURGE_BATCH_SIZE,
    WRITE_CHUNK_SIZE,
    Runner,
)
from muon.ingestion.seed import read_abox
from muon.ingestion.state import NodeKey, NodeState
from muon.ontology.materializer import LabelMaterializer
from muon.ontology.model import load_ontology_model
from tests.fixtures.toy_ontology import TOY_UNIVERSE, copy_toy_ontology
from tests.unit.ingestion.recording_client import EMPTY_SUMMARY, RecordingGraphClient

TOY_SUMMARY = WriteSummary(
    nodes_created=1,
    nodes_deleted=2,
    relationships_created=3,
    relationships_deleted=4,
    labels_added=5,
    labels_removed=6,
    properties_set=7,
)
TOY = "https://w3id.org/muon/muontoy#"
TOY_GADGET = TOY + "ToyGadget"
TOY_WIDGET = TOY + "ToyWidget"
TOY_COLOR = TOY + "ToyColor"
TOY_HAS_COLOR = TOY + "hasColor"
TOY_PAIRS_WITH = TOY + "pairsWith"


@pytest.fixture(scope="module")
def toy_ontology_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return copy_toy_ontology(tmp_path_factory.mktemp("ontology"))


@pytest.fixture(scope="module")
def materializer(toy_ontology_dir: Path) -> LabelMaterializer:
    return LabelMaterializer(load_ontology_model(toy_ontology_dir, TOY_UNIVERSE))


@pytest.fixture(scope="module")
def toy_batch(materializer: LabelMaterializer, toy_ontology_dir: Path) -> GraphBatch:
    return read_abox(materializer.model, toy_ontology_dir)


def build_deleted_summary(nodes_deleted: int) -> WriteSummary:
    return replace(
        EMPTY_SUMMARY, nodes_deleted=nodes_deleted, relationships_deleted=nodes_deleted * 2
    )


async def test_purge_sends_the_universe_label_until_a_call_deletes_nothing(
    materializer: LabelMaterializer,
) -> None:
    summaries = [build_deleted_summary(count) for count in (3, 2, 0)]
    client = RecordingGraphClient(summaries=summaries)

    summary = await Runner(client, materializer).purge(batch_size=3)

    assert client.writes == [runner.PURGE_UNIVERSE] * 3
    assert client.batches == []
    assert client.write_parameters == [{"universe": TOY_UNIVERSE, "batch_size": 3}] * 3
    assert summary == build_deleted_summary(5)


async def test_purge_of_an_empty_universe_makes_one_call(materializer: LabelMaterializer) -> None:
    client = RecordingGraphClient()

    summary = await Runner(client, materializer).purge()

    assert client.writes == [runner.PURGE_UNIVERSE]
    assert client.write_parameters == [{"universe": TOY_UNIVERSE, "batch_size": PURGE_BATCH_SIZE}]
    assert summary == EMPTY_SUMMARY


def test_purge_statement_takes_the_label_and_size_as_parameters_and_keeps_the_schema() -> None:
    assert "$universe" in runner.PURGE_UNIVERSE
    assert "LIMIT $batch_size" in runner.PURGE_UNIVERSE
    assert "DROP" not in runner.PURGE_UNIVERSE
    assert "CONSTRAINT" not in runner.PURGE_UNIVERSE


def build_stub_batch() -> GraphBatch:
    """Return a batch that owns the gadget `alpha` and refers to the color `red` as a stub."""
    alpha = NodeRecord(
        class_iri=TOY_GADGET, id="alpha", name="Alpha", properties={TOY + "serial": 7}
    )
    red = NodeRecord(class_iri=TOY_COLOR, id="red", name="Red")
    has_color = EdgeRecord(
        property_iri=TOY_HAS_COLOR,
        start=alpha.node_ref,
        end=red.node_ref,
        properties={"shade": "dark", "tags": ("a", "b")},
    )
    return GraphBatch(
        universe=TOY_UNIVERSE,
        scope=frozenset({TOY_GADGET}),
        nodes=(alpha, red),
        edges=(has_color,),
    )


ALPHA = NodeRecord(class_iri=TOY_GADGET, id="alpha", name="Alpha").node_ref


async def test_ensure_constraints_returns_the_class_count(materializer: LabelMaterializer) -> None:
    client = RecordingGraphClient()

    ensured = await Runner(client, materializer).ensure_constraints(
        [TOY_GADGET, TOY_COLOR, TOY_GADGET]
    )

    assert ensured == 2
    assert any("id_unique_ToyGadget" in write for write in client.writes)
    assert any("id_unique_ToyColor" in write for write in client.writes)


async def test_count_universe_sorts_the_counts_by_name(materializer: LabelMaterializer) -> None:
    client = RecordingGraphClient(
        read_records=[
            [{"label": "ToyGadget", "count": 4}, {"label": "Entity", "count": 6}],
            [{"type": "PAIRS_WITH", "count": 2}, {"type": "HAS_COLOR", "count": 3}],
        ]
    )

    census = await Runner(client, materializer).count_universe()

    assert list(census.labels.items()) == [("Entity", 6), ("ToyGadget", 4)]
    assert list(census.relationship_types.items()) == [("HAS_COLOR", 3), ("PAIRS_WITH", 2)]
    assert client.reads == [
        (runner.COUNT_LABELS, {"universe": TOY_UNIVERSE}),
        (runner.COUNT_RELATIONSHIP_TYPES, {"universe": TOY_UNIVERSE}),
    ]


async def test_count_universe_of_an_empty_universe_is_empty(
    materializer: LabelMaterializer,
) -> None:
    census = await Runner(RecordingGraphClient(), materializer).count_universe()

    assert census.labels == {}
    assert census.relationship_types == {}


def test_add_summaries_sums_every_field() -> None:
    total = runner.add_summaries([TOY_SUMMARY, TOY_SUMMARY, EMPTY_SUMMARY])

    assert total == WriteSummary(
        nodes_created=2,
        nodes_deleted=4,
        relationships_created=6,
        relationships_deleted=8,
        labels_added=10,
        labels_removed=12,
        properties_set=14,
    )
    assert runner.add_summaries([]) == EMPTY_SUMMARY


@pytest.fixture(scope="module")
def key_materializer(toy_ontology_dir: Path) -> LabelMaterializer:
    return LabelMaterializer(load_ontology_model(toy_ontology_dir, TOY_UNIVERSE), ["ToyGadget"])


def test_a_batch_of_another_universe_raises(materializer: LabelMaterializer) -> None:
    other = GraphBatch(universe="pkmn", scope=frozenset(), nodes=(), edges=())

    with pytest.raises(ValueError, match="does not match"):
        Runner(RecordingGraphClient(), materializer).check_universe(other)


async def test_write_changes_reports_every_transaction(materializer: LabelMaterializer) -> None:
    count = WRITE_CHUNK_SIZE + 1
    changes = ChangeSet(
        node_creates=tuple(
            NodeCreate(
                key=NodeKey("ToyGadget", f"gadget-{number}"),
                state=NodeState(labels=("ToyGadget",), properties={}),
            )
            for number in range(count)
        )
    )
    reported: list[tuple[int, int]] = []
    plain_client = RecordingGraphClient()
    recording_client = RecordingGraphClient()

    await Runner(plain_client, materializer).write_changes(changes)
    await Runner(recording_client, materializer).write_changes(
        changes, lambda done, total: reported.append((done, total))
    )

    assert reported == [(1, 2), (2, 2)]
    assert recording_client.writes == plain_client.writes


async def test_count_universe_nodes_counts_a_node_once(materializer: LabelMaterializer) -> None:
    client = RecordingGraphClient(read_records=[[{"count": 12}]])

    count = await Runner(client, materializer).count_universe_nodes()

    assert count == 12
    assert client.reads == [(runner.COUNT_NODES, {"universe": TOY_UNIVERSE})]
