from pathlib import Path

from muon.graph_summary import summarize_graph
from muon.ingestion.runner import Runner
from muon.ontology.materializer import LabelMaterializer
from muon.ontology.model import load_ontology_model
from tests.fixtures.toy_ontology import TOY_UNIVERSE, copy_toy_ontology
from tests.unit.ingestion.recording_client import RecordingGraphClient


async def test_summarize_graph_counts_each_universe_then_the_whole_graph(tmp_path: Path) -> None:
    ontology_dir = copy_toy_ontology(tmp_path / "ontology")
    materializer = LabelMaterializer(load_ontology_model(ontology_dir, TOY_UNIVERSE))
    client = RecordingGraphClient(
        read_records=[
            [{"count": 5}],
            [{"label": "ToyGadget", "count": 3}, {"label": TOY_UNIVERSE, "count": 5}],
            [{"type": "HAS_COLOR", "count": 4}, {"type": "PAIRS_WITH", "count": 1}],
            [{"count": 7}],
            [{"count": 9}],
        ]
    )

    summary = await summarize_graph(client, {TOY_UNIVERSE: Runner(client, materializer)})

    (universe,) = summary.universes
    assert universe.prefix == TOY_UNIVERSE
    assert universe.node_count == 5
    assert universe.relationship_count == 5
    assert dict(universe.census.labels) == {"ToyGadget": 3, TOY_UNIVERSE: 5}
    assert (summary.node_count, summary.relationship_count) == (7, 9)
