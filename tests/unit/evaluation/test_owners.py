from pathlib import Path

import pytest

from muon.agent.routing import UniverseScope
from muon.evaluation.eval_scores import ScoredNode
from muon.evaluation.owners import (
    READ_END_OWNERS,
    READ_START_OWNERS,
    OwnerLookup,
    find_owners,
)
from muon.retrieval.evidence import NodeKey
from tests.unit.evaluation.fakes import (
    CHUNK_LABEL,
    build_chunk_key,
    build_owner_row,
    build_widget_key,
)
from tests.unit.retrieval.fakes import QueryGraphClient
from tests.unit.retrieval.scope import build_toy_scope

ENTRY_TOML = """
[[extraction]]
name = "color-fact"
source = "wiki"
pages = "widget"
sections = ["Colors"]
link = "hasColor"

[extraction.classes]
ToyColor = ["hue"]
"""
COLOR_KEY = NodeKey(label="ToyColor", id="red:1")


@pytest.fixture
async def scope(tmp_path: Path) -> UniverseScope:
    return await build_toy_scope(tmp_path, ENTRY_TOML)


def build_owner(widget_id: str) -> ScoredNode:
    return ScoredNode(key=build_widget_key(widget_id), name=widget_id)


async def test_a_chunk_belongs_to_what_it_describes(scope: UniverseScope) -> None:
    client = QueryGraphClient({READ_END_OWNERS: lambda _: [build_owner_row("c1", "a")]})

    lookup = await find_owners([build_chunk_key("c1")], scope, client)

    assert lookup == OwnerLookup({build_chunk_key("c1"): (build_owner("a"),)})
    ((_, parameters),) = client.reads
    assert parameters == {
        "ids": ["c1"],
        "label": CHUNK_LABEL,
        "universe": "muontoy",
        "type": "DESCRIBES",
    }


async def test_an_extracted_record_belongs_to_the_start_of_its_link(scope: UniverseScope) -> None:
    client = QueryGraphClient({READ_START_OWNERS: lambda _: [build_owner_row("red:1", "a")]})

    lookup = await find_owners([COLOR_KEY], scope, client)

    assert lookup.owners == {COLOR_KEY: (build_owner("a"),)}
    ((_, parameters),) = client.reads
    assert (parameters["label"], parameters["type"]) == ("ToyColor", "HAS_COLOR")


async def test_a_class_with_no_owner_edge_is_not_read(scope: UniverseScope) -> None:
    client = QueryGraphClient({})

    assert await find_owners([build_widget_key("a")], scope, client) == OwnerLookup()


async def test_a_node_with_no_owner_differs_from_a_missing_node(scope: UniverseScope) -> None:
    client = QueryGraphClient({READ_END_OWNERS: lambda _: [build_owner_row("c1", None)]})

    lookup = await find_owners([build_chunk_key("c1"), build_chunk_key("c2")], scope, client)

    assert lookup.owners == {}
    assert lookup.missing == {build_chunk_key("c2")}
