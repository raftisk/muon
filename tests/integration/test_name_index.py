import pytest

from muon.graph import Neo4jGraphClient
from muon.graph.indexes import ALIASES_FIELD, NAME_INDEX, NAME_INDEX_LABELS
from muon.ingestion.schema import ensure_name_index
from muon.retrieval.resolve import FETCH_LIMIT, LOOK_UP_NAMES, MIN_NAME_SCORE, build_name_query

pytestmark = pytest.mark.integration

SHOW_NAME_INDEX = "SHOW INDEXES YIELD name, state, labelsOrTypes, properties WHERE name = $name"
QUERY_NAMES = (
    "CALL db.index.fulltext.queryNodes($index, $text) YIELD node, score "
    "RETURN node.id AS id, score ORDER BY score DESC"
)
ALIAS_QUERY = "carchacrok"
ALIAS_OWNER_ID = "garchomp"


async def show_index(client: Neo4jGraphClient) -> list[dict[str, object]]:
    return await client.execute_read(SHOW_NAME_INDEX, {"name": NAME_INDEX})


async def test_index_covers_labels_and_properties(graph_client: Neo4jGraphClient) -> None:
    await ensure_name_index(graph_client)

    rows = await show_index(graph_client)

    assert len(rows) == 1
    assert set(rows[0]["labelsOrTypes"]) == set(NAME_INDEX_LABELS)
    assert ALIASES_FIELD in rows[0]["properties"]
    assert len(rows[0]["properties"]) == 2


async def test_second_call_changes_nothing(graph_client: Neo4jGraphClient) -> None:
    await ensure_name_index(graph_client)
    first = await show_index(graph_client)

    await ensure_name_index(graph_client)

    assert await show_index(graph_client) == first


async def test_alias_query_finds_owner(graph_client: Neo4jGraphClient) -> None:
    await ensure_name_index(graph_client)

    rows = await graph_client.execute_read(QUERY_NAMES, {"index": NAME_INDEX, "text": ALIAS_QUERY})

    assert ALIAS_OWNER_ID in {row["id"] for row in rows}


async def test_a_node_of_a_skipped_class_is_not_returned(
    graph_client: Neo4jGraphClient, run_id: str
) -> None:
    await ensure_name_index(graph_client)
    name = f"zzq{run_id}"
    # The nodes carry no universe label, so no other query of a universe finds them.
    await graph_client.execute_write(
        "CREATE (:MuonTest:Entity {run_id: $run_id, id: 'kept', name: $name}), "
        "(:MuonTest:Entity:MuonTestSkipped {run_id: $run_id, id: 'skipped', name: $name})",
        {"run_id": run_id, "name": name},
    )

    rows = await graph_client.execute_read(
        LOOK_UP_NAMES,
        {
            "queries": [{"position": 0, "text": build_name_query(name)}],
            "index": NAME_INDEX,
            "universe": "MuonTest",
            "skipped_labels": ["MuonTestSkipped"],
            "min_score": MIN_NAME_SCORE,
            "fetch_limit": FETCH_LIMIT,
        },
    )

    assert [row["node"].properties["id"] for row in rows] == ["kept"]
