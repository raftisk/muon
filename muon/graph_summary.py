"""What the graph holds, per universe and in total: the data behind `muon summary`."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import LiteralString

from muon.graph import GraphClient
from muon.ingestion.runner import Runner, UniverseCensus

COUNT_GRAPH_NODES: LiteralString = "MATCH (n) RETURN count(n) AS count"
COUNT_GRAPH_RELATIONSHIPS: LiteralString = "MATCH ()-[r]->() RETURN count(r) AS count"


@dataclass(frozen=True)
class UniverseSummary:
    """The counts of 1 universe. Its relationships count by their start node."""

    prefix: str
    node_count: int
    census: UniverseCensus

    @property
    def relationship_count(self) -> int:
        return sum(self.census.relationship_types.values())


@dataclass(frozen=True)
class GraphSummary:
    """The universes plus the whole graph, which also holds what no universe owns."""

    universes: tuple[UniverseSummary, ...]
    node_count: int
    relationship_count: int


async def count_graph(client: GraphClient) -> tuple[int, int]:
    """Return the number of nodes and of relationships in the whole graph."""
    nodes = await client.execute_read(COUNT_GRAPH_NODES)
    relationships = await client.execute_read(COUNT_GRAPH_RELATIONSHIPS)
    return int(nodes[0]["count"]), int(relationships[0]["count"])


async def summarize_graph(client: GraphClient, runners: Mapping[str, Runner]) -> GraphSummary:
    """Count each universe through its runner, in prefix order, then the whole graph."""
    universes = [
        UniverseSummary(prefix, await runner.count_universe_nodes(), await runner.count_universe())
        for prefix, runner in sorted(runners.items())
    ]
    node_count, relationship_count = await count_graph(client)
    return GraphSummary(tuple(universes), node_count, relationship_count)
