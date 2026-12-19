"""Runner: the only writer of graph data.

It writes the change sets of `changes.py` with fixed Cypher statements. Labels and
relationship types travel as parameters through dynamic labels (`$(...)`), with names from
the label materializer. A node merges on its key class label, the universe label and `id`,
and a relationship on (start, type, end). It also purges a universe in transactions of at
most `PURGE_BATCH_SIZE` nodes and counts what the universe holds.

`read_state` and `write_changes` are the read and write of the change sets of
`changes.py`. A write runs in transactions of `WRITE_CHUNK_SIZE` changes, nodes and
relationships created before anything is deleted, so a stopped write is finished by
computing the changes again.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any, LiteralString

from muon.graph import GraphClient, WriteSummary
from muon.ingestion.batch import GraphBatch
from muon.ingestion.changes import ChangeSet, RunScope, list_removal_candidates
from muon.ingestion.schema import ensure_id_constraints, ensure_name_index
from muon.ingestion.state import (
    FIELDS_PROPERTY,
    ID_PROPERTY,
    OWNERS_PROPERTY,
    UNIT_SEPARATOR,
    EdgeKey,
    EdgeState,
    GraphState,
    NodeKey,
    NodeState,
    Unit,
    is_same_value,
)
from muon.ontology.materializer import NAME_PROPERTY, LabelMaterializer

# The keys of a stub: a node with no other property is one.
STUB_KEYS = (ID_PROPERTY, NAME_PROPERTY)
PURGE_BATCH_SIZE = 10_000
READ_CHUNK_SIZE = 5_000
WRITE_CHUNK_SIZE = 5_000


@dataclass(frozen=True)
class UniverseCensus:
    """What a universe holds: nodes per label and relationships per type, sorted by name.

    A relationship counts by its start node, so one that ends outside the universe counts too.
    """

    labels: Mapping[str, int]
    relationship_types: Mapping[str, int]


@dataclass(frozen=True)
class RunReport:
    """Counters of one write, summed over its statements."""

    constraints_ensured: int
    nodes_created: int
    nodes_deleted: int
    relationships_created: int
    relationships_deleted: int
    labels_added: int
    labels_removed: int
    properties_set: int


PURGE_UNIVERSE: LiteralString = """
MATCH (n:$($universe))
WITH n LIMIT $batch_size
DETACH DELETE n
"""

COUNT_NODES: LiteralString = """
MATCH (n:$($universe))
RETURN count(n) AS count
"""

COUNT_LABELS: LiteralString = """
MATCH (n:$($universe))
UNWIND labels(n) AS label
RETURN label, count(*) AS count
"""

COUNT_RELATIONSHIP_TYPES: LiteralString = """
MATCH (:$($universe))-[r]->()
RETURN type(r) AS type, count(*) AS count
"""


# Row keys must match `build_key_rows`.
READ_KEYED_NODES: LiteralString = """
UNWIND $nodes AS row
MATCH (n:$([row.label, $universe]) {id: row.id})
RETURN row.label AS key_label, labels(n) AS labels, properties(n) AS properties
"""

READ_MARKED_NODES: LiteralString = """
MATCH (n:$($universe))
WHERE any(mark IN n._owners WHERE mark STARTS WITH $prefix)
RETURN labels(n) AS labels, properties(n) AS properties
"""

READ_MARKED_EDGES: LiteralString = """
MATCH (a:$($universe))-[r]->(b:$($universe))
WHERE any(mark IN r._owners WHERE mark STARTS WITH $prefix)
RETURN type(r) AS type, labels(a) AS start_labels, a.id AS start_id,
  labels(b) AS end_labels, b.id AS end_id, properties(r) AS properties
"""

# Row keys must match `build_edge_key_rows`. The match expands from the start node and
# filters the end: with both ends bound first, Neo4j reads the relationships of end nodes
# that hold tens of thousands of them, seconds per batch.
READ_LISTED_EDGES: LiteralString = """
UNWIND $edges AS row
MATCH (a:$([row.start_label, $universe]) {id: row.start_id})
MATCH (a)-[r:$(row.type)]->(b)
WHERE b.id = row.end_id AND row.end_label IN labels(b) AND $universe IN labels(b)
RETURN row.type AS type, row.start_label AS start_label, row.start_id AS start_id,
  row.end_label AS end_label, row.end_id AS end_id,
  [key IN keys(row.properties) WHERE r[key] IS NOT NULL | [key, r[key]]] AS properties
"""

READ_EDGE_STATES: LiteralString = """
UNWIND $edges AS row
MATCH (a:$([row.start_label, $universe]) {id: row.start_id})
MATCH (a)-[r:$(row.type)]->(b)
WHERE b.id = row.end_id AND row.end_label IN labels(b) AND $universe IN labels(b)
RETURN row.type AS type, row.start_label AS start_label, row.start_id AS start_id,
  row.end_label AS end_label, row.end_id AS end_id, properties(r) AS properties
"""

# Row keys must match `build_key_rows`.
READ_INCIDENT_EDGES: LiteralString = """
UNWIND $nodes AS row
MATCH (n:$([row.label, $universe]) {id: row.id})-[r]-(:$($universe))
WITH DISTINCT r, startNode(r) AS a, endNode(r) AS b
RETURN type(r) AS type, labels(a) AS start_labels, a.id AS start_id,
  labels(b) AS end_labels, b.id AS end_id, properties(r) AS properties
"""

LIST_NODE_MARKS: LiteralString = """
MATCH (n:$($universe))
UNWIND n._owners AS mark
WITH mark WHERE mark STARTS WITH $prefix
RETURN DISTINCT mark
"""

LIST_EDGE_MARKS: LiteralString = """
MATCH (:$($universe))-[r]->()
UNWIND r._owners AS mark
WITH mark WHERE mark STARTS WITH $prefix
RETURN DISTINCT mark
"""

# Row keys of the 6 statements below must match the row builders of `write_changes`. A
# `null` property value removes the property.
CREATE_NODES: LiteralString = """
UNWIND $rows AS row
MERGE (n:$(row.key_labels) {id: row.id})
SET n:$(row.labels), n += row.properties
"""

UPDATE_NODES: LiteralString = """
UNWIND $rows AS row
MATCH (n:$(row.key_labels) {id: row.id})
SET n:$(row.added), n += row.properties
REMOVE n:$(row.removed)
"""

CREATE_EDGES: LiteralString = """
UNWIND $rows AS row
MATCH (a:$([row.start_label, $universe]) {id: row.start_id})
MATCH (b:$([row.end_label, $universe]) {id: row.end_id})
MERGE (a)-[r:$(row.type)]->(b)
SET r += row.properties
"""

UPDATE_EDGES: LiteralString = """
UNWIND $rows AS row
MATCH (a:$([row.start_label, $universe]) {id: row.start_id})
MATCH (a)-[r:$(row.type)]->(b)
WHERE b.id = row.end_id AND row.end_label IN labels(b) AND $universe IN labels(b)
SET r += row.properties
"""

DELETE_EDGES: LiteralString = """
UNWIND $rows AS row
MATCH (a:$([row.start_label, $universe]) {id: row.start_id})
MATCH (a)-[r:$(row.type)]->(b)
WHERE b.id = row.end_id AND row.end_label IN labels(b) AND $universe IN labels(b)
DELETE r
"""

DELETE_NODES: LiteralString = """
UNWIND $rows AS row
MATCH (n:$(row.key_labels) {id: row.id})
DETACH DELETE n
"""


class Runner:
    """Writes batches of one universe through a `GraphClient` and purges that universe."""

    def __init__(self, client: GraphClient, materializer: LabelMaterializer) -> None:
        self.client = client
        self.materializer = materializer

    def check_universe(self, batch: GraphBatch) -> None:
        """Raise `ValueError` for a batch of another universe."""
        if batch.universe != self.materializer.universe_label:
            raise ValueError(
                f"Batch universe {batch.universe!r} does not match the ontology universe "
                f"{self.materializer.universe_label!r}"
            )

    async def read_state(self, desired: GraphState, scope: RunScope) -> GraphState:
        """Return the part of the graph a change computation needs.

        That is what the producer marked, the elements with the keys of `desired`, every
        relationship of the nodes that may be deleted and the ends of all of them.
        """
        nodes: dict[NodeKey, NodeState] = {}
        edges: dict[EdgeKey, EdgeState] = {}
        parameters = {
            "universe": self.materializer.universe_label,
            "prefix": f"{scope.producer}{UNIT_SEPARATOR}",
        }
        for record in await self.client.execute_read(READ_MARKED_NODES, parameters):
            state = self.build_node_state(record)
            key_label = self.materializer.find_key_label(state.labels)
            nodes[NodeKey(key_label, state.properties[ID_PROPERTY])] = state
        for record in await self.client.execute_read(READ_MARKED_EDGES, parameters):
            edges[self.build_labelled_edge_key(record)] = build_edge_state(record)
        for record in await self.read_in_chunks(
            READ_EDGE_STATES, "edges", build_edge_key_rows(desired.edges)
        ):
            edges[build_edge_key(record)] = build_edge_state(record)
        ends = {end for key in edges for end in (key.start, key.end)}
        await self.read_nodes(nodes, ends | desired.nodes.keys())

        expanded: set[NodeKey] = set()
        while True:
            current = GraphState(nodes=nodes, edges=edges)
            candidates = list_removal_candidates(current, desired, scope) - expanded
            if not candidates:
                return current
            expanded |= candidates
            for record in await self.read_in_chunks(
                READ_INCIDENT_EDGES, "nodes", build_key_rows(candidates)
            ):
                edges[self.build_labelled_edge_key(record)] = build_edge_state(record)
            await self.read_nodes(nodes, {end for key in edges for end in (key.start, key.end)})

    async def read_nodes(self, nodes: dict[NodeKey, NodeState], keys: Iterable[NodeKey]) -> None:
        """Add to `nodes` those of `keys` that it lacks and the graph holds."""
        rows = build_key_rows(set(keys) - nodes.keys())
        for record in await self.read_in_chunks(READ_KEYED_NODES, "nodes", rows):
            state = self.build_node_state(record)
            nodes[NodeKey(record["key_label"], state.properties[ID_PROPERTY])] = state

    async def read_in_chunks(
        self, query: LiteralString, name: str, rows: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for chunk in split_chunks(rows, READ_CHUNK_SIZE):
            parameters = {"universe": self.materializer.universe_label, name: chunk}
            records.extend(await self.client.execute_read(query, parameters))
        return records

    def build_node_state(self, record: Mapping[str, Any]) -> NodeState:
        """Read a node record. A label the ontology does not name is left out."""
        known = self.materializer.list_ontology_labels() | {self.materializer.universe_label}
        properties = dict(record["properties"])
        owners = properties.pop(OWNERS_PROPERTY, [])
        fields_ = properties.pop(FIELDS_PROPERTY, [])
        return NodeState(
            labels=tuple(sorted(known & set(record["labels"]))),
            properties=properties,
            owners=tuple(sorted(owners)),
            fields=tuple(sorted(fields_)),
        )

    def build_labelled_edge_key(self, record: Mapping[str, Any]) -> EdgeKey:
        start = NodeKey(
            self.materializer.find_key_label(record["start_labels"]), record["start_id"]
        )
        end = NodeKey(self.materializer.find_key_label(record["end_labels"]), record["end_id"])
        return EdgeKey(record["type"], start, end)

    async def list_units(self, producer: str) -> frozenset[str]:
        """Return the pages of the producer that mark a node or relationship of the universe."""
        parameters = {
            "universe": self.materializer.universe_label,
            "prefix": f"{producer}{UNIT_SEPARATOR}",
        }
        records = [
            *await self.client.execute_read(LIST_NODE_MARKS, parameters),
            *await self.client.execute_read(LIST_EDGE_MARKS, parameters),
        ]
        return frozenset(Unit.parse(record["mark"]).page for record in records)

    async def write_changes(
        self, changes: ChangeSet, on_chunk: Callable[[int, int], None] = lambda done, total: None
    ) -> RunReport:
        """Write `changes`, in transactions of at most `WRITE_CHUNK_SIZE` changes.

        `on_chunk(done, total)` is called after each transaction. The caller ensures the
        constraints of the classes first.
        """
        statements = [
            (query, chunk)
            for query, rows in build_change_statements(changes, self.materializer.universe_label)
            for chunk in split_chunks(rows, WRITE_CHUNK_SIZE)
        ]
        summaries: list[WriteSummary] = []
        for query, chunk in statements:
            parameters = {"universe": self.materializer.universe_label, "rows": chunk}
            summaries.append(await self.client.execute_write(query, parameters))
            on_chunk(len(summaries), len(statements))
        return summarize_run(summaries, constraints_ensured=0)

    async def ensure_constraints(self, class_iris: Iterable[str]) -> int:
        """Ensure the `id` constraint of each class, then the name index.

        Returns how many classes the constraints covered; the index is not counted.
        """
        count = await ensure_id_constraints(self.client, self.materializer, class_iris)
        await ensure_name_index(self.client)
        return count

    async def purge(self, batch_size: int = PURGE_BATCH_SIZE) -> WriteSummary:
        """Delete every node carrying the universe label, with its relationships.

        Each transaction deletes at most `batch_size` nodes, and the loop ends after a
        transaction that deletes none. An interrupted purge leaves part of the
        universe; running it again finishes the job. Constraints, indexes and the
        nodes of other universes stay. A relationship between a purged node and a
        node of another universe goes with the purged node.
        """
        parameters = {"universe": self.materializer.universe_label, "batch_size": batch_size}
        summaries: list[WriteSummary] = []
        while not summaries or summaries[-1].nodes_deleted > 0:
            summaries.append(await self.client.execute_write(PURGE_UNIVERSE, parameters))
        return add_summaries(summaries)

    async def count_universe_nodes(self) -> int:
        """Count the nodes of the universe, each once whatever its number of labels."""
        records = await self.client.execute_read(
            COUNT_NODES, {"universe": self.materializer.universe_label}
        )
        return int(records[0]["count"])

    async def count_universe(self) -> UniverseCensus:
        """Count the nodes per label and the relationships per type of the universe."""
        parameters = {"universe": self.materializer.universe_label}
        label_records = await self.client.execute_read(COUNT_LABELS, parameters)
        type_records = await self.client.execute_read(COUNT_RELATIONSHIP_TYPES, parameters)
        return UniverseCensus(
            labels={
                record["label"]: record["count"] for record in sort_records(label_records, "label")
            },
            relationship_types={
                record["type"]: record["count"] for record in sort_records(type_records, "type")
            },
        )


def split_chunks(rows: Sequence[Any], size: int) -> list[Sequence[Any]]:
    return [rows[start : start + size] for start in range(0, len(rows), size)]


def build_key_rows(keys: Iterable[NodeKey]) -> list[dict[str, str]]:
    return [{"label": key.label, "id": key.id} for key in sorted(keys)]


def build_edge_key_row(key: EdgeKey) -> dict[str, str]:
    return {
        "type": key.type,
        "start_label": key.start.label,
        "start_id": key.start.id,
        "end_label": key.end.label,
        "end_id": key.end.id,
    }


def build_edge_key_rows(keys: Iterable[EdgeKey]) -> list[dict[str, str]]:
    return [build_edge_key_row(key) for key in sorted(keys)]


def build_edge_key(record: Mapping[str, Any]) -> EdgeKey:
    return EdgeKey(
        record["type"],
        NodeKey(record["start_label"], record["start_id"]),
        NodeKey(record["end_label"], record["end_id"]),
    )


def build_edge_state(record: Mapping[str, Any]) -> EdgeState:
    properties = dict(record["properties"])
    owners = properties.pop(OWNERS_PROPERTY, [])
    return EdgeState(properties=properties, owners=tuple(sorted(owners)))


def mark_node(state: NodeState) -> dict[str, Any]:
    """Return the properties of a node as stored. An empty mark is `None`."""
    return {
        **state.properties,
        OWNERS_PROPERTY: list(state.owners) or None,
        FIELDS_PROPERTY: list(state.fields) or None,
    }


def mark_edge(state: EdgeState) -> dict[str, Any]:
    return {**state.properties, OWNERS_PROPERTY: list(state.owners) or None}


def list_set_properties(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Return the properties to set: the new and changed values and `None` for the gone."""
    changed = {
        name: value
        for name, value in after.items()
        if value is not None and not is_same_value(before.get(name), value)
    }
    gone = {
        name: None
        for name, value in before.items()
        if value is not None and after.get(name) is None
    }
    return {**changed, **gone}


def build_change_statements(
    changes: ChangeSet, universe: str
) -> list[tuple[LiteralString, list[dict[str, Any]]]]:
    """Pair each statement with its rows, in write order."""

    def build_node_row(key: NodeKey, **values: Any) -> dict[str, Any]:
        return {"key_labels": [key.label, universe], "id": key.id, **values}

    return [
        (
            CREATE_NODES,
            [
                build_node_row(
                    node.key,
                    labels=list(node.state.labels),
                    properties=list_set_properties({}, mark_node(node.state)),
                )
                for node in changes.node_creates
            ],
        ),
        (
            UPDATE_NODES,
            [
                build_node_row(
                    node.key,
                    added=sorted(set(node.after.labels) - set(node.before.labels)),
                    removed=sorted(set(node.before.labels) - set(node.after.labels)),
                    properties=list_set_properties(mark_node(node.before), mark_node(node.after)),
                )
                for node in changes.node_updates
            ],
        ),
        (
            CREATE_EDGES,
            [
                {
                    **build_edge_key_row(edge.key),
                    "properties": list_set_properties({}, mark_edge(edge.state)),
                }
                for edge in changes.edge_creates
            ],
        ),
        (
            UPDATE_EDGES,
            [
                {
                    **build_edge_key_row(edge.key),
                    "properties": list_set_properties(
                        mark_edge(edge.before), mark_edge(edge.after)
                    ),
                }
                for edge in changes.edge_updates
            ],
        ),
        (DELETE_EDGES, [build_edge_key_row(edge.key) for edge in changes.edge_deletes]),
        (DELETE_NODES, [build_node_row(node.key) for node in changes.node_deletes]),
    ]


def sort_records(records: Iterable[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    return sorted(records, key=lambda record: record[key])


def add_summaries(summaries: Iterable[WriteSummary]) -> WriteSummary:
    """Return the field-wise sum of the summaries."""
    summary_list = list(summaries)
    return WriteSummary(
        **{
            field.name: sum(getattr(summary, field.name) for summary in summary_list)
            for field in fields(WriteSummary)
        }
    )


def summarize_run(summaries: list[WriteSummary], constraints_ensured: int) -> RunReport:
    return RunReport(constraints_ensured=constraints_ensured, **asdict(add_summaries(summaries)))
