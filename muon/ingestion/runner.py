"""Runner: the only writer of graph data.

Compiles a `GraphBatch` into fixed Cypher statements and writes them in one
transaction. Labels and relationship types travel as parameters through dynamic
labels (`$(...)`), with names from the label materializer. A node merges on its
key class label, the universe label and `id`, then takes its class labels; an edge
merges on (start, type, end) and carries its properties. A stub merges on the same key as a
node and is set on create only, so it never changes a node that exists. It also purges a universe in
transactions of at most `PURGE_BATCH_SIZE` nodes, counts what the universe holds and
lists the nodes of a class that are still stubs, those whose keys are `id` and `name` only.

In upsert mode, a batch with claims first deletes the edges it owns and no longer
lists. A claim row names an anchor, a relationship type and a direction; its
statement matches the edges there and deletes those missing from the row's `kept`
list. A claim that owns its other end also deletes the node at the other end of each
deleted edge, unless the batch lists that node as an owner record. Matching collects
the stale edges and nodes before any delete, so a node that 2 claims reach is tested
before it goes and deleted once. There is 1 statement per direction because Cypher
takes no relationship direction as a parameter.

`preview_deletes` reads what that prune would delete, with the same match and filter,
and writes nothing.

`read_state` and `write_changes` are the read and write of the change sets of
`changes.py`. A write runs in transactions of `WRITE_CHUNK_SIZE` changes, nodes and
relationships created before anything is deleted, so a stopped write is finished by
computing the changes again.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from enum import StrEnum
from typing import Any, Final, LiteralString

from pydantic import BaseModel, ConfigDict

from muon.graph import GraphClient, Statement, WriteSummary
from muon.ingestion.batch import ClaimDirection, GraphBatch, NodeRecord, NodeRef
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
    build_node_properties,
    build_stored_properties,
    is_same_value,
)
from muon.ontology.materializer import NAME_PROPERTY, LabelMaterializer

STUB_KEYS = (ID_PROPERTY, NAME_PROPERTY)
PURGE_BATCH_SIZE = 10_000
READ_CHUNK_SIZE = 5_000
WRITE_CHUNK_SIZE = 5_000


class WriteMode(StrEnum):
    """`upsert` merges and never deletes.

    `sync` treats the batch as the full truth for its scope: it also deletes the
    universe's scope nodes the batch does not list, and the relationships between
    2 scope nodes the batch does not list. A sync batch holds no stubs.
    """

    UPSERT = "upsert"
    SYNC = "sync"


@dataclass(frozen=True)
class UniverseCensus:
    """What a universe holds: nodes per label and relationships per type, sorted by name.

    A relationship counts by its start node, so one that ends outside the universe counts too.
    """

    labels: Mapping[str, int]
    relationship_types: Mapping[str, int]


@dataclass(frozen=True)
class RunReport:
    """Counters of one batch write, summed over its statements."""

    constraints_ensured: int
    nodes_created: int
    nodes_deleted: int
    relationships_created: int
    relationships_deleted: int
    labels_added: int
    labels_removed: int
    properties_set: int


# Parameter and row keys in these statements must match the builders below.
PRUNE_NODES: LiteralString = """
MATCH (n:$($universe))
WHERE any(label IN labels(n) WHERE label IN $scope_labels)
  AND NOT any(label IN labels(n) WHERE label IN $scope_labels AND n.id IN $ids_by_label[label])
DETACH DELETE n
"""

PRUNE_EDGES: LiteralString = """
MATCH (a:$($universe))-[r]->(b:$($universe))
WHERE any(label IN labels(a) WHERE label IN $scope_labels)
  AND any(label IN labels(b) WHERE label IN $scope_labels)
  AND NOT any(edge IN $edges WHERE edge.type = type(r)
    AND edge.start_label IN labels(a) AND edge.start_id = a.id
    AND edge.end_label IN labels(b) AND edge.end_id = b.id)
DELETE r
"""

# Row keys must match `build_claim_rows`. A stale edge is an edge at the claimed
# anchor that the batch does not list in `kept`.
PRUNE_CLAIMED_HEAD: LiteralString = """
UNWIND $claims AS claim
"""

PRUNE_CLAIMED_OUT_MATCH: LiteralString = """
MATCH (anchor:$([claim.anchor_label, $universe]) {id: claim.anchor_id})
  -[r:$(claim.type)]->(other:$($universe))
"""

PRUNE_CLAIMED_IN_MATCH: LiteralString = """
MATCH (anchor:$([claim.anchor_label, $universe]) {id: claim.anchor_id})
  <-[r:$(claim.type)]-(other:$($universe))
"""

PRUNE_CLAIMED_FILTER: LiteralString = """
WHERE (claim.other_label IS NULL OR claim.other_label IN labels(other))
  AND (claim.other_id_prefix IS NULL OR other.id STARTS WITH claim.other_id_prefix)
  AND NOT any(kept IN claim.kept WHERE kept.label IN labels(other) AND kept.id = other.id)
"""

# Whether the other end of a stale edge goes with it.
ORPHAN_CONDITION: LiteralString = (
    "claim.owns_other_end\n"
    "      AND NOT any(label IN labels(other)"
    " WHERE other.id IN coalesce($owner_ids_by_label[label], []))"
)

# The prune and the preview share the filter and the orphan condition; change them in 1 place.
PRUNE_CLAIMED_DELETE: LiteralString = (
    """WITH collect(DISTINCT r) AS stale_edges,
  collect(DISTINCT CASE
    WHEN """
    + ORPHAN_CONDITION
    + """
    THEN other
  END) AS orphans
FOREACH (stale_edge IN stale_edges | DELETE stale_edge)
FOREACH (orphan IN orphans | DETACH DELETE orphan)
"""
)

PREVIEW_CLAIMED_RETURN: LiteralString = (
    """RETURN type(r) AS type,
  labels(startNode(r)) AS start_labels, startNode(r).id AS start_id,
  labels(endNode(r)) AS end_labels, endNode(r).id AS end_id,
  CASE
    WHEN """
    + ORPHAN_CONDITION
    + """
    THEN {labels: labels(other), id: other.id}
  END AS orphan
"""
)

PRUNE_CLAIMED_OUT: LiteralString = (
    PRUNE_CLAIMED_HEAD + PRUNE_CLAIMED_OUT_MATCH + PRUNE_CLAIMED_FILTER + PRUNE_CLAIMED_DELETE
)

PRUNE_CLAIMED_IN: LiteralString = (
    PRUNE_CLAIMED_HEAD + PRUNE_CLAIMED_IN_MATCH + PRUNE_CLAIMED_FILTER + PRUNE_CLAIMED_DELETE
)

PREVIEW_CLAIMED_OUT: LiteralString = (
    PRUNE_CLAIMED_HEAD + PRUNE_CLAIMED_OUT_MATCH + PRUNE_CLAIMED_FILTER + PREVIEW_CLAIMED_RETURN
)

PREVIEW_CLAIMED_IN: LiteralString = (
    PRUNE_CLAIMED_HEAD + PRUNE_CLAIMED_IN_MATCH + PRUNE_CLAIMED_FILTER + PREVIEW_CLAIMED_RETURN
)

PRUNE_CLAIMED_BY_DIRECTION: Final[Mapping[ClaimDirection, LiteralString]] = {
    ClaimDirection.OUT: PRUNE_CLAIMED_OUT,
    ClaimDirection.IN: PRUNE_CLAIMED_IN,
}

PREVIEW_CLAIMED_BY_DIRECTION: Final[Mapping[ClaimDirection, LiteralString]] = {
    ClaimDirection.OUT: PREVIEW_CLAIMED_OUT,
    ClaimDirection.IN: PREVIEW_CLAIMED_IN,
}

MERGE_NODES_HEAD: LiteralString = """
UNWIND $nodes AS row
MERGE (n:$(row.key_labels) {id: row.id})
SET n:$(row.labels)
REMOVE n:$([label IN labels(n) WHERE label IN $class_labels AND NOT label IN row.labels])
"""

MERGE_NODES_SYNC: LiteralString = MERGE_NODES_HEAD + "SET n = row.properties\n"

MERGE_NODES_UPSERT: LiteralString = MERGE_NODES_HEAD + "SET n += row.properties\n"

# A stub never changes a node that exists: a reference by an ancestor class must
# not remove the owner's subclass label or overwrite its name.
MERGE_STUBS: LiteralString = """
UNWIND $stubs AS row
MERGE (n:$(row.key_labels) {id: row.id})
ON CREATE SET n:$(row.labels), n = row.properties
"""

MERGE_EDGES_HEAD: LiteralString = """
UNWIND $edges AS row
MATCH (a:$([row.start_label, $universe]) {id: row.start_id})
MATCH (b:$([row.end_label, $universe]) {id: row.end_id})
MERGE (a)-[r:$(row.type)]->(b)
"""

MERGE_EDGES_SYNC: LiteralString = MERGE_EDGES_HEAD + "SET r = row.properties\n"

MERGE_EDGES_UPSERT: LiteralString = MERGE_EDGES_HEAD + "SET r += row.properties\n"

PURGE_UNIVERSE: LiteralString = """
MATCH (n:$($universe))
WITH n LIMIT $batch_size
DETACH DELETE n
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

LIST_STUB_IDS: LiteralString = """
MATCH (n:$($label):$($universe))
WHERE all(key IN keys(n) WHERE key IN $stub_keys)
RETURN n.id AS id
ORDER BY id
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


class PreviewNode(BaseModel):
    """A node a claim prune would delete. `labels` is sorted."""

    model_config = ConfigDict(frozen=True)

    labels: tuple[str, ...]
    id: str


class PreviewEdge(BaseModel):
    """A relationship a claim prune would delete. Each tuple of labels is sorted."""

    model_config = ConfigDict(frozen=True)

    type: str
    start_labels: tuple[str, ...]
    start_id: str
    end_labels: tuple[str, ...]
    end_id: str


class DeletePreview(BaseModel):
    """What the claims of 1 batch would delete, each tuple sorted.

    `edges` are the claimed edges the batch no longer lists and `nodes` the other ends
    that go with them. A node is detach-deleted, so its remaining relationships go too
    and are not listed in `edges`.
    """

    model_config = ConfigDict(frozen=True)

    edges: tuple[PreviewEdge, ...] = ()
    nodes: tuple[PreviewNode, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.edges or self.nodes)


class Runner:
    """Writes batches of one universe through a `GraphClient` and purges that universe."""

    def __init__(self, client: GraphClient, materializer: LabelMaterializer) -> None:
        self.client = client
        self.materializer = materializer

    async def write(
        self, batch: GraphBatch, mode: WriteMode, should_ensure_constraints: bool = True
    ) -> RunReport:
        """Ensure the scope and stub class constraints, then write the batch in one transaction.

        A caller that ensured the constraints of every batch up front passes
        `should_ensure_constraints=False`; the report then counts 0 constraints.
        """
        self.check_universe(batch)
        if mode is WriteMode.SYNC and batch.stub_nodes:
            stub = batch.stub_nodes[0]
            raise ValueError(
                f"Sync mode takes no stubs: {stub.class_iri} {stub.id!r} is outside scope"
            )
        if mode is WriteMode.SYNC and batch.claims:
            claim = batch.claims[0]
            raise ValueError(
                f"Sync mode takes no claims: {claim.property_iri} at "
                f"{claim.anchor.class_iri} {claim.anchor.id!r}"
            )
        constraints_ensured = 0
        if should_ensure_constraints:
            stub_classes = {stub.class_iri for stub in batch.stub_nodes}
            constraints_ensured = await self.ensure_constraints(batch.scope | stub_classes)
        statements = build_statements(batch, mode, self.materializer)
        summaries = await self.client.execute_write_batch(statements)
        return summarize_run(summaries, constraints_ensured)

    def check_universe(self, batch: GraphBatch) -> None:
        """Raise `ValueError` for a batch of another universe."""
        if batch.universe != self.materializer.universe_label:
            raise ValueError(
                f"Batch universe {batch.universe!r} does not match the ontology universe "
                f"{self.materializer.universe_label!r}"
            )

    async def preview_deletes(self, batch: GraphBatch) -> DeletePreview:
        """Return what an upsert write of `batch` would delete, with reads only."""
        self.check_universe(batch)
        records: list[dict[str, Any]] = []
        for statement in build_preview_statements(batch, self.materializer):
            records.extend(await self.client.execute_read(statement.query, statement.parameters))
        return build_delete_preview(records)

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

    async def write_changes(self, changes: ChangeSet) -> RunReport:
        """Write `changes`, in transactions of at most `WRITE_CHUNK_SIZE` changes.

        The caller ensures the constraints of the classes first.
        """
        summaries: list[WriteSummary] = []
        for query, rows in build_change_statements(changes, self.materializer.universe_label):
            for chunk in split_chunks(rows, WRITE_CHUNK_SIZE):
                parameters = {"universe": self.materializer.universe_label, "rows": chunk}
                summaries.append(await self.client.execute_write(query, parameters))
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

    async def list_stub_ids(self, class_iris: Iterable[str]) -> Mapping[str, tuple[str, ...]]:
        """Return, per class label in sorted order, the sorted ids of the stubs of that class.

        A stub is a universe node with the class label whose keys are `id` and `name` only.
        A node of a subclass carries the label too, so it counts for its ancestors.
        """
        labels = sorted({self.materializer.map_class_label(class_iri) for class_iri in class_iris})
        stub_ids: dict[str, tuple[str, ...]] = {}
        for label in labels:
            parameters = {
                "label": label,
                "universe": self.materializer.universe_label,
                "stub_keys": list(STUB_KEYS),
            }
            records = await self.client.execute_read(LIST_STUB_IDS, parameters)
            stub_ids[label] = tuple(record["id"] for record in records)
        return stub_ids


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


def build_statements(
    batch: GraphBatch, mode: WriteMode, materializer: LabelMaterializer
) -> list[Statement]:
    """Return the statements of `mode` in run order, each with the parameters it uses."""
    universe = materializer.universe_label
    node_parameters = {
        "nodes": build_node_rows(batch.owner_nodes, materializer),
        "class_labels": sorted(materializer.list_ontology_labels()),
    }
    edge_rows = build_edge_rows(batch, materializer)
    edge_parameters = {"universe": universe, "edges": edge_rows}
    if mode is WriteMode.UPSERT:
        stub_statements = (
            [Statement(MERGE_STUBS, {"stubs": build_node_rows(batch.stub_nodes, materializer)})]
            if batch.stub_nodes
            else []
        )
        return [
            *build_prune_statements(batch, materializer),
            Statement(MERGE_NODES_UPSERT, node_parameters),
            *stub_statements,
            Statement(MERGE_EDGES_UPSERT, edge_parameters),
        ]

    scope_labels = sorted(materializer.map_class_label(class_iri) for class_iri in batch.scope)
    prune_nodes_parameters = {
        "universe": universe,
        "scope_labels": scope_labels,
        "ids_by_label": build_ids_by_label(batch, materializer),
    }
    prune_edges_parameters = {
        "universe": universe,
        "scope_labels": scope_labels,
        "edges": edge_rows,
    }
    return [
        Statement(PRUNE_NODES, prune_nodes_parameters),
        Statement(PRUNE_EDGES, prune_edges_parameters),
        Statement(MERGE_NODES_SYNC, node_parameters),
        Statement(MERGE_EDGES_SYNC, edge_parameters),
    ]


def build_prune_statements(batch: GraphBatch, materializer: LabelMaterializer) -> list[Statement]:
    """Return the claim prune of each direction that has claims, `out` first."""
    return build_claim_statements(batch, materializer, PRUNE_CLAIMED_BY_DIRECTION)


def build_preview_statements(batch: GraphBatch, materializer: LabelMaterializer) -> list[Statement]:
    """Return the reads that list what `build_prune_statements` would delete."""
    return build_claim_statements(batch, materializer, PREVIEW_CLAIMED_BY_DIRECTION)


def build_claim_statements(
    batch: GraphBatch,
    materializer: LabelMaterializer,
    queries: Mapping[ClaimDirection, LiteralString],
) -> list[Statement]:
    """Pair the query of each direction that has claims with its parameters, `out` first."""
    parameters = {
        "universe": materializer.universe_label,
        "owner_ids_by_label": build_ids_by_label(batch, materializer),
    }
    statements: list[Statement] = []
    for direction, query in queries.items():
        claim_rows = build_claim_rows(batch, materializer, direction)
        if claim_rows:
            statements.append(Statement(query, {**parameters, "claims": claim_rows}))
    return statements


def build_claim_rows(
    batch: GraphBatch, materializer: LabelMaterializer, direction: ClaimDirection
) -> list[dict[str, Any]]:
    """Return one row per claim of `direction`, in claim order.

    `kept` lists the other ends of the batch's own edges that the claim matches: same
    property, anchor at the claimed end and, when the claim names a class, an other
    end that carries that class label and, when the claim has an id prefix, an id that
    starts with it.
    """
    other_ends = index_other_ends(batch, direction)
    rows: list[dict[str, Any]] = []
    for claim in batch.claims:
        if claim.direction is not direction:
            continue
        other_label = (
            materializer.map_class_label(claim.other_class_iri) if claim.other_class_iri else None
        )
        kept_ends = other_ends.get((claim.property_iri, claim.anchor), [])
        rows.append(
            {
                "anchor_label": materializer.map_key_label(claim.anchor.class_iri),
                "anchor_id": claim.anchor.id,
                "type": materializer.map_relationship_type(claim.property_iri),
                "other_label": other_label,
                "other_id_prefix": claim.other_end_id_prefix,
                "owns_other_end": claim.owns_other_end,
                "kept": [
                    {"label": materializer.map_key_label(end.class_iri), "id": end.id}
                    for end in kept_ends
                    if (
                        other_label is None
                        or other_label in materializer.map_class_labels(end.class_iri)
                    )
                    and (
                        claim.other_end_id_prefix is None
                        or end.id.startswith(claim.other_end_id_prefix)
                    )
                ],
            }
        )
    return rows


def index_other_ends(
    batch: GraphBatch, direction: ClaimDirection
) -> dict[tuple[str, NodeRef], list[NodeRef]]:
    """Map (property IRI, anchor) to the other ends of the batch edges, in edge order."""
    other_ends: dict[tuple[str, NodeRef], list[NodeRef]] = {}
    for edge in batch.edges:
        anchor, other = (
            (edge.start, edge.end) if direction is ClaimDirection.OUT else (edge.end, edge.start)
        )
        other_ends.setdefault((edge.property_iri, anchor), []).append(other)
    return other_ends


def build_delete_preview(records: Iterable[Mapping[str, Any]]) -> DeletePreview:
    """Merge preview records, so an edge or node that 2 claims reach is listed once."""
    edges: dict[tuple[str, tuple[str, ...], str, tuple[str, ...], str], PreviewEdge] = {}
    nodes: dict[tuple[tuple[str, ...], str], PreviewNode] = {}
    for record in records:
        edge = PreviewEdge(
            type=record["type"],
            start_labels=tuple(sorted(record["start_labels"])),
            start_id=record["start_id"],
            end_labels=tuple(sorted(record["end_labels"])),
            end_id=record["end_id"],
        )
        edge_key = (edge.type, edge.start_labels, edge.start_id, edge.end_labels, edge.end_id)
        edges[edge_key] = edge
        orphan = record["orphan"]
        if orphan is not None:
            node = PreviewNode(labels=tuple(sorted(orphan["labels"])), id=orphan["id"])
            nodes[(node.labels, node.id)] = node
    return DeletePreview(
        edges=tuple(edges[key] for key in sorted(edges)),
        nodes=tuple(nodes[key] for key in sorted(nodes)),
    )


def build_node_rows(
    nodes: Sequence[NodeRecord], materializer: LabelMaterializer
) -> list[dict[str, Any]]:
    return [
        {
            "key_labels": [
                materializer.map_key_label(node.class_iri),
                materializer.universe_label,
            ],
            "labels": list(materializer.map_class_labels(node.class_iri)),
            "id": node.id,
            "properties": build_node_properties(node, materializer),
        }
        for node in nodes
    ]


def build_edge_rows(batch: GraphBatch, materializer: LabelMaterializer) -> list[dict[str, Any]]:
    return [
        {
            "type": materializer.map_relationship_type(edge.property_iri),
            "start_label": materializer.map_key_label(edge.start.class_iri),
            "start_id": edge.start.id,
            "end_label": materializer.map_key_label(edge.end.class_iri),
            "end_id": edge.end.id,
            "properties": build_stored_properties(edge.properties),
        }
        for edge in batch.edges
    ]


def build_ids_by_label(batch: GraphBatch, materializer: LabelMaterializer) -> dict[str, list[str]]:
    """Map every scope label to the ids the batch lists, so no scope label is missing."""
    ids_by_label: dict[str, list[str]] = {
        materializer.map_class_label(class_iri): [] for class_iri in batch.scope
    }
    for node in batch.owner_nodes:
        ids_by_label[materializer.map_class_label(node.class_iri)].append(node.id)
    return ids_by_label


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
