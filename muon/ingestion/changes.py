"""The delete and merge rules: what a run changes, from the current and the wanted state.

For 1 producer and the pages it replaces:
- A mark of a replaced unit that the run no longer wants is removed, and an element with
  no owner left is deleted. An owned node that the run still references becomes a stub.
- A property goes when this producer alone wrote it and no longer produces it.
- A source value beats an extraction value and is listed as a difference. 2 source
  values, or 2 extraction values, raise `ConflictError`.
- A stub goes when it has no relationship left.

The current state must hold every relationship of the nodes `list_removal_candidates`
returns. Nothing here reads or writes the graph.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from muon.ingestion.state import (
    FIELD_SEPARATOR,
    ID_PROPERTY,
    ConflictError,
    EdgeKey,
    EdgeState,
    GraphState,
    NodeKey,
    NodeState,
    StateModel,
    Unit,
    format_field,
    is_extraction,
    is_same_value,
    merge_stubs,
)

__all__ = [
    "ChangeSet",
    "ConflictError",
    "RunScope",
    "compute_changes",
    "hash_changes",
    "list_removal_candidates",
]


@dataclass(frozen=True)
class RunScope:
    """The producer of a run and the pages whose earlier writes the run replaces."""

    producer: str
    replaced: frozenset[str]

    def is_replaced(self, mark: str) -> bool:
        unit = Unit.parse(mark)
        return unit.producer == self.producer and unit.page in self.replaced


class NodeCreate(StateModel):
    key: NodeKey
    state: NodeState


class NodeUpdate(StateModel):
    key: NodeKey
    before: NodeState
    after: NodeState


class Loss(StateModel):
    """What 1 other producer wrote on a node that goes."""

    properties: tuple[str, ...] = ()
    relationships: tuple[EdgeKey, ...] = ()


class NodeDelete(StateModel):
    key: NodeKey
    before: NodeState
    losses: Mapping[str, Loss]


class EdgeCreate(StateModel):
    key: EdgeKey
    state: EdgeState


class EdgeUpdate(StateModel):
    key: EdgeKey
    before: EdgeState
    after: EdgeState


class EdgeDelete(StateModel):
    key: EdgeKey
    before: EdgeState


class Difference(StateModel):
    """A property 2 producers disagree on. `element` names a node or a relationship."""

    element: str
    name: str
    kept: Any
    kept_producer: str
    dropped: Any
    dropped_producer: str


class ChangeSet(StateModel):
    """Every change of a run, each tuple sorted by key."""

    node_creates: tuple[NodeCreate, ...] = ()
    node_updates: tuple[NodeUpdate, ...] = ()
    node_deletes: tuple[NodeDelete, ...] = ()
    edge_creates: tuple[EdgeCreate, ...] = ()
    edge_updates: tuple[EdgeUpdate, ...] = ()
    edge_deletes: tuple[EdgeDelete, ...] = ()
    differences: tuple[Difference, ...] = ()

    @property
    def is_empty(self) -> bool:
        """Whether applying writes nothing. A difference alone changes nothing."""
        return not (
            self.node_creates
            or self.node_updates
            or self.node_deletes
            or self.edge_creates
            or self.edge_updates
            or self.edge_deletes
        )


@dataclass(frozen=True)
class Claim:
    """1 property value that the run and another producer give."""

    element: str
    name: str
    stored: Any
    wanted: Any
    others: frozenset[str]


def resolve_claim(claim: Claim, scope: RunScope) -> Difference:
    """Say which of 2 differing values stays. Raises `ConflictError` for 2 of a kind."""
    other_sources = sorted(other for other in claim.others if not is_extraction(other))
    if is_extraction(scope.producer) and other_sources:
        return Difference(
            element=claim.element,
            name=claim.name,
            kept=claim.stored,
            kept_producer=other_sources[0],
            dropped=claim.wanted,
            dropped_producer=scope.producer,
        )
    if not is_extraction(scope.producer) and not other_sources:
        return Difference(
            element=claim.element,
            name=claim.name,
            kept=claim.wanted,
            kept_producer=scope.producer,
            dropped=claim.stored,
            dropped_producer=min(claim.others),
        )
    raise ConflictError(claim.element, claim.name, claim.stored, claim.wanted)


def read_field_holders(state: NodeState) -> dict[str, set[str]]:
    holders: dict[str, set[str]] = {}
    for field in state.fields:
        producer, _, name = field.partition(FIELD_SEPARATOR)
        holders.setdefault(name, set()).add(producer)
    return holders


def list_kept_owners(owners: tuple[str, ...], scope: RunScope) -> set[str]:
    return {mark for mark in owners if not scope.is_replaced(mark)}


class NodeMerger:
    """The state 1 owned node gets: what others keep on it plus what the run wants."""

    def __init__(self, key: NodeKey, current: NodeState, scope: RunScope) -> None:
        self.element = f"{key.label} {key.id!r}"
        self.current = current
        self.scope = scope
        self.kept = list_kept_owners(current.owners, scope)
        self.holders = read_field_holders(current)
        self.properties = dict(current.properties)
        self.differences: list[Difference] = []

    def merge(self, desired: NodeState | None) -> NodeState:
        wanted = desired if desired is not None and desired.owners else None
        wanted_properties = wanted.properties if wanted else {}
        for name in sorted({*self.current.properties, *wanted_properties} - {ID_PROPERTY}):
            if name in wanted_properties:
                self.set_property(name, wanted_properties[name])
            else:
                self.drop_property(name)
        return NodeState(
            labels=self.merge_labels(wanted),
            properties=self.properties,
            owners=tuple(sorted(self.kept | set(wanted.owners if wanted else ()))),
            fields=tuple(
                sorted(
                    format_field(producer, name)
                    for name, producers in self.holders.items()
                    for producer in producers
                )
            ),
        )

    def set_property(self, name: str, value: Any) -> None:
        producer = self.scope.producer
        others = frozenset(self.holders.get(name, set()) - {producer})
        stored = self.current.properties.get(name)
        if others and not is_same_value(stored, value):
            claim = Claim(self.element, name, stored, value, others)
            difference = resolve_claim(claim, self.scope)
            self.differences.append(difference)
            if difference.kept_producer != producer:
                self.holders[name].discard(producer)
                return
            self.holders[name] = set()
        self.properties[name] = value
        self.holders.setdefault(name, set()).add(producer)

    def drop_property(self, name: str) -> None:
        """Remove the run's hold on a property, unless an unreplaced page of its producer
        owns the node and may still give it."""
        producer = self.scope.producer
        producers = self.holders.get(name, set())
        is_held_elsewhere = any(Unit.parse(mark).producer == producer for mark in self.kept)
        if producer not in producers or is_held_elsewhere:
            return
        producers.discard(producer)
        if not producers:
            del self.holders[name]
            del self.properties[name]

    def merge_labels(self, wanted: NodeState | None) -> tuple[str, ...]:
        if wanted is None:
            return self.current.labels
        if not self.kept:
            return wanted.labels
        return tuple(sorted({*self.current.labels, *wanted.labels}))


def decide_node(
    key: NodeKey, current: NodeState, desired: NodeState | None, scope: RunScope
) -> tuple[NodeState | None, list[Difference]]:
    """Return the state the node gets, `None` for a delete, and the differences."""
    kept = list_kept_owners(current.owners, scope)
    if kept or (desired is not None and desired.owners):
        merger = NodeMerger(key, current, scope)
        return merger.merge(desired), merger.differences
    if current.owners:
        return desired, []
    if desired is None:
        return current, []
    return merge_stubs(current, desired), []


def decide_edge(
    key: EdgeKey, current: EdgeState, desired: EdgeState | None, scope: RunScope
) -> tuple[EdgeState | None, list[Difference]]:
    """Return the state the relationship gets, `None` for a delete, and the differences."""
    kept = list_kept_owners(current.owners, scope)
    if desired is None:
        if not current.owners:
            return current, []
        if not kept:
            return None, []
        return EdgeState(properties=current.properties, owners=tuple(sorted(kept))), []
    owners = tuple(sorted(kept | set(desired.owners)))
    if not kept:
        return EdgeState(properties=desired.properties, owners=owners), []
    properties = dict(current.properties)
    differences: list[Difference] = []
    others = frozenset(Unit.parse(mark).producer for mark in kept) - {scope.producer}
    element = f"{key.type} from {key.start.id!r} to {key.end.id!r}"
    for name, value in sorted(desired.properties.items()):
        stored = current.properties.get(name)
        if others and name in current.properties and not is_same_value(stored, value):
            difference = resolve_claim(Claim(element, name, stored, value, others), scope)
            differences.append(difference)
            if difference.kept_producer != scope.producer:
                continue
        properties[name] = value
    return EdgeState(properties=properties, owners=owners), differences


@dataclass(frozen=True)
class Decisions:
    """The state every current element gets, `None` for a delete."""

    nodes: Mapping[NodeKey, NodeState | None]
    edges: Mapping[EdgeKey, EdgeState | None]
    differences: tuple[Difference, ...]


def decide_elements(current: GraphState, desired: GraphState, scope: RunScope) -> Decisions:
    differences: list[Difference] = []
    nodes: dict[NodeKey, NodeState | None] = {}
    for key, node in current.nodes.items():
        nodes[key], found = decide_node(key, node, desired.nodes.get(key), scope)
        differences.extend(found)
    edges: dict[EdgeKey, EdgeState | None] = {}
    for edge_key, edge in current.edges.items():
        is_cut = any(end in nodes and nodes[end] is None for end in (edge_key.start, edge_key.end))
        if is_cut:
            edges[edge_key] = None
            continue
        edges[edge_key], found = decide_edge(edge_key, edge, desired.edges.get(edge_key), scope)
        differences.extend(found)
    ordered = sorted(differences, key=lambda item: (item.element, item.name))
    return Decisions(nodes=nodes, edges=edges, differences=tuple(ordered))


def list_cut_ends(decisions: Decisions) -> set[NodeKey]:
    """Return the ends of the relationships that go."""
    return {
        end for key, edge in decisions.edges.items() if edge is None for end in (key.start, key.end)
    }


def list_removal_candidates(
    current: GraphState, desired: GraphState, scope: RunScope
) -> frozenset[NodeKey]:
    """Return the nodes that may be deleted. Their relationships decide what else changes."""
    decisions = decide_elements(current, desired, scope)
    gone = {key for key, node in decisions.nodes.items() if node is None}
    stubs = {
        key
        for key in list_cut_ends(decisions)
        if (node := decisions.nodes.get(key)) is None or not node.owners
    }
    return frozenset(gone | stubs)


def list_orphan_stubs(decisions: Decisions, desired: GraphState) -> set[NodeKey]:
    """Return the stubs that lose their last relationship."""
    linked = {
        end
        for key in (
            *(key for key, edge in decisions.edges.items() if edge is not None),
            *desired.edges,
        )
        for end in (key.start, key.end)
    }
    return {
        key
        for key in list_cut_ends(decisions) - linked
        if (node := decisions.nodes.get(key)) is not None and not node.owners
    }


def build_losses(key: NodeKey, current: GraphState, scope: RunScope) -> dict[str, Loss]:
    """Group by producer what producers other than the run's wrote on a node that goes."""
    properties: dict[str, set[str]] = {}
    for name, producers in read_field_holders(current.nodes[key]).items():
        for producer in producers:
            properties.setdefault(producer, set()).add(name)
    relationships: dict[str, set[EdgeKey]] = {}
    for edge_key, edge in current.edges.items():
        if key not in (edge_key.start, edge_key.end):
            continue
        for mark in edge.owners:
            relationships.setdefault(Unit.parse(mark).producer, set()).add(edge_key)
    return {
        producer: Loss(
            properties=tuple(sorted(properties.get(producer, ()))),
            relationships=tuple(sorted(relationships.get(producer, ()))),
        )
        for producer in sorted({*properties, *relationships} - {scope.producer})
    }


def is_same_state(first: BaseModel, second: BaseModel) -> bool:
    return dump_model(first) == dump_model(second)


def dump_model(model: BaseModel) -> str:
    """Return JSON with sorted keys, which tells 1 from 1.0 and from true."""
    return json.dumps(model.model_dump(mode="json"), sort_keys=True)


def compute_changes(current: GraphState, desired: GraphState, scope: RunScope) -> ChangeSet:
    decisions = decide_elements(current, desired, scope)
    orphans = list_orphan_stubs(decisions, desired)
    after_nodes = {key: None if key in orphans else node for key, node in decisions.nodes.items()}
    return ChangeSet(
        node_creates=tuple(
            NodeCreate(key=key, state=desired.nodes[key])
            for key in sorted(desired.nodes.keys() - current.nodes.keys())
        ),
        node_updates=tuple(
            NodeUpdate(key=key, before=current.nodes[key], after=node)
            for key, node in sorted(after_nodes.items())
            if node is not None and not is_same_state(current.nodes[key], node)
        ),
        node_deletes=tuple(
            NodeDelete(key=key, before=current.nodes[key], losses=build_losses(key, current, scope))
            for key, node in sorted(after_nodes.items())
            if node is None
        ),
        edge_creates=tuple(
            EdgeCreate(key=key, state=desired.edges[key])
            for key in sorted(desired.edges.keys() - current.edges.keys())
        ),
        edge_updates=tuple(
            EdgeUpdate(key=key, before=current.edges[key], after=edge)
            for key, edge in sorted(decisions.edges.items())
            if edge is not None and not is_same_state(current.edges[key], edge)
        ),
        edge_deletes=tuple(
            EdgeDelete(key=key, before=current.edges[key])
            for key, edge in sorted(decisions.edges.items())
            if edge is None
        ),
        differences=decisions.differences,
    )


def hash_changes(changes: ChangeSet) -> str:
    return hashlib.sha256(dump_model(changes).encode()).hexdigest()
