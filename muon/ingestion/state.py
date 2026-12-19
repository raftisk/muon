"""The graph state a run wants, in Neo4j names, with the marks that say who wrote what.

A producer is 1 writer (`seed`, `bulbapedia-species`, `extract-{job}`) and a unit is
1 page of a producer. A node and a relationship carry the units that list them in
`OWNERS_PROPERTY`, and a node carries the producer of each property in `FIELDS_PROPERTY`.
A node with no owner is a stub: it holds `id` and `name` only.

`build_desired_state` turns the batches of 1 run into that state. `changes.py` compares
it with the state the graph holds.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, Self

from pydantic import BaseModel, ConfigDict

from muon.graph import BOOKKEEPING_PREFIX
from muon.ingestion.batch import GraphBatch, NodeRecord, NodeRef, PropertyValue
from muon.ontology.materializer import NAME_PROPERTY, LabelMaterializer

if TYPE_CHECKING:
    # The policy module loads the Validator, which loads the runner that imports this module.
    from muon.ingestion.policy import WritePolicy

ID_PROPERTY = "id"
OWNERS_PROPERTY = f"{BOOKKEEPING_PREFIX}owners"
FIELDS_PROPERTY = f"{BOOKKEEPING_PREFIX}fields"
EXTRACTION_PREFIX = "extract-"
UNIT_SEPARATOR = "/"
FIELD_SEPARATOR = "|"


class ConflictError(Exception):
    """2 writers of the same kind give 1 property different values."""

    def __init__(self, element: str, name: str, first: object, second: object) -> None:
        super().__init__(f"Cannot merge {element}: {name} is both {first!r} and {second!r}")


class NodeKey(NamedTuple):
    label: str
    id: str


class EdgeKey(NamedTuple):
    type: str
    start: NodeKey
    end: NodeKey


@dataclass(frozen=True)
class Unit:
    producer: str
    page: str

    def format(self) -> str:
        return f"{self.producer}{UNIT_SEPARATOR}{self.page}"

    @classmethod
    def parse(cls, mark: str) -> Self:
        producer, separator, page = mark.partition(UNIT_SEPARATOR)
        if not (producer and separator and page):
            raise ValueError(f"Cannot parse the ownership mark {mark!r}")
        return cls(producer, page)


@dataclass(frozen=True)
class Contribution:
    """The batches of 1 unit. A unit is written as a whole or not at all."""

    unit: Unit
    batches: tuple[GraphBatch, ...]
    policy: "WritePolicy | None" = None


class StateModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class NodeState(StateModel):
    """`labels`, `owners` and `fields` are sorted, so equal states serialize to equal text."""

    labels: tuple[str, ...]
    properties: Mapping[str, Any]
    owners: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()


class EdgeState(StateModel):
    properties: Mapping[str, Any]
    owners: tuple[str, ...] = ()


@dataclass(frozen=True)
class GraphState:
    nodes: Mapping[NodeKey, NodeState]
    edges: Mapping[EdgeKey, EdgeState]


def format_field(producer: str, name: str) -> str:
    return f"{producer}{FIELD_SEPARATOR}{name}"


def is_extraction(producer: str) -> bool:
    return producer.startswith(EXTRACTION_PREFIX)


def is_same_value(first: object, second: object) -> bool:
    """Compare by value and by type: 1, 1.0 and true differ."""
    return type(first) is type(second) and first == second


def build_stored_properties(properties: Mapping[str, PropertyValue]) -> dict[str, Any]:
    """Return the properties as Neo4j holds them: a tuple is a list."""
    return {
        name: list(value) if isinstance(value, tuple) else value
        for name, value in properties.items()
    }


def build_node_properties(node: NodeRecord, materializer: LabelMaterializer) -> dict[str, Any]:
    """Return the full property map of a node: `id`, `name` and its datatype properties."""
    named = {
        materializer.map_property_name(property_iri): value
        for property_iri, value in node.properties.items()
    }
    return {ID_PROPERTY: node.id, NAME_PROPERTY: node.name, **build_stored_properties(named)}


def build_node_key(ref: NodeRef, materializer: LabelMaterializer) -> NodeKey:
    return NodeKey(materializer.map_key_label(ref.class_iri), ref.id)


def merge_values(
    element: str, stored: Mapping[str, Any], added: Mapping[str, Any]
) -> dict[str, Any]:
    """Return the union of 2 property maps. Raises `ConflictError` when they disagree."""
    for name in stored.keys() & added.keys():
        if not is_same_value(stored[name], added[name]):
            first, second = sorted((stored[name], added[name]), key=repr)
            raise ConflictError(element, name, first, second)
    return {**stored, **added}


class StateBuilder:
    """Collects the owner records and the stubs of 1 run, in any order."""

    def __init__(self, materializer: LabelMaterializer) -> None:
        self.materializer = materializer
        self.owned: dict[NodeKey, NodeState] = {}
        self.stubs: dict[NodeKey, NodeState] = {}
        self.edges: dict[EdgeKey, EdgeState] = {}

    def add_batch(self, unit: Unit, batch: GraphBatch) -> None:
        for node in batch.owner_nodes:
            self.add_owned_node(unit, node)
        for node in batch.stub_nodes:
            self.add_stub(node)
        self.add_edges(unit, batch)

    def add_owned_node(self, unit: Unit, node: NodeRecord) -> None:
        key = build_node_key(node.node_ref, self.materializer)
        properties = build_node_properties(node, self.materializer)
        labels = set(self.materializer.map_class_labels(node.class_iri))
        owners = {unit.format()}
        fields = {format_field(unit.producer, name) for name in properties if name != ID_PROPERTY}
        earlier = self.owned.get(key)
        if earlier is not None:
            properties = merge_values(f"{key.label} {key.id!r}", earlier.properties, properties)
            labels.update(earlier.labels)
            owners.update(earlier.owners)
            fields.update(earlier.fields)
        self.owned[key] = NodeState(
            labels=tuple(sorted(labels)),
            properties=properties,
            owners=tuple(sorted(owners)),
            fields=tuple(sorted(fields)),
        )

    def add_stub(self, node: NodeRecord) -> None:
        """Keep the smallest of the names given and the union of the labels."""
        key = build_node_key(node.node_ref, self.materializer)
        properties = build_node_properties(node, self.materializer)
        stub = NodeState(
            labels=tuple(sorted(self.materializer.map_class_labels(node.class_iri))),
            properties=properties,
        )
        earlier = self.stubs.get(key)
        self.stubs[key] = stub if earlier is None else merge_stubs(earlier, stub)

    def add_edges(self, unit: Unit, batch: GraphBatch) -> None:
        for edge in batch.edges:
            key = EdgeKey(
                self.materializer.map_relationship_type(edge.property_iri),
                build_node_key(edge.start, self.materializer),
                build_node_key(edge.end, self.materializer),
            )
            properties = build_stored_properties(edge.properties)
            owners = {unit.format()}
            earlier = self.edges.get(key)
            if earlier is not None:
                element = f"{key.type} from {key.start.id!r} to {key.end.id!r}"
                properties = merge_values(element, earlier.properties, properties)
                owners.update(earlier.owners)
            self.edges[key] = EdgeState(properties=properties, owners=tuple(sorted(owners)))

    def build(self) -> GraphState:
        """Return the state. A stub with no relationship in it is left out."""
        linked = {end for key in self.edges for end in (key.start, key.end)}
        stubs = {key: stub for key, stub in self.stubs.items() if key in linked}
        return GraphState(nodes={**stubs, **self.owned}, edges=dict(self.edges))


def merge_stubs(first: NodeState, second: NodeState) -> NodeState:
    name = min(first.properties[NAME_PROPERTY], second.properties[NAME_PROPERTY])
    return NodeState(
        labels=tuple(sorted({*first.labels, *second.labels})),
        properties={**first.properties, NAME_PROPERTY: name},
    )


def build_desired_state(
    contributions: Iterable[Contribution], materializer: LabelMaterializer
) -> GraphState:
    builder = StateBuilder(materializer)
    for contribution in contributions:
        for batch in contribution.batches:
            builder.add_batch(contribution.unit, batch)
    return builder.build()
