"""The schema slice of a job: its spec resolved against the T-Box, the shapes and the A-Box."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from rdflib import Graph, Literal, URIRef
from rdflib.collection import Collection
from rdflib.namespace import SH, SKOS, XSD

from muon.ingestion.batch import GraphBatch, NodeRecord
from muon.ingestion.llm_extraction.job import ClassSlice, EdgeSlice, SliceSpec
from muon.ingestion.seed import read_abox
from muon.ontology.model import (
    OntologyModel,
    build_ontology_model,
    extract_local_name,
    load_tbox,
)
from muon.validation.shapes import load_shapes

DEFINITION_LANGUAGE = "en"
VALUE_SEPARATOR = ", "
VALUE_TYPES: Mapping[str, type[str | int | float | bool]] = {
    str(XSD.string): str,
    str(XSD.anyURI): str,
    str(XSD.integer): int,
    str(XSD.nonNegativeInteger): int,
    str(XSD.positiveInteger): int,
    str(XSD.decimal): float,
    str(XSD.double): float,
    str(XSD.float): float,
    str(XSD.boolean): bool,
}
TYPE_NAMES: Mapping[type, str] = {str: "text", int: "integer", float: "number", bool: "boolean"}


class SliceError(Exception):
    """A slice term lacks what the draft form needs. The message names the term."""


class TargetKind(StrEnum):
    """How the model names the target of an edge."""

    ABOX = "abox"
    NAME = "name"
    MIXED = "mixed"


@dataclass(frozen=True)
class PropertyTerm:
    iri: str
    name: str
    definition: str
    value_type: type[str | int | float | bool]
    enum: tuple[str, ...] | None


@dataclass(frozen=True)
class EdgeTerm:
    """An edge of an owned class. `range_classes` includes every subclass of the range."""

    iri: str
    name: str
    definition: str
    target_kind: TargetKind
    range_classes: frozenset[str]
    abox_ids: tuple[str, ...]
    edge_properties: tuple[PropertyTerm, ...]
    is_list: bool


@dataclass(frozen=True)
class ClassTerm:
    iri: str
    name: str
    definition: str
    properties: tuple[PropertyTerm, ...]
    edges: tuple[EdgeTerm, ...]


@dataclass(frozen=True)
class SchemaSlice:
    universe: str
    classes: tuple[ClassTerm, ...]
    abox_nodes: tuple[NodeRecord, ...]


@dataclass(frozen=True)
class SliceSources:
    tbox: Graph
    model: OntologyModel
    shapes: Graph
    abox: GraphBatch


def load_slice_sources(ontology_dir: Path, universe: str) -> SliceSources:
    tbox = load_tbox(ontology_dir, universe)
    model = build_ontology_model(tbox, universe)
    return SliceSources(
        tbox=tbox,
        model=model,
        shapes=load_shapes(ontology_dir, universe),
        abox=read_abox(model, ontology_dir),
    )


def build_slice(spec: SliceSpec, sources: SliceSources) -> SchemaSlice:
    """Resolve every term of `spec`. Raises `SliceError` at the first one that cannot be."""
    enums = read_enum_values(sources.shapes)
    return SchemaSlice(
        universe=sources.model.universe,
        classes=tuple(
            build_class_term(class_slice, sources, enums) for class_slice in spec.classes
        ),
        abox_nodes=sources.abox.nodes,
    )


def build_class_term(
    class_slice: ClassSlice, sources: SliceSources, enums: Mapping[str, tuple[str, ...]]
) -> ClassTerm:
    return ClassTerm(
        iri=class_slice.class_iri,
        name=extract_local_name(class_slice.class_iri),
        definition=read_definition(sources.tbox, class_slice.class_iri),
        properties=tuple(
            build_property_term(property_iri, sources, enums)
            for property_iri in class_slice.datatype_properties
        ),
        edges=tuple(build_edge_term(edge, sources, enums) for edge in class_slice.edges),
    )


def build_property_term(
    property_iri: str, sources: SliceSources, enums: Mapping[str, tuple[str, ...]]
) -> PropertyTerm:
    definition = read_definition(sources.tbox, property_iri)
    range_iri = sources.model.datatype_ranges.get(property_iri)
    value_type = VALUE_TYPES.get(range_iri or "")
    if value_type is None:
        raise SliceError(f"Property {property_iri} has no supported xsd range: {range_iri}")
    enum = enums.get(property_iri)
    if enum is not None and value_type is not str:
        raise SliceError(f"Property {property_iri} has an sh:in list but is not a string: {enum}")
    return PropertyTerm(
        iri=property_iri,
        name=extract_local_name(property_iri),
        definition=definition,
        value_type=value_type,
        enum=enum,
    )


def build_edge_term(
    edge: EdgeSlice, sources: SliceSources, enums: Mapping[str, tuple[str, ...]]
) -> EdgeTerm:
    definition = read_definition(sources.tbox, edge.property_iri)
    declared = sources.model.ranges.get(edge.property_iri)
    if not declared:
        raise SliceError(f"Edge {edge.property_iri} has no rdfs:range")
    range_classes = expand_subclasses(declared, sources.model)
    target_kind, abox_ids = classify_target(range_classes, sources)
    return EdgeTerm(
        iri=edge.property_iri,
        name=extract_local_name(edge.property_iri),
        definition=definition,
        target_kind=target_kind,
        range_classes=range_classes,
        abox_ids=abox_ids,
        edge_properties=tuple(
            build_property_term(property_iri, sources, enums)
            for property_iri in edge.edge_properties
        ),
        is_list=edge.is_list,
    )


def read_definition(tbox: Graph, iri: str) -> str:
    """Return the English `skos:definition` of a term. Raises `SliceError` when it has none."""
    definitions = sorted(
        str(value)
        for value in tbox.objects(URIRef(iri), SKOS.definition)
        if isinstance(value, Literal) and value.language == DEFINITION_LANGUAGE
    )
    if not definitions:
        raise SliceError(f"Term {iri} has no skos:definition@{DEFINITION_LANGUAGE}")
    return definitions[0]


def read_enum_values(shapes: Graph) -> Mapping[str, tuple[str, ...]]:
    """Return per property IRI the sorted union of every `sh:in` list on its `sh:path`."""
    values: dict[str, set[str]] = {}
    for shape, list_node in shapes.subject_objects(SH["in"]):
        for path in shapes.objects(shape, SH.path):
            if isinstance(path, URIRef):
                members = (str(member) for member in Collection(shapes, list_node))
                values.setdefault(str(path), set()).update(members)
    return {path: tuple(sorted(members)) for path, members in values.items()}


def expand_subclasses(classes: frozenset[str], model: OntologyModel) -> frozenset[str]:
    """Return `classes` and every class below one of them."""
    descendants = {
        class_iri for class_iri, ancestors in model.ancestors.items() if ancestors & classes
    }
    return classes | descendants


def classify_target(
    range_classes: frozenset[str], sources: SliceSources
) -> tuple[TargetKind, tuple[str, ...]]:
    """Return how a target of `range_classes` is named, and the A-Box ids it may take.

    `range_classes` includes the subclasses. A leaf class is an A-Box class when an A-Box
    node has it as its asserted class.
    """
    ancestors = sources.model.ancestors
    parents = frozenset().union(
        *(ancestors.get(class_iri, frozenset()) for class_iri in range_classes)
    )
    leaves = range_classes - parents
    abox_classes = {node.class_iri for node in sources.abox.nodes}
    if not leaves & abox_classes:
        return TargetKind.NAME, ()
    ids = sorted({node.id for node in sources.abox.nodes if node.class_iri in range_classes})
    kind = TargetKind.ABOX if leaves <= abox_classes else TargetKind.MIXED
    return kind, tuple(ids)


def render_slice_text(
    slice_: SchemaSlice, rule_rows: str, stays_in_text_rows: Mapping[str, str]
) -> str:
    """Return the slice as the prompt shows it, followed by the job's rows."""
    sections = [render_class(class_term) for class_term in slice_.classes]
    if rule_rows:
        sections.append(f"## Rules\n\n{rule_rows.strip()}")
    if stays_in_text_rows:
        rows = "\n".join(f"- {row}: {text}" for row, text in stays_in_text_rows.items())
        sections.append(f"## Stays-in-text rows\n\n{rows}")
    return "\n\n".join(sections)


def render_class(class_term: ClassTerm) -> str:
    lines = [f"## {class_term.name}", "", class_term.definition]
    if class_term.properties:
        lines += ["", "Properties:"]
        lines += [render_property(term) for term in class_term.properties]
    if class_term.edges:
        lines += ["", "Edges:"]
        for edge in class_term.edges:
            lines.append(f"- {edge.name} ({describe_target(edge)}): {edge.definition}")
            lines += [f"  {render_property(term)}" for term in edge.edge_properties]
    return "\n".join(lines)


def render_property(term: PropertyTerm) -> str:
    value = TYPE_NAMES[term.value_type]
    if term.enum is not None:
        value = f"one of: {VALUE_SEPARATOR.join(term.enum)}"
    return f"- {term.name} ({value}): {term.definition}"


def describe_target(edge: EdgeTerm) -> str:
    names = VALUE_SEPARATOR.join(sorted(extract_local_name(iri) for iri in edge.range_classes))
    ids = VALUE_SEPARATOR.join(edge.abox_ids)
    match edge.target_kind:
        case TargetKind.ABOX:
            target = f"one of: {ids}"
        case TargetKind.NAME:
            target = f"a name of: {names}"
        case TargetKind.MIXED:
            target = f"one of: {ids}; or a name of: {names}"
    return f"list, each {target}" if edge.is_list else target
