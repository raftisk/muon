"""The schema slice of a job: its spec resolved against the T-Box, the shapes and the A-Box.

Map: `build_slice` resolves every term. A term shows the note of its class, or else the
note of the slice spec, or else its `skos:definition`. `read_class_shapes` gives the property
shapes of a class, which limit the values, the range and the number of targets of a term.
`build_link_groups` pairs the values of an edge property with their targets.
`render_slice_text` writes the slice for the prompt, without the allowed values.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

from rdflib import Graph, Literal, URIRef
from rdflib.collection import Collection
from rdflib.namespace import RDF, SH, SKOS, XSD
from rdflib.term import Node

from muon.ingestion.batch import GraphBatch, NodeRecord, NodeRef
from muon.ingestion.llm_extraction.job import ClassSlice, EdgeSlice, SliceSpec
from muon.ingestion.seed import read_abox
from muon.ontology.model import (
    OntologyModel,
    build_ontology_model,
    extract_local_name,
    load_tbox,
)
from muon.validation.shapes import load_shapes

NOTE_LANGUAGE = "en"
NAME_SEPARATOR = ", "
CHOICE_TYPE_NAME = "choice"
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
TYPE_NAMES: Mapping[type, str] = {
    str: "text",
    int: "integer",
    float: "number, written as in the text",
    bool: "boolean",
}


class SliceError(Exception):
    """A slice term lacks what the draft form needs. The message names the term."""


class TargetKind(StrEnum):
    """How the model names the target of an edge."""

    ABOX = "abox"
    NAME = "name"
    MIXED = "mixed"


@dataclass(frozen=True)
class PropertyShape:
    """1 `sh:property` of a node shape.

    A target must be in 1 class of each set of `class_choices` and in none of
    `excluded_classes`.
    """

    allowed_values: frozenset[str] | None
    class_choices: tuple[frozenset[str], ...]
    excluded_classes: frozenset[str]
    max_count: int | None


ClassShapes = Mapping[str, tuple[PropertyShape, ...]]


@dataclass(frozen=True)
class PropertyTerm:
    iri: str
    name: str
    note: str
    value_type: type[str | int | float | bool]
    enum: tuple[str, ...] | None


@dataclass(frozen=True)
class Choice:
    """1 A-Box node the model can pick. `text` is its id, or `{Class}:{id}` for a shared id."""

    text: str
    node_ref: NodeRef


@dataclass(frozen=True)
class TargetSet:
    """The targets a link may have.

    `name_classes` are the classes the model gives a name for, without their subclasses.
    `range_classes` includes every subclass.
    """

    kind: TargetKind
    choices: tuple[Choice, ...]
    name_classes: frozenset[str]
    range_classes: frozenset[str]


@dataclass(frozen=True)
class LinkGroup:
    """The values of an edge property that take the same targets."""

    property_name: str
    values: tuple[str, ...]
    targets: TargetSet


@dataclass(frozen=True)
class EdgeTerm:
    """An edge of an owned class. `groups` is empty when no shape pairs a property of the
    edge with its targets."""

    iri: str
    name: str
    note: str
    targets: TargetSet
    edge_properties: tuple[PropertyTerm, ...]
    is_list: bool
    groups: tuple[LinkGroup, ...] = ()
    can_skip_unknown: bool = False


@dataclass(frozen=True)
class ClassTerm:
    iri: str
    name: str
    note: str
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
    notes: Mapping[str, str] = field(default_factory=dict)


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
    sources = replace(sources, notes=spec.notes)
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
    """`enums` holds the values of the edge properties, which no class owns.

    A note of the class goes before the shared note of the same term.
    """
    sources = replace(sources, notes={**sources.notes, **class_slice.notes})
    class_shapes = read_class_shapes(sources.shapes, class_slice.class_iri, sources.model)
    return ClassTerm(
        iri=class_slice.class_iri,
        name=extract_local_name(class_slice.class_iri),
        note=read_class_note(sources, class_slice.class_iri),
        properties=tuple(
            build_property_term(
                property_iri, sources, read_allowed_values(class_shapes.get(property_iri, ()))
            )
            for property_iri in class_slice.datatype_properties
        ),
        edges=tuple(
            build_edge_term(edge, sources, class_shapes.get(edge.property_iri, ()), enums)
            for edge in class_slice.edges
        ),
    )


def build_property_term(
    property_iri: str, sources: SliceSources, enum: tuple[str, ...] | None
) -> PropertyTerm:
    note = read_note(sources, property_iri)
    range_iri = sources.model.datatype_ranges.get(property_iri)
    value_type = VALUE_TYPES.get(range_iri or "")
    if value_type is None:
        raise SliceError(f"Property {property_iri} has no supported xsd range: {range_iri}")
    if enum is not None and value_type is not str:
        raise SliceError(f"Property {property_iri} has an sh:in list but is not a string: {enum}")
    return PropertyTerm(
        iri=property_iri,
        name=extract_local_name(property_iri),
        note=note,
        value_type=value_type,
        enum=enum,
    )


def build_edge_term(
    edge: EdgeSlice,
    sources: SliceSources,
    property_shapes: Sequence[PropertyShape],
    enums: Mapping[str, tuple[str, ...]],
) -> EdgeTerm:
    note = read_note(sources, edge.property_iri)
    declared = sources.model.ranges.get(edge.property_iri)
    if not declared:
        raise SliceError(f"Edge {edge.property_iri} has no rdfs:range")
    range_classes = limit_range(declared, property_shapes, sources.model)
    if not range_classes:
        raise SliceError(f"Edge {edge.property_iri} has no target class that its shapes allow")
    groups = build_link_groups(edge, range_classes, sources)
    if groups:
        range_classes = frozenset().union(*(group.targets.range_classes for group in groups))
        paired = groups[0].property_name
        values = tuple(sorted(value for group in groups for value in group.values))
        enums = {
            **enums,
            **{iri: values for iri in edge.edge_properties if extract_local_name(iri) == paired},
        }
    return EdgeTerm(
        iri=edge.property_iri,
        name=extract_local_name(edge.property_iri),
        note=note,
        targets=build_target_set(range_classes, sources),
        edge_properties=tuple(
            build_property_term(property_iri, sources, enums.get(property_iri))
            for property_iri in edge.edge_properties
        ),
        is_list=not is_single(property_shapes),
        groups=groups,
        can_skip_unknown=edge.can_skip_unknown,
    )


def build_link_groups(
    edge: EdgeSlice, range_classes: frozenset[str], sources: SliceSources
) -> tuple[LinkGroup, ...]:
    """Return the values of the paired property of `edge`, grouped by their targets.

    Raises `SliceError` when the edge has 2 paired properties or a declared value cannot
    be offered with a target.
    """
    groups: tuple[LinkGroup, ...] = ()
    for property_iri in edge.edge_properties:
        branches = read_value_targets(sources.shapes, property_iri)
        declared = frozenset(edge.property_values.get(property_iri, ()))
        if not branches:
            if declared:
                raise SliceError(
                    f"Edge {edge.property_iri}: no shape pairs {property_iri} with targets, "
                    f"so its values cannot be limited: {NAME_SEPARATOR.join(sorted(declared))}"
                )
            continue
        if groups:
            raise SliceError(f"Edge {edge.property_iri} has 2 properties paired with targets")
        groups = group_values(edge, property_iri, branches, range_classes, sources)
    return groups


def group_values(
    edge: EdgeSlice,
    property_iri: str,
    branches: Sequence[tuple[frozenset[str], frozenset[str]]],
    range_classes: frozenset[str],
    sources: SliceSources,
) -> tuple[LinkGroup, ...]:
    declared = frozenset(edge.property_values.get(property_iri, ()))
    values_by_range: dict[frozenset[str], set[str]] = {}
    for values, classes in branches:
        offered = values & declared if declared else values
        allowed = expand_subclasses(classes, sources.model) & range_classes
        if offered and allowed:
            values_by_range.setdefault(allowed, set()).update(offered)
    lost = declared - frozenset().union(*values_by_range.values())
    if lost:
        raise SliceError(
            f"Edge {edge.property_iri}: {property_iri} has no target for the value "
            f"{NAME_SEPARATOR.join(sorted(lost))}"
        )
    return tuple(
        LinkGroup(
            property_name=extract_local_name(property_iri),
            values=tuple(sorted(values)),
            targets=build_target_set(allowed, sources),
        )
        for allowed, values in values_by_range.items()
    )


def read_value_targets(
    shapes: Graph, property_iri: str
) -> tuple[tuple[frozenset[str], frozenset[str]], ...]:
    """Return the values and target classes of each branch that pairs them.

    A node shape counts when every branch of its `sh:or` limits `property_iri` with `sh:in`
    and `rdf:object` with classes.
    """
    pairs: list[tuple[frozenset[str], frozenset[str]]] = []
    for node_shape, list_node in sorted(shapes.subject_objects(SH["or"])):
        if (node_shape, RDF.type, SH.NodeShape) not in shapes:
            continue
        branches = [
            read_branch_pair(shapes, branch, property_iri)
            for branch in Collection(shapes, list_node)
        ]
        found = [pair for pair in branches if pair is not None]
        if len(found) == len(branches):
            pairs += found
    return tuple(pairs)


def read_branch_pair(
    shapes: Graph, branch: Node, property_iri: str
) -> tuple[frozenset[str], frozenset[str]] | None:
    by_path = {
        shapes.value(property_shape, SH.path): read_property_shape(shapes, property_shape)
        for property_shape in shapes.objects(branch, SH.property)
    }
    valued, targeted = by_path.get(URIRef(property_iri)), by_path.get(RDF.object)
    if valued is None or targeted is None:
        return None
    if valued.allowed_values is None or len(targeted.class_choices) != 1:
        return None
    return valued.allowed_values, targeted.class_choices[0]


def read_class_note(sources: SliceSources, iri: str) -> str:
    """Return the definition of a class, followed by its note when it has one."""
    note = sources.notes.get(iri)
    definition = read_definition(sources.tbox, iri)
    return definition if note is None else f"{definition}\n{note}"


def read_note(sources: SliceSources, iri: str) -> str:
    """Return the note of a property, or its definition when it has none."""
    note = sources.notes.get(iri)
    return read_definition(sources.tbox, iri) if note is None else note


def read_annotation(tbox: Graph, iri: str, annotation: URIRef) -> str | None:
    """Return the English value of an annotation, the first in sort order, or `None`."""
    values = (
        str(value)
        for value in tbox.objects(URIRef(iri), annotation)
        if isinstance(value, Literal) and value.language == NOTE_LANGUAGE
    )
    return min(values, default=None)


def read_definition(tbox: Graph, iri: str) -> str:
    """Return the English `skos:definition` of a term. Raises `SliceError` when it has none."""
    definition = read_annotation(tbox, iri, SKOS.definition)
    if definition is None:
        raise SliceError(f"Term {iri} has no skos:definition@{NOTE_LANGUAGE}")
    return definition


def read_class_shapes(shapes: Graph, class_iri: str, model: OntologyModel) -> ClassShapes:
    """Return the property shapes of a class by the IRI of their `sh:path`.

    They are those a node shape that targets the class or a superclass lists directly. A
    property shape inside an `sh:or` of the node shape states no limit by itself.
    """
    found: dict[str, list[PropertyShape]] = {}
    for target in sorted({class_iri} | model.ancestors.get(class_iri, frozenset())):
        for node_shape in shapes.subjects(SH.targetClass, URIRef(target)):
            for property_shape in shapes.objects(node_shape, SH.property):
                path = shapes.value(property_shape, SH.path)
                if isinstance(path, URIRef):
                    found.setdefault(str(path), []).append(
                        read_property_shape(shapes, property_shape)
                    )
    return {path: tuple(property_shapes) for path, property_shapes in found.items()}


def read_property_shape(shapes: Graph, shape: Node) -> PropertyShape:
    allowed = [read_list(shapes, list_node) for list_node in shapes.objects(shape, SH["in"])]
    choices = [frozenset({str(class_iri)}) for class_iri in shapes.objects(shape, SH["class"])]
    for list_node in shapes.objects(shape, SH["or"]):
        branches = [shapes.value(branch, SH["class"]) for branch in Collection(shapes, list_node)]
        # A branch with no class allows any target, so the sh:or limits nothing.
        if None not in branches:
            choices.append(frozenset(str(class_iri) for class_iri in branches))
    excluded = {
        str(class_iri)
        for negated in shapes.objects(shape, SH["not"])
        for class_iri in shapes.objects(negated, SH["class"])
    }
    max_count = shapes.value(shape, SH.maxCount)
    return PropertyShape(
        allowed_values=frozenset.intersection(*allowed) if allowed else None,
        class_choices=tuple(choices),
        excluded_classes=frozenset(excluded),
        max_count=int(max_count) if isinstance(max_count, Literal) else None,
    )


def read_list(shapes: Graph, list_node: Node) -> frozenset[str]:
    return frozenset(str(member) for member in Collection(shapes, list_node))


def read_allowed_values(property_shapes: Sequence[PropertyShape]) -> tuple[str, ...] | None:
    """Return the sorted values that every `sh:in` list holds, or `None` with no list."""
    lists = [shape.allowed_values for shape in property_shapes if shape.allowed_values is not None]
    return tuple(sorted(frozenset.intersection(*lists))) if lists else None


def limit_range(
    declared: frozenset[str], property_shapes: Sequence[PropertyShape], model: OntologyModel
) -> frozenset[str]:
    """Return the classes of a declared range that the shapes allow, subclasses included."""
    allowed = expand_subclasses(declared, model)
    for shape in property_shapes:
        for choice in shape.class_choices:
            allowed &= expand_subclasses(choice, model)
        allowed -= expand_subclasses(shape.excluded_classes, model)
    return allowed


def is_single(property_shapes: Sequence[PropertyShape]) -> bool:
    return any(shape.max_count == 1 for shape in property_shapes)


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


def build_target_set(range_classes: frozenset[str], sources: SliceSources) -> TargetSet:
    """Return how the targets of `range_classes`, subclasses included, are named.

    A class takes names when no A-Box node has it or a subclass of it as its class.
    """
    ancestors = sources.model.ancestors
    top_classes = {
        class_iri
        for class_iri in range_classes
        if not ancestors.get(class_iri, frozenset()) & range_classes
    }
    abox_classes = {node.class_iri for node in sources.abox.nodes}
    name_classes = frozenset(
        class_iri
        for class_iri in top_classes
        if not expand_subclasses(frozenset({class_iri}), sources.model) & abox_classes
    )
    choices = build_choices(
        [node for node in sources.abox.nodes if node.class_iri in range_classes]
    )
    if not choices:
        kind = TargetKind.NAME
    elif name_classes:
        kind = TargetKind.MIXED
    else:
        kind = TargetKind.ABOX
    return TargetSet(kind, choices, name_classes, range_classes)


def build_choices(nodes: Sequence[NodeRecord]) -> tuple[Choice, ...]:
    """Return 1 choice per node, sorted by text."""
    id_counts = Counter(node.id for node in nodes)
    choices = (
        Choice(
            text=node.id
            if id_counts[node.id] == 1
            else f"{extract_local_name(node.class_iri)}:{node.id}",
            node_ref=node.node_ref,
        )
        for node in nodes
    )
    return tuple(sorted(choices, key=lambda choice: choice.text))


def render_slice_text(slice_: SchemaSlice) -> str:
    """Return the classes and fields with their notes, as the prompt shows them.

    The allowed values are left out: the JSON schema holds them.
    """
    return "\n\n".join(render_class(class_term) for class_term in slice_.classes)


def render_class(class_term: ClassTerm) -> str:
    lines = [f"## {class_term.name}", "", class_term.note]
    if class_term.properties or class_term.edges:
        lines += ["", "Fields:"]
    lines += [render_property(term) for term in class_term.properties]
    for edge in class_term.edges:
        target = describe_target(edge.targets, is_list=edge.is_list)
        lines.append(f"- {edge.name} ({target}): {edge.note}")
        lines += [f"  {render_property(term)}" for term in edge.edge_properties]
        lines += [f"  {render_group(group)}" for group in edge.groups]
    return "\n".join(lines)


def render_property(term: PropertyTerm) -> str:
    value = TYPE_NAMES[term.value_type] if term.enum is None else CHOICE_TYPE_NAME
    return f"- {term.name} ({value}): {term.note}"


def render_group(group: LinkGroup) -> str:
    values = NAME_SEPARATOR.join(group.values)
    target = describe_target(group.targets, is_list=False)
    if group.targets.kind is TargetKind.ABOX:
        target = f"a {target}"
    return f"- {group.property_name} {values}: {target}"


def describe_target(targets: TargetSet, *, is_list: bool) -> str:
    if targets.kind is TargetKind.ABOX:
        return "list of choices" if is_list else CHOICE_TYPE_NAME
    names = NAME_SEPARATOR.join(sorted(extract_local_name(iri) for iri in targets.name_classes))
    target = f"a name of: {names}"
    if targets.kind is TargetKind.MIXED:
        target = f"a {CHOICE_TYPE_NAME}, or {target}"
    return f"list, each {target}" if is_list else target
