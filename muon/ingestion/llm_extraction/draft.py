"""Builds the Pydantic model a model answer must fit, from a schema slice.

Map: `build_draft_model` builds 1 record type per owned class inside a fixed envelope, and
`build_draft_schema` returns its strict JSON schema after `check_strict_limits`. The schema
holds no description: the prompt has the notes, and a docstring on a form model would add one.
"""

from collections.abc import Iterator, Mapping
from functools import reduce
from operator import or_
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from muon.ingestion.llm_extraction.slice import (
    ClassTerm,
    EdgeTerm,
    LinkGroup,
    PropertyTerm,
    SchemaSlice,
    TargetKind,
    TargetSet,
)
from muon.llm.batch import build_response_format

# Limits of strict mode, from
# https://developers.openai.com/api/docs/guides/structured-outputs, checked 2026-11-28.
MAX_OBJECT_PROPERTIES = 5000
MAX_NESTING_DEPTH = 10
MAX_ENUM_VALUES = 1000
MAX_TOTAL_STRING_LENGTH = 120_000
LARGE_ENUM_THRESHOLD = 250
MAX_LARGE_ENUM_STRING_LENGTH = 15_000  # applies to an enum above the threshold

DRAFT_MODEL_NAME = "Draft"
QUOTE_FIELD = "quote"
PROPOSALS_FIELD = "proposals"
UNMODELLED_FIELD = "unmodelled"
TARGET_FIELD = "target"
NAME_FIELD = "name"
# The sentence the model writes about a record. It is no ontology term: the mapper puts it
# in the node name.
RECORD_DESCRIPTION_FIELD = "description"
ABOX_ID_FIELD = "abox_id"
CLOSED = ConfigDict(extra="forbid")
DEFINITIONS_KEY = "$defs"
REFERENCE_KEY = "$ref"

FieldDefinitions = dict[str, Any]


class DraftSchemaError(Exception):
    """A draft schema breaks a strict-mode limit. The message names the limit and the value."""


class NameTarget(BaseModel):
    model_config = CLOSED

    name: str


# A fact of the text that no record states in full.
class Unmodelled(BaseModel):
    model_config = CLOSED

    quote: str
    missing: str


# The ontology change that would let the form state an unmodelled fact.
class Proposal(BaseModel):
    model_config = CLOSED

    quote: str
    change: Literal["new_class", "new_field", "new_value"]
    name: str
    reason: str


def build_draft_model(slice_: SchemaSlice) -> type[BaseModel]:
    """Return the envelope model: 1 list of records per class, then the unmodelled facts and
    the proposals."""
    fields: FieldDefinitions = {
        class_term.name: (list[build_record_model(class_term)], Field())  # type: ignore[misc]
        for class_term in slice_.classes
    }
    fields[UNMODELLED_FIELD] = (list[Unmodelled], Field())
    fields[PROPOSALS_FIELD] = (list[Proposal], Field())
    return build_closed_model(DRAFT_MODEL_NAME, fields)


def build_closed_model(name: str, fields: FieldDefinitions) -> type[BaseModel]:
    model: type[BaseModel] = create_model(name, __config__=CLOSED, **fields)
    return model


def build_record_model(class_term: ClassTerm) -> type[BaseModel]:
    fields: FieldDefinitions = {QUOTE_FIELD: (str, Field())}
    # The model writes the fields in this order. Free text comes last: written before the
    # edges, it takes what an edge should hold.
    free_text = [term for term in class_term.properties if is_free_text(term)]
    for term in class_term.properties:
        if not is_free_text(term):
            fields[term.name] = build_property_field(term)
    for edge in class_term.edges:
        fields[edge.name] = build_edge_field(class_term.name, edge)
    for term in free_text:
        fields[term.name] = build_property_field(term)
    # Last, so that the model describes what it has filled.
    fields[RECORD_DESCRIPTION_FIELD] = (str, Field())
    return build_closed_model(f"{class_term.name}Record", fields)


def is_free_text(term: PropertyTerm) -> bool:
    return term.value_type is str and term.enum is None


def build_property_field(term: PropertyTerm) -> tuple[Any, Any]:
    """Return a nullable field. A decimal is text in the form, written as the source has it."""
    value_type: Any = str if term.value_type is float else term.value_type
    if term.enum is not None:
        value_type = Literal[term.enum]
    return value_type | None, Field()


def build_edge_field(class_name: str, edge: EdgeTerm) -> tuple[Any, Any]:
    """Return a list of links, or a single link that may be null."""
    prefix = f"{class_name}{capitalize_first(edge.name)}"
    link_type: Any
    if edge.groups:
        link_type = reduce(or_, [build_group_model(prefix, edge, group) for group in edge.groups])
    elif edge.edge_properties:
        fields: FieldDefinitions = {
            TARGET_FIELD: (build_target_type(prefix, edge.targets), Field())
        }
        for term in edge.edge_properties:
            fields[term.name] = build_property_field(term)
        link_type = build_closed_model(f"{prefix}Link", fields)
    else:
        link_type = build_target_type(prefix, edge.targets)
    field_type: Any = list[link_type] if edge.is_list else link_type | None
    return field_type, Field()


def build_group_model(prefix: str, edge: EdgeTerm, group: LinkGroup) -> type[BaseModel]:
    """Return the link of 1 group: its targets, and its values, which cannot be null."""
    name = f"{prefix}{capitalize_first(group.values[0])}"
    # The model writes the fields in this order. The paired value comes first because it
    # decides the targets: a target written first would decide the value instead.
    fields: FieldDefinitions = {group.property_name: (Literal[group.values], Field())}
    fields[TARGET_FIELD] = (build_target_type(name, group.targets), Field())
    for term in edge.edge_properties:
        if term.name != group.property_name:
            fields[term.name] = build_property_field(term)
    return build_closed_model(f"{name}Link", fields)


def capitalize_first(name: str) -> str:
    return name[:1].upper() + name[1:]


def build_target_type(prefix: str, targets: TargetSet) -> Any:
    texts = tuple(choice.text for choice in targets.choices)
    match targets.kind:
        case TargetKind.ABOX:
            return Literal[texts]
        case TargetKind.NAME:
            return NameTarget
        case TargetKind.MIXED:
            fields: FieldDefinitions = {ABOX_ID_FIELD: (Literal[texts], Field())}
            return build_closed_model(f"{prefix}Target", fields) | NameTarget


def build_draft_schema(draft_model: type[BaseModel]) -> Mapping[str, Any]:
    """Return the strict JSON schema of the model. Raises `DraftSchemaError` over a limit."""
    schema = build_response_format(draft_model)["json_schema"].get("schema", {})
    check_strict_limits(schema)
    return schema


def check_strict_limits(schema: Mapping[str, Any]) -> None:
    """Raise `DraftSchemaError` at the first strict-mode limit `schema` breaks."""
    nodes = list(iterate_schema_nodes(schema))
    names = [name for node in nodes for name in node.get("properties", {})]
    definition_names = [name for node in nodes for name in node.get(DEFINITIONS_KEY, {})]
    enums = [node["enum"] for node in nodes if "enum" in node]
    constants = [str(node["const"]) for node in nodes if "const" in node]
    enum_values = [str(value) for values in enums for value in values]

    check_limit("object properties", len(names), MAX_OBJECT_PROPERTIES)
    check_limit("nesting depth", measure_depth(schema, schema), MAX_NESTING_DEPTH)
    check_limit("enum values", len(enum_values), MAX_ENUM_VALUES)
    strings = [*names, *definition_names, *enum_values, *constants]
    check_limit("total string length", sum(map(len, strings)), MAX_TOTAL_STRING_LENGTH)
    for values in enums:
        if len(values) > LARGE_ENUM_THRESHOLD:
            length = sum(len(str(value)) for value in values)
            check_limit("large enum string length", length, MAX_LARGE_ENUM_STRING_LENGTH)


def check_limit(name: str, value: int, limit: int) -> None:
    if value > limit:
        raise DraftSchemaError(f"Draft schema breaks the {name} limit: {value} is over {limit}")


def iterate_schema_nodes(node: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Yield the schema and every schema below it, definitions included."""
    yield node
    for key in ("properties", DEFINITIONS_KEY):
        for child in node.get(key, {}).values():
            yield from iterate_schema_nodes(child)
    for child in node.get("anyOf", []):
        yield from iterate_schema_nodes(child)
    if "items" in node:
        yield from iterate_schema_nodes(node["items"])


def measure_depth(node: Mapping[str, Any], root: Mapping[str, Any]) -> int:
    """Count the objects on the deepest path from `node`, following references."""
    if REFERENCE_KEY in node:
        definition = node[REFERENCE_KEY].rsplit("/", 1)[1]
        return measure_depth(root[DEFINITIONS_KEY][definition], root)
    children = [*node.get("properties", {}).values(), *node.get("anyOf", [])]
    if "items" in node:
        children.append(node["items"])
    deepest = max((measure_depth(child, root) for child in children), default=0)
    return deepest + 1 if "properties" in node else deepest
