"""Builds the Pydantic model a model answer must fit, from a schema slice.

Map: `build_draft_model` builds 1 record type per owned class inside a fixed envelope, and
`build_draft_schema` returns its strict JSON schema after `check_strict_limits`.
"""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from muon.ingestion.llm_extraction.slice import (
    ClassTerm,
    EdgeTerm,
    PropertyTerm,
    SchemaSlice,
    TargetKind,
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
STAYS_IN_TEXT_FIELD = "stays_in_text"
TARGET_FIELD = "target"
NAME_FIELD = "name"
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


class Proposal(BaseModel):
    """A term the ontology lacks and a fact of the text needs."""

    model_config = CLOSED

    kind: Literal["class", "datatype_property", "object_property", "enum_value", "abox_individual"]
    name: str
    quote: str
    reason: str


def build_draft_model(slice_: SchemaSlice, stays_in_text_rows: Sequence[str]) -> type[BaseModel]:
    """Return the envelope model: 1 list of records per class, proposals and kept text."""
    fields: FieldDefinitions = {
        class_term.name: (
            list[build_record_model(class_term)],  # type: ignore[misc]
            Field(description=class_term.definition),
        )
        for class_term in slice_.classes
    }
    stays_model = build_stays_in_text_model(stays_in_text_rows)
    fields[PROPOSALS_FIELD] = (list[Proposal], Field())
    fields[STAYS_IN_TEXT_FIELD] = (list[stays_model], Field())  # type: ignore[valid-type]
    return build_closed_model(DRAFT_MODEL_NAME, fields)


def build_closed_model(name: str, fields: FieldDefinitions) -> type[BaseModel]:
    model: type[BaseModel] = create_model(name, __config__=CLOSED, **fields)
    return model


def build_stays_in_text_model(rows: Sequence[str]) -> type[BaseModel]:
    """Return the entry type, whose `row` is free text when the job lists no row."""
    row_type: Any = Literal[tuple(rows)] if rows else str
    fields: FieldDefinitions = {
        "row": (row_type, Field()),
        QUOTE_FIELD: (str, Field()),
        "reason": (str, Field()),
    }
    return build_closed_model("StaysInText", fields)


def build_record_model(class_term: ClassTerm) -> type[BaseModel]:
    fields: FieldDefinitions = {QUOTE_FIELD: (str, Field())}
    for term in class_term.properties:
        fields[term.name] = build_property_field(term)
    for edge in class_term.edges:
        fields[edge.name] = build_edge_field(class_term.name, edge)
    return build_closed_model(f"{class_term.name}Record", fields)


def build_property_field(term: PropertyTerm) -> tuple[Any, Any]:
    value_type: Any = term.value_type if term.enum is None else Literal[term.enum]
    return value_type | None, Field(description=term.definition)


def build_edge_field(class_name: str, edge: EdgeTerm) -> tuple[Any, Any]:
    """Return a list of links, or a single link that may be null."""
    prefix = f"{class_name}{edge.name[:1].upper()}{edge.name[1:]}"
    link_type: Any = build_target_type(prefix, edge)
    if edge.edge_properties:
        fields: FieldDefinitions = {TARGET_FIELD: (link_type, Field(description=edge.definition))}
        for term in edge.edge_properties:
            fields[term.name] = build_property_field(term)
        link_type = build_closed_model(f"{prefix}Link", fields)
    field_type: Any = list[link_type] if edge.is_list else link_type | None
    return field_type, Field(description=edge.definition)


def build_target_type(prefix: str, edge: EdgeTerm) -> Any:
    match edge.target_kind:
        case TargetKind.ABOX:
            return Literal[edge.abox_ids]
        case TargetKind.NAME:
            return NameTarget
        case TargetKind.MIXED:
            fields: FieldDefinitions = {ABOX_ID_FIELD: (Literal[edge.abox_ids], Field())}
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
