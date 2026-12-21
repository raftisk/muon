"""The gold set of a job: hand-checked correct records for some of its input owners.

Map: `load_gold_set` reads `gold/<job>.toml` of a universe and checks every record against
the job's slice. The file models (`GoldFile`) mirror the TOML and the resolved types
(`GoldSet`) carry IRIs and nodes.
"""

import tomllib
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from muon.files import TEXT_ENCODING
from muon.ingestion.batch import NodeRef, PropertyValue
from muon.ingestion.llm_extraction.job import Job
from muon.ingestion.llm_extraction.slice import ClassTerm, EdgeTerm, PropertyTerm, SchemaSlice
from muon.ontology.model import extract_local_name

GOLD_DIR_NAME = "gold"
GOLD_SUFFIX = ".toml"
CLASS_KEY = "class"
OPTIONAL_KEY = "optional"
TARGET_ID_KEY = "id"


class GoldError(Exception):
    """A gold file that cannot be used. The message names the file and the place in it."""


class GoldModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class GoldBar(GoldModel):
    """The pass mark per number. A number with no mark is not judged."""

    precision: float | None = Field(default=None, ge=0, le=1)
    recall: float | None = Field(default=None, ge=0, le=1)
    scope: float | None = Field(default=None, ge=0, le=1)


class GoldFileOwner(GoldModel):
    id: str
    note: str | None = None
    record: tuple[Mapping[str, Any], ...] = ()


class GoldFile(GoldModel):
    scope_fields: tuple[str, ...]
    bar: GoldBar | None = None
    owner: tuple[GoldFileOwner, ...] = Field(min_length=1)


@dataclass(frozen=True)
class Fact:
    """1 property value or 1 edge target of a record.

    A property has `value`, an edge has `target` and the edge's `properties`.
    """

    term_iri: str
    value: PropertyValue | None = None
    target: NodeRef | None = None
    properties: Mapping[str, PropertyValue] = field(default_factory=dict)


@dataclass(frozen=True)
class GoldFact:
    """`is_free_text` marks a text with no list of allowed values."""

    fact: Fact
    is_optional: bool
    is_free_text: bool


@dataclass(frozen=True)
class GoldRecord:
    class_iri: str
    facts: tuple[GoldFact, ...]
    scope_facts: tuple[Fact, ...]


@dataclass(frozen=True)
class GoldOwner:
    id: str
    records: tuple[GoldRecord, ...]


@dataclass(frozen=True)
class GoldSet:
    """`scope_terms` holds the IRIs of `scope_fields` in the classes of the slice."""

    scope_terms: frozenset[str]
    scope_fields: tuple[str, ...]
    bar: GoldBar | None
    owners: tuple[GoldOwner, ...]


@dataclass(frozen=True)
class RecordPlace:
    """Where a record stands in its file, for the message of an error."""

    path: Path
    owner_id: str
    number: int

    def build_error(self, field: str | None, cause: str) -> GoldError:
        place = f"owner {self.owner_id!r}, record {self.number}"
        if field is not None:
            place = f"{place}, field {field!r}"
        return GoldError(f"{self.path}: {place}: {cause}")


@dataclass(frozen=True)
class RecordReader:
    """What the fields of 1 record are resolved against."""

    job: Job
    slice_: SchemaSlice
    scope_fields: tuple[str, ...]
    place: RecordPlace


def build_gold_path(universes_dir: Path, universe: str, job_name: str) -> Path:
    return universes_dir / universe / GOLD_DIR_NAME / f"{job_name}{GOLD_SUFFIX}"


def load_gold_set(path: Path, job: Job, slice_: SchemaSlice) -> GoldSet | None:
    """Return the gold set of `path`, or `None` when the file does not exist.

    Raises `GoldError` at the first problem.
    """
    if not path.exists():
        return None
    gold_file = read_gold_file(path)
    scope_terms = find_scope_terms(path, gold_file.scope_fields, slice_)
    counts = Counter(owner.id for owner in gold_file.owner)
    repeated = [owner_id for owner_id, count in counts.items() if count > 1]
    if repeated:
        raise GoldError(f"{path}: owner {repeated[0]!r}: the id is listed more than once")
    owners = []
    for owner in gold_file.owner:
        records = []
        for number, raw in enumerate(owner.record, start=1):
            place = RecordPlace(path, owner.id, number)
            reader = RecordReader(job, slice_, gold_file.scope_fields, place)
            records.append(resolve_record(reader, raw))
        owners.append(GoldOwner(owner.id, tuple(records)))
    return GoldSet(scope_terms, gold_file.scope_fields, gold_file.bar, tuple(owners))


def read_gold_file(path: Path) -> GoldFile:
    try:
        content = tomllib.loads(path.read_text(encoding=TEXT_ENCODING))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise GoldError(f"{path}: cannot read the file: {error}") from error
    try:
        return GoldFile.model_validate(content)
    except ValidationError as error:
        raise GoldError(f"{path}: {error}") from error


def find_scope_terms(
    path: Path, scope_fields: tuple[str, ...], slice_: SchemaSlice
) -> frozenset[str]:
    iris_by_name: dict[str, set[str]] = {}
    for class_term in slice_.classes:
        for term in list_terms(class_term):
            iris_by_name.setdefault(term.name, set()).add(term.iri)
    unknown = [name for name in scope_fields if name not in iris_by_name]
    if unknown:
        raise GoldError(f"{path}: scope_fields: no class of the job has a field {unknown[0]!r}")
    return frozenset(iri for name in scope_fields for iri in iris_by_name[name])


def list_terms(class_term: ClassTerm) -> list[PropertyTerm | EdgeTerm]:
    return [*class_term.properties, *class_term.edges]


def resolve_record(reader: RecordReader, raw: Mapping[str, Any]) -> GoldRecord:
    class_term = find_class(reader, raw.get(CLASS_KEY))
    fields = {name: value for name, value in raw.items() if name not in (CLASS_KEY, OPTIONAL_KEY)}
    term_names = {term.name for term in list_terms(class_term)}
    scope_names = frozenset(reader.scope_fields) & term_names
    optional = read_optional(reader, raw.get(OPTIONAL_KEY, []), fields, scope_names)
    facts: list[GoldFact] = []
    scope_facts: list[Fact] = []
    for name, value in fields.items():
        resolved, is_free_text = resolve_field(reader, class_term, name, value)
        if name in scope_names:
            scope_facts.extend(resolved)
            continue
        facts.extend(GoldFact(fact, name in optional, is_free_text) for fact in resolved)
    if all(fact.is_optional for fact in facts):
        raise reader.place.build_error(None, "the record has no required fact")
    return GoldRecord(class_term.iri, tuple(facts), tuple(scope_facts))


def find_class(reader: RecordReader, name: object) -> ClassTerm:
    for class_term in reader.slice_.classes:
        if class_term.name == name:
            return class_term
    raise reader.place.build_error(CLASS_KEY, f"the job has no class {name!r}")


def read_optional(
    reader: RecordReader,
    raw: object,
    fields: Mapping[str, Any],
    scope_names: frozenset[str],
) -> frozenset[str]:
    if not isinstance(raw, list):
        raise reader.place.build_error(OPTIONAL_KEY, f"expected a list of field names: {raw!r}")
    for name in raw:
        if name not in fields:
            raise reader.place.build_error(OPTIONAL_KEY, f"{name!r} is not a field of the record")
        if name in scope_names:
            raise reader.place.build_error(OPTIONAL_KEY, f"{name!r} is a scope field")
    return frozenset(raw)


def resolve_field(
    reader: RecordReader, class_term: ClassTerm, name: str, raw: object
) -> tuple[tuple[Fact, ...], bool]:
    """Return the facts of 1 field and whether they hold free text."""
    for property_term in class_term.properties:
        if property_term.name == name:
            is_free_text = property_term.value_type is str and property_term.enum is None
            return (resolve_property(reader, property_term, raw),), is_free_text
    for edge in class_term.edges:
        if edge.name == name:
            return resolve_edge(reader, edge, raw), False
    raise reader.place.build_error(name, f"{class_term.name} has no such field in this job")


def resolve_property(reader: RecordReader, term: PropertyTerm, raw: object) -> Fact:
    try:
        value = read_gold_value(term, raw)
    except ValueError as error:
        raise reader.place.build_error(term.name, str(error)) from error
    return Fact(term.iri, value=value)


def read_gold_value(term: PropertyTerm, raw: object) -> PropertyValue:
    """Return `raw` as a value of `term`, an integer for a decimal read as a decimal.

    Raises `ValueError` for another type or a value outside the allowed list.
    """
    if term.value_type is float and type(raw) is int:
        return float(raw)
    if type(raw) is not term.value_type:
        raise ValueError(f"expected {term.value_type.__name__}, got {raw!r}")
    if term.enum is not None and raw not in term.enum:
        raise ValueError(f"{raw!r} is not one of {', '.join(term.enum)}")
    return raw


def resolve_edge(reader: RecordReader, edge: EdgeTerm, raw: object) -> tuple[Fact, ...]:
    entries = raw if isinstance(raw, list) else [raw]
    if len(entries) > 1 and not edge.is_list:
        raise reader.place.build_error(edge.name, "the edge takes 1 target")
    facts: list[Fact] = []
    for entry in entries:
        fact = resolve_target(reader, edge, entry)
        if any(fact.target == earlier.target for earlier in facts):
            raise reader.place.build_error(edge.name, f"a target is listed twice: {entry!r}")
        facts.append(fact)
    return tuple(facts)


def resolve_target(reader: RecordReader, edge: EdgeTerm, entry: object) -> Fact:
    """Return the fact of 1 target, an id or a table with `id`, `class` and edge properties."""
    table = dict(entry) if isinstance(entry, Mapping) else {TARGET_ID_KEY: entry}
    target_id = table.pop(TARGET_ID_KEY, None)
    class_name = table.pop(CLASS_KEY, None)
    if not isinstance(target_id, str):
        raise reader.place.build_error(edge.name, f"a target needs a text id: {entry!r}")
    matches = find_nodes(reader, edge, target_id)
    if class_name is not None:
        matches = tuple(
            node for node in matches if extract_local_name(node.class_iri) == class_name
        )
    if not matches:
        raise reader.place.build_error(edge.name, f"unknown target {target_id!r}")
    if len(matches) > 1:
        classes = ", ".join(extract_local_name(node.class_iri) for node in matches)
        cause = f"{target_id!r} is in {classes}, name 1 with `class`"
        raise reader.place.build_error(edge.name, cause)
    return Fact(edge.iri, target=matches[0], properties=read_edge_values(reader, edge, table))


def find_nodes(reader: RecordReader, edge: EdgeTerm, target_id: str) -> tuple[NodeRef, ...]:
    """Return the A-Box and reference index nodes with this `id` in the edge's range."""
    nodes = (
        *reader.slice_.abox_nodes,
        *reader.job.reference_index.resolve(edge.range_classes, target_id),
    )
    refs = {
        node.node_ref: None
        for node in nodes
        if node.id == target_id and node.class_iri in edge.range_classes
    }
    return tuple(refs)


def read_edge_values(
    reader: RecordReader, edge: EdgeTerm, table: Mapping[str, object]
) -> dict[str, PropertyValue]:
    terms = {term.name: term for term in edge.edge_properties}
    values: dict[str, PropertyValue] = {}
    for name, raw in table.items():
        if name not in terms:
            raise reader.place.build_error(edge.name, f"the edge has no property {name!r}")
        try:
            values[name] = read_gold_value(terms[name], raw)
        except ValueError as error:
            raise reader.place.build_error(edge.name, f"{name}: {error}") from error
    return values
