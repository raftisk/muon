"""The gold set of a job: hand-checked correct records for some of its input owners.

Map: `load_gold_set` reads `gold/<job>.toml` of a universe and checks every record against
the job's slice. A record may list alternative forms of itself, and a draft is right
when it matches any of them. The file models (`GoldFile`) mirror the TOML and the resolved types
(`GoldSet`) carry IRIs and nodes. `score_gold` pairs the stored records of each gold owner
with its gold records and returns a `GoldScore`.
"""

import math
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from muon.files import TEXT_ENCODING
from muon.ingestion.batch import GraphBatch, NodeRef, PropertyValue
from muon.ingestion.llm_extraction.draft import UNMODELLED_FIELD
from muon.ingestion.llm_extraction.job import InputItem, Job, compute_input_hash
from muon.ingestion.llm_extraction.mapper import (
    EXTRACTED_BY,
    RECORD_STATES,
    ExtractionState,
)
from muon.ingestion.llm_extraction.slice import ClassTerm, EdgeTerm, PropertyTerm, SchemaSlice
from muon.ingestion.llm_extraction.store import Artifact, read_artifact
from muon.ontology.model import extract_local_name

GOLD_DIR_NAME = "gold"
GOLD_SUFFIX = ".toml"
CLASS_KEY = "class"
OPTIONAL_KEY = "optional"
ALTERNATIVE_KEY = "alternative"
RECORD_KEYS = frozenset({CLASS_KEY, OPTIONAL_KEY, ALTERNATIVE_KEY})
TARGET_ID_KEY = "id"
NUMBER_TOLERANCE = 0.02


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
    """`has_unmodelled` marks a text with a fact that no record can state."""

    id: str
    note: str | None = None
    has_unmodelled: bool = False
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
    """`alternatives` are other forms of the record with the same meaning."""

    class_iri: str
    facts: tuple[GoldFact, ...]
    scope_facts: tuple[Fact, ...]
    alternatives: tuple["GoldRecord", ...] = ()

    @property
    def forms(self) -> tuple["GoldRecord", ...]:
        return (self, *self.alternatives)


@dataclass(frozen=True)
class GoldOwner:
    id: str
    records: tuple[GoldRecord, ...]
    has_unmodelled: bool = False


@dataclass(frozen=True)
class GoldSet:
    """`scope_terms` holds the IRIs of `scope_fields` in the classes of the slice."""

    scope_terms: frozenset[str]
    scope_fields: tuple[str, ...]
    bar: GoldBar | None
    owners: tuple[GoldOwner, ...]


@dataclass(frozen=True)
class DraftedRecord:
    node: NodeRef
    facts: tuple[Fact, ...]
    scope_facts: tuple[Fact, ...]


@dataclass(frozen=True)
class RecordMatch:
    """A gold record and the drafted record paired with it.

    `missing` holds the gold facts the draft lacks and `extra` the drafted facts the gold
    record does not allow. Scope facts are counted apart.
    """

    gold: GoldRecord
    drafted: DraftedRecord
    missing: tuple[Fact, ...]
    extra: tuple[Fact, ...]
    missing_scope: tuple[Fact, ...]
    extra_scope: tuple[Fact, ...]

    @property
    def is_right(self) -> bool:
        return not self.missing and not self.extra

    @property
    def has_right_scope(self) -> bool:
        return not self.missing_scope and not self.extra_scope

    @property
    def found_count(self) -> int:
        """Return how many required gold facts the draft holds."""
        missing = sum(
            not gold_fact.is_optional and gold_fact.fact in self.missing
            for gold_fact in self.gold.facts
        )
        return count_required(self.gold) - missing


@dataclass(frozen=True)
class OwnerScore:
    """The records of 1 gold owner. `states` holds each input key with its state.

    `is_unmodelled_found` says whether an answer lists an unmodelled fact, and is `None`
    when the gold owner does not ask for one.
    """

    id: str
    states: tuple[tuple[str, ExtractionState], ...]
    matches: tuple[RecordMatch, ...]
    missing: tuple[GoldRecord, ...]
    extra: tuple[DraftedRecord, ...]
    is_unmodelled_found: bool | None = None

    @property
    def has_errors(self) -> bool:
        has_wrong = any(not match.is_right or not match.has_right_scope for match in self.matches)
        return has_wrong or bool(self.missing or self.extra) or self.is_unmodelled_found is False


@dataclass(frozen=True)
class Ratio:
    count: int
    total: int

    @property
    def value(self) -> float | None:
        return self.count / self.total if self.total else None


@dataclass(frozen=True)
class GoldScore:
    """The counts pooled over the scored owners.

    `waiting` are the owners with an input not answered yet, `without_input` those the job
    has no input for.
    """

    scope_fields: tuple[str, ...]
    bar: GoldBar | None
    owners: tuple[OwnerScore, ...]
    waiting: tuple[str, ...]
    without_input: tuple[str, ...]

    @property
    def precision(self) -> Ratio:
        drafted = sum(len(owner.matches) + len(owner.extra) for owner in self.owners)
        return Ratio(len(self.list_right_matches()), drafted)

    @property
    def recall(self) -> Ratio:
        gold = sum(len(owner.matches) + len(owner.missing) for owner in self.owners)
        return Ratio(len(self.list_right_matches()), gold)

    @property
    def coverage(self) -> Ratio:
        found = sum(match.found_count for owner in self.owners for match in owner.matches)
        total = sum(
            count_required(record)
            for owner in self.owners
            for record in (*(match.gold for match in owner.matches), *owner.missing)
        )
        return Ratio(found, total)

    @property
    def scope(self) -> Ratio:
        right = self.list_right_matches()
        return Ratio(sum(match.has_right_scope for match in right), len(right))

    @property
    def unmodelled(self) -> Ratio:
        """Count the owners with an unmodelled fact among those that ask for one."""
        found = [
            owner.is_unmodelled_found
            for owner in self.owners
            if owner.is_unmodelled_found is not None
        ]
        return Ratio(sum(found), len(found))

    def list_right_matches(self) -> list[RecordMatch]:
        return [match for owner in self.owners for match in owner.matches if match.is_right]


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
            records.append(resolve_forms(reader, raw))
        owners.append(GoldOwner(owner.id, tuple(records), owner.has_unmodelled))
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


def resolve_forms(reader: RecordReader, raw: Mapping[str, Any]) -> GoldRecord:
    """Return the record with its alternative forms.

    An alternative is the record with the fields it names replaced. An empty list drops an
    edge.
    """
    main = {name: value for name, value in raw.items() if name != ALTERNATIVE_KEY}
    changes = raw.get(ALTERNATIVE_KEY, [])
    if not isinstance(changes, list) or not all(isinstance(change, dict) for change in changes):
        raise reader.place.build_error(ALTERNATIVE_KEY, f"expected a list of tables: {changes!r}")
    if any(RECORD_KEYS & change.keys() for change in changes):
        cause = f"an alternative takes fields only, not {', '.join(sorted(RECORD_KEYS))}"
        raise reader.place.build_error(ALTERNATIVE_KEY, cause)
    alternatives = tuple(resolve_record(reader, {**main, **change}) for change in changes)
    return replace(resolve_record(reader, main), alternatives=alternatives)


def resolve_record(reader: RecordReader, raw: Mapping[str, Any]) -> GoldRecord:
    class_term = find_class(reader, raw.get(CLASS_KEY))
    fields = {name: value for name, value in raw.items() if name not in RECORD_KEYS}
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
        *reader.job.reference_index.resolve(edge.targets.range_classes, target_id),
    )
    refs = {
        node.node_ref: None
        for node in nodes
        if node.id == target_id and node.class_iri in edge.targets.range_classes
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


def score_gold(gold: GoldSet, items: Sequence[InputItem], folder: Path) -> GoldScore:
    """Compare the stored answers of the job folder with the gold set.

    Only the artifacts of gold owners are read. An owner is scored when every input it has
    is answered for its current text.
    """
    owners: list[OwnerScore] = []
    waiting: list[str] = []
    without_input: list[str] = []
    for owner in gold.owners:
        inputs = [item for item in items if item.owner.id == owner.id]
        if not inputs:
            without_input.append(owner.id)
            continue
        artifacts = read_current_artifacts(folder, inputs)
        if artifacts is None:
            waiting.append(owner.id)
            continue
        owners.append(score_owner(owner, artifacts, gold.scope_terms))
    return GoldScore(
        scope_fields=gold.scope_fields,
        bar=gold.bar,
        owners=tuple(owners),
        waiting=tuple(waiting),
        without_input=tuple(without_input),
    )


def read_current_artifacts(folder: Path, items: Sequence[InputItem]) -> list[Artifact] | None:
    """Return the artifact of every item, or `None` when one is absent or of an older text."""
    artifacts = []
    for item in items:
        artifact = read_artifact(folder, item.key)
        if artifact is None or artifact.input_hash != compute_input_hash(item):
            return None
        artifacts.append(artifact)
    return artifacts


def score_owner(
    owner: GoldOwner, artifacts: Sequence[Artifact], scope_terms: frozenset[str]
) -> OwnerScore:
    drafted = {
        record.node: record
        for artifact in artifacts
        if artifact.state in RECORD_STATES and artifact.batch is not None
        for record in read_drafted_records(artifact.batch, scope_terms)
    }
    records = tuple(drafted.values())
    matches = pair_records(owner.records, records)
    paired_gold = [match.gold for match in matches]
    paired_nodes = {match.drafted.node for match in matches}
    return OwnerScore(
        id=owner.id,
        states=tuple((artifact.key, artifact.state) for artifact in artifacts),
        matches=matches,
        missing=tuple(
            record
            for record in owner.records
            if not any(form is done for form in record.forms for done in paired_gold)
        ),
        extra=tuple(record for record in records if record.node not in paired_nodes),
        is_unmodelled_found=has_unmodelled_fact(artifacts) if owner.has_unmodelled else None,
    )


def has_unmodelled_fact(artifacts: Sequence[Artifact]) -> bool:
    return any((artifact.draft or {}).get(UNMODELLED_FIELD) for artifact in artifacts)


def read_drafted_records(
    batch: GraphBatch, scope_terms: frozenset[str]
) -> tuple[DraftedRecord, ...]:
    """Return the owned nodes with their properties and outgoing edges as facts."""
    records = []
    for node in batch.owner_nodes:
        facts = [
            Fact(property_iri, value=value)
            for property_iri, value in node.properties.items()
            if property_iri != EXTRACTED_BY
        ]
        facts += [
            Fact(edge.property_iri, target=edge.end, properties=edge.properties)
            for edge in batch.edges
            if edge.start == node.node_ref and edge.property_iri != EXTRACTED_BY
        ]
        records.append(
            DraftedRecord(
                node=node.node_ref,
                facts=tuple(fact for fact in facts if fact.term_iri not in scope_terms),
                scope_facts=tuple(fact for fact in facts if fact.term_iri in scope_terms),
            )
        )
    return tuple(records)


def pair_records(
    gold_records: Sequence[GoldRecord], drafted_records: Sequence[DraftedRecord]
) -> tuple[RecordMatch, ...]:
    """Join each record at most once within its class, the best pairs first.

    Right pairs come first, then the pairs with the most shared required facts, then those
    with equal scope, then file order. Records with no shared fact stay unpaired.
    """
    candidates = []
    for gold_index, gold in enumerate(gold_records):
        for drafted_index, drafted in enumerate(drafted_records):
            match = find_best_match(gold, drafted)
            if match is not None:
                candidates.append((rank_match(match), gold_index, drafted_index, match))
    paired: list[tuple[int, int, RecordMatch]] = []
    for _, gold_index, drafted_index, match in sorted(candidates, key=lambda entry: entry[:3]):
        if any(gold_index == used or drafted_index == taken for used, taken, _ in paired):
            continue
        paired.append((gold_index, drafted_index, match))
    return tuple(match for _, _, match in sorted(paired, key=lambda entry: entry[0]))


def find_best_match(gold: GoldRecord, drafted: DraftedRecord) -> RecordMatch | None:
    """Return the match of the closest form, or `None` when no form shares a fact."""
    if gold.class_iri != drafted.node.class_iri:
        return None
    matches = (match_facts(form, drafted) for form in gold.forms)
    return min((match for match in matches if match.found_count), key=rank_match, default=None)


def rank_match(match: RecordMatch) -> tuple[bool, int, bool]:
    """Return the sort key of a match, the best first."""
    return (not match.is_right, -match.found_count, not match.has_right_scope)


def match_facts(gold: GoldRecord, drafted: DraftedRecord) -> RecordMatch:
    """Compare the facts of 2 records.

    An optional field may be absent. When the draft holds it, it must hold all of it.
    """
    unused = list(drafted.facts)
    unmatched: list[GoldFact] = []
    for gold_fact in gold.facts:
        found = next((fact for fact in unused if is_same_fact(gold_fact, fact)), None)
        if found is None:
            unmatched.append(gold_fact)
        else:
            unused.remove(found)
    drafted_terms = {fact.term_iri for fact in drafted.facts}
    missing = tuple(
        gold_fact.fact
        for gold_fact in unmatched
        if not gold_fact.is_optional or gold_fact.fact.term_iri in drafted_terms
    )
    missing_scope, extra_scope = compare_scope(gold.scope_facts, drafted.scope_facts)
    return RecordMatch(gold, drafted, missing, tuple(unused), missing_scope, extra_scope)


def compare_scope(
    expected: Sequence[Fact], drafted: Sequence[Fact]
) -> tuple[tuple[Fact, ...], tuple[Fact, ...]]:
    """Return the scope facts that are missing and those that are extra."""
    missing = tuple(
        fact
        for fact in expected
        if not any(is_same_fact(GoldFact(fact, False, False), other) for other in drafted)
    )
    extra = tuple(
        other
        for other in drafted
        if not any(is_same_fact(GoldFact(fact, False, False), other) for fact in expected)
    )
    return missing, extra


def is_same_fact(gold_fact: GoldFact, drafted: Fact) -> bool:
    """Whether a drafted fact states the gold one. Free text is compared by presence."""
    expected = gold_fact.fact
    if expected.term_iri != drafted.term_iri or expected.target != drafted.target:
        return False
    if expected.target is None:
        return gold_fact.is_free_text or is_same_value(expected.value, drafted.value)
    return expected.properties.keys() == drafted.properties.keys() and all(
        is_same_value(value, drafted.properties[name])
        for name, value in expected.properties.items()
    )


def is_same_value(expected: PropertyValue | None, drafted: PropertyValue | None) -> bool:
    """Compare 2 values. Decimals may differ by `NUMBER_TOLERANCE` of the larger one."""
    if isinstance(expected, bool) or isinstance(drafted, bool):
        return type(expected) is type(drafted) and expected == drafted
    if isinstance(expected, int | float) and isinstance(drafted, int | float):
        if isinstance(expected, float) or isinstance(drafted, float):
            return math.isclose(expected, drafted, rel_tol=NUMBER_TOLERANCE)
    return expected == drafted


def count_required(record: GoldRecord) -> int:
    return sum(not gold_fact.is_optional for gold_fact in record.facts)
