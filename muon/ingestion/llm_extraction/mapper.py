"""Turns a filled draft into records, stubs and notes, with no graph read.

Map: `map_draft` resolves the targets of each drafted record through the A-Box and the
job's reference index and fills in the inherited facts. It fills an empty version field
(`fill_versions`), joins the records that differ only in their versions (`merge_versions`),
asks the job for each `id` and checks each record against the shapes (`ShapeChecker`). The
id comes after the inherited facts and the join, so a null field and its inherited value give
1 id. A record that fails a step is dropped with a note. Decimals arrive as written text and
leave as numbers. The node name is the subject and the description of the model, and `name_records`
makes equal names distinct. An identical link listed twice is kept once, with a note. A target
that names no node, or that is listed twice with different values, costs only its link on an
edge that allows it. `decide_state` names the outcome.
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel
from rdflib import Graph

from muon.ingestion.batch import (
    NODE_ID_PATTERN,
    EdgeRecord,
    GraphBatch,
    NodeRecord,
    NodeRef,
    PropertyValue,
)
from muon.ingestion.llm_extraction.draft import (
    ABOX_ID_FIELD,
    NAME_FIELD,
    QUOTE_FIELD,
    RECORD_DESCRIPTION_FIELD,
    TARGET_FIELD,
)
from muon.ingestion.llm_extraction.job import (
    InputItem,
    Job,
    MapNote,
    MappedDraft,
    MappedRecord,
    ResolvedLink,
    ResolvedRecord,
    VersionTerms,
)
from muon.ingestion.llm_extraction.number_text import parse_number
from muon.ingestion.llm_extraction.slice import (
    ClassTerm,
    EdgeTerm,
    PropertyTerm,
    SchemaSlice,
    SliceSources,
    TargetSet,
)
from muon.ingestion.llm_extraction.versions import (
    VersionIndex,
    describe_versions,
    fill_versions,
    merge_versions,
)
from muon.ontology.model import CORE_NAMESPACE
from muon.plugins import UniverseManifest
from muon.validation.projection import ProjectionRules, build_projection_rules, project_batch
from muon.validation.report import Violation
from muon.validation.shapes import run_shapes, select_shapes

EXTRACTED_BY = CORE_NAMESPACE + "extractedBy"
ID_FIELD = "id"


class ExtractionState(StrEnum):
    EXTRACTED = "extracted"
    PARTIAL = "partial"
    STAYS_IN_TEXT = "stays_in_text"
    GAP = "gap"
    FAILED = "failed"
    REJECTED = "rejected"


# The states whose stored batch holds records.
RECORD_STATES = frozenset({ExtractionState.EXTRACTED, ExtractionState.PARTIAL})
# The states of an answer that replaces what the job wrote for its input before. The states
# outside RECORD_STATES write nothing in its place.
REPLACING_STATES = RECORD_STATES | {ExtractionState.GAP, ExtractionState.STAYS_IN_TEXT}


LEFT_OUT_SUFFIX = ", link left out"
REPEATED_CAUSE = "the record lists this target twice"
KEPT_ONCE_CAUSE = f"{REPEATED_CAUSE}, 1 link kept"
MAX_DESCRIPTION_LENGTH = 120  # characters of the part the model writes
NAMED_BY_ID_SUFFIX = ", the record is named by its id"


class DroppedRecordError(Exception):
    """A drafted record cannot be mapped. `notes` say why."""

    def __init__(self, *notes: MapNote) -> None:
        super().__init__("; ".join(note.cause for note in notes))
        self.notes = notes


@dataclass(frozen=True)
class ShapeChecker:
    """Checks 1 record at a time against the shapes of its class, offline."""

    sources: SliceSources
    shapes: Graph
    rules: ProjectionRules

    def check(self, record: MappedRecord, targets: Sequence[NodeRecord]) -> tuple[Violation, ...]:
        """Return the shape violations of a record. `targets` are the nodes its edges end at."""
        model = self.sources.model
        batch = GraphBatch(
            universe=model.universe,
            scope=frozenset({record.node.class_iri}),
            nodes=(record.node, *{target.node_ref: target for target in targets}.values()),
            edges=record.edges,
        )
        projected = project_batch(batch, model, self.rules)
        return run_shapes(projected, self.shapes, self.sources.tbox)


def build_shape_checker(
    sources: SliceSources, manifest: UniverseManifest, owned_classes: frozenset[str]
) -> ShapeChecker:
    return ShapeChecker(
        sources=sources,
        shapes=select_shapes(
            sources.shapes, owned_classes, sources.model, manifest.shapes_namespace
        ),
        rules=build_projection_rules(manifest, sources.abox),
    )


@dataclass(frozen=True)
class MapTools:
    """What every draft of a job is mapped with. `extracted_by` is the stamp of a record."""

    slice_: SchemaSlice
    job: Job
    checker: ShapeChecker
    extracted_by: str
    versions: VersionIndex


def format_extracted_by(job_name: str, prompt_label: str, model: str) -> str:
    return f"{job_name}:{prompt_label}:{model}"


def map_draft(draft: BaseModel, item: InputItem, tools: MapTools) -> MappedDraft:
    """Map every record of `draft`, keeping the order of the slice and of the draft."""
    mapper = RecordMapper(item, tools)
    records: dict[NodeRef, MappedRecord] = {}
    stubs: dict[NodeRef, NodeRecord] = {}
    notes: list[MapNote] = []
    for class_term in tools.slice_.classes:
        resolved_records = []
        for drafted in getattr(draft, class_term.name):
            try:
                resolved, left_out = mapper.resolve_record(class_term, drafted)
            except DroppedRecordError as error:
                notes.extend(error.notes)
                continue
            resolved_records.append(resolved)
            notes.extend(left_out)
        for resolved in mapper.join_versions(resolved_records):
            try:
                record, targets = mapper.finish_record(class_term.name, resolved)
            except DroppedRecordError as error:
                notes.extend(error.notes)
                continue
            node_ref = record.node.node_ref
            if node_ref in records:
                notes.append(
                    MapNote(
                        class_name=class_term.name,
                        field=ID_FIELD,
                        value=node_ref.id,
                        cause="an earlier record of the draft has this id",
                    )
                )
                continue
            records[node_ref] = record
            stubs.update({target.node_ref: target for target in targets})
    named = tuple(records.values())
    return MappedDraft(
        records=name_records(named, describe_records(named, tools)),
        stubs=tuple(stubs.values()),
        notes=tuple(notes),
    )


def describe_records(records: Sequence[MappedRecord], tools: MapTools) -> Mapping[NodeRef, str]:
    """Return the versions of each record in words."""
    terms = tools.job.versions
    if terms is None:
        return {}
    return {
        record.node.node_ref: describe_versions(
            (edge.end for edge in record.edges if edge.property_iri == terms.field),
            tools.versions,
        )
        for record in records
    }


def name_records(
    records: Sequence[MappedRecord], versions: Mapping[NodeRef, str]
) -> tuple[MappedRecord, ...]:
    """Make the names of a draft distinct: by the versions of the records that share one,
    and then by the hash part of their ids."""
    described = suffix_shared_names(records, lambda record: versions.get(record.node.node_ref, ""))
    return suffix_shared_names(described, lambda record: read_id_hash(record.node.id))


def suffix_shared_names(
    records: Sequence[MappedRecord], read_suffix: Callable[[MappedRecord], str]
) -> tuple[MappedRecord, ...]:
    """Add its suffix in brackets to each name that 2 records share."""
    counts = Counter(record.node.name for record in records)
    named = []
    for record in records:
        suffix = read_suffix(record)
        if counts[record.node.name] > 1 and suffix:
            record = rename_record(record, f"{record.node.name} ({suffix})")
        named.append(record)
    return tuple(named)


def read_id_hash(node_id: str) -> str:
    """Return what follows the subject in an id, or the whole id."""
    return node_id.partition(":")[2] or node_id


def rename_record(record: MappedRecord, name: str) -> MappedRecord:
    return record.model_copy(update={"node": record.node.model_copy(update={"name": name})})


class RecordMapper:
    """Maps the drafted records of 1 draft."""

    def __init__(self, item: InputItem, tools: MapTools) -> None:
        self.item = item
        self.slice_ = tools.slice_
        self.job = tools.job
        self.checker = tools.checker
        self.extracted_by = tools.extracted_by
        self.versions = tools.versions
        self.nodes = {fact.target.node_ref: fact.target for fact in item.inherited if fact.target}

    def resolve_record(
        self, class_term: ClassTerm, drafted: BaseModel
    ) -> tuple[ResolvedRecord, tuple[MapNote, ...]]:
        """Return the record with its targets and inherited facts, and a note per part left
        out or listed twice."""
        links: list[ResolvedLink] = []
        left_out: list[MapNote] = []
        for edge in class_term.edges:
            for entry in list_entries(drafted, edge):
                try:
                    link, target = self.resolve_link(class_term.name, edge, entry)
                except DroppedRecordError as error:
                    if not edge.can_skip_unknown:
                        raise
                    left_out.extend(
                        note.model_copy(update={"cause": note.cause + LEFT_OUT_SUFFIX})
                        for note in error.notes
                    )
                    continue
                if link in links:
                    note = MapNote(
                        class_name=class_term.name,
                        field=edge.name,
                        value=target.id,
                        cause=KEPT_ONCE_CAUSE,
                    )
                    if note not in left_out:
                        left_out.append(note)
                    continue
                if any(is_same_edge(link, earlier) for earlier in links):
                    if not edge.can_skip_unknown:
                        raise build_drop(class_term.name, edge.name, target.id, REPEATED_CAUSE)
                    left_out.append(
                        MapNote(
                            class_name=class_term.name,
                            field=edge.name,
                            value=target.id,
                            cause=REPEATED_CAUSE + LEFT_OUT_SUFFIX,
                        )
                    )
                    continue
                links.append(link)
                self.nodes[target.node_ref] = target
        name, name_notes = read_description(
            class_term.name, getattr(drafted, RECORD_DESCRIPTION_FIELD)
        )
        left_out.extend(name_notes)
        resolved = ResolvedRecord(
            class_iri=class_term.iri,
            properties=read_values(drafted, class_term.properties, class_term.name, by_iri=True),
            links=tuple(links),
            quote=getattr(drafted, QUOTE_FIELD),
            name=name,
        )
        return fill_inherited(resolved, class_term, self.item), tuple(left_out)

    def join_versions(self, records: Sequence[ResolvedRecord]) -> Sequence[ResolvedRecord]:
        """Fill each empty version field and join the records that state 1 fact."""
        terms = self.job.versions
        if terms is None:
            return records
        since = find_since(self.item, terms)
        filled = [fill_versions(record, terms, since, self.versions) for record in records]
        for record in filled:
            for link in record.links:
                if link.property_iri == terms.field and link.target not in self.nodes:
                    self.nodes[link.target] = NodeRecord(
                        class_iri=link.target.class_iri,
                        id=link.target.id,
                        name=self.versions.names[link.target],
                    )
        return merge_versions(filled, terms, self.versions)

    def finish_record(
        self, class_name: str, resolved: ResolvedRecord
    ) -> tuple[MappedRecord, tuple[NodeRecord, ...]]:
        """Return the checked record and the nodes its edges end at."""
        targets = tuple(self.nodes[link.target] for link in resolved.links)
        record = self.build_record(class_name, resolved)
        violations = self.checker.check(record, targets)
        if violations:
            raise DroppedRecordError(
                *(
                    MapNote(
                        class_name=class_name,
                        field=violation.rule_id,
                        value=record.node.id,
                        cause=violation.message,
                    )
                    for violation in violations
                )
            )
        return record, targets

    def resolve_link(
        self, class_name: str, edge: EdgeTerm, entry: object
    ) -> tuple[ResolvedLink, NodeRecord]:
        properties: dict[str, PropertyValue] = {}
        if edge.edge_properties and isinstance(entry, BaseModel):
            properties = read_values(entry, edge.edge_properties, class_name, by_iri=False)
            entry = getattr(entry, TARGET_FIELD)
        value, matches = self.find_targets(select_targets(edge, properties), entry)
        if len(matches) != 1:
            found = ", ".join(f"{node.class_iri} {node.id}" for node in matches)
            cause = f"the name matches {len(matches)} nodes: {found}" if matches else "unknown"
            raise build_drop(class_name, edge.name, value, cause)
        target = matches[0]
        link = ResolvedLink(property_iri=edge.iri, target=target.node_ref, properties=properties)
        return link, target

    def find_targets(self, targets: TargetSet, entry: object) -> tuple[str, tuple[NodeRecord, ...]]:
        """Return the drafted value and a name-only stub per node it may refer to."""
        name = getattr(entry, NAME_FIELD, None)
        if name is not None:
            index = self.job.reference_index
            matches = index.resolve(targets.name_classes, name)
            return name, matches or index.resolve(targets.range_classes, name)
        text = entry if isinstance(entry, str) else getattr(entry, ABOX_ID_FIELD)
        refs = {choice.node_ref for choice in targets.choices if choice.text == text}
        matches = tuple(
            NodeRecord(class_iri=node.class_iri, id=node.id, name=node.name)
            for node in self.slice_.abox_nodes
            if node.node_ref in refs
        )
        return text, matches

    def build_record(self, class_name: str, resolved: ResolvedRecord) -> MappedRecord:
        node_id = self.job.build_id(self.item, resolved)
        if not NODE_ID_PATTERN.fullmatch(node_id):
            raise build_drop(class_name, ID_FIELD, node_id, "the job built an invalid id")
        node = NodeRecord(
            class_iri=resolved.class_iri,
            id=node_id,
            name=f"{self.item.name}: {resolved.name or node_id}",
            properties={**resolved.properties, EXTRACTED_BY: self.extracted_by},
        )
        edges = tuple(
            EdgeRecord(
                property_iri=link.property_iri,
                start=node.node_ref,
                end=link.target,
                properties=link.properties,
            )
            for link in resolved.links
        )
        return MappedRecord(node=node, edges=edges, quote=resolved.quote)


def find_since(item: InputItem, terms: VersionTerms) -> NodeRef | None:
    """Return the first version of the subject, or `None` when the input does not state it."""
    return next(
        (
            fact.target.node_ref
            for fact in item.inherited
            if fact.property_iri == terms.since and fact.target is not None
        ),
        None,
    )


def select_targets(edge: EdgeTerm, properties: Mapping[str, PropertyValue]) -> TargetSet:
    """Return the targets of the group of the drafted value, or of the edge with no group."""
    for group in edge.groups:
        if properties.get(group.property_name) in group.values:
            return group.targets
    return edge.targets


def fill_inherited(
    resolved: ResolvedRecord, class_term: ClassTerm, item: InputItem
) -> ResolvedRecord:
    """Add each inherited fact whose field the class has and the record leaves empty."""
    fields = {
        *(term.iri for term in class_term.properties),
        *(edge.iri for edge in class_term.edges),
    }
    filled = {*resolved.properties, *(link.property_iri for link in resolved.links)}
    missing = [fact for fact in item.inherited if fact.property_iri in fields - filled]
    return resolved.model_copy(
        update={
            "properties": {
                **resolved.properties,
                **{fact.property_iri: fact.value for fact in missing if fact.value is not None},
            },
            "links": (
                *resolved.links,
                *(
                    ResolvedLink(
                        property_iri=fact.property_iri, target=fact.target.node_ref, properties={}
                    )
                    for fact in missing
                    if fact.target is not None
                ),
            ),
        }
    )


def list_entries(drafted: BaseModel, edge: EdgeTerm) -> Sequence[object]:
    value = getattr(drafted, edge.name)
    if edge.is_list:
        return list(value)
    return [] if value is None else [value]


def read_values(
    drafted: BaseModel, terms: Sequence[PropertyTerm], class_name: str, *, by_iri: bool
) -> dict[str, PropertyValue]:
    """Return the non-null values of `terms`, keyed by IRI or by local name.

    Raises `DroppedRecordError` for a decimal that is not 1 written number.
    """
    values: dict[str, PropertyValue] = {}
    for term in terms:
        value = getattr(drafted, term.name)
        if value is None:
            continue
        if term.value_type is float:
            value = read_number(class_name, term.name, value)
        values[term.iri if by_iri else term.name] = value
    return values


def read_number(class_name: str, field: str, text: str) -> float:
    try:
        return parse_number(text)
    except ValueError as error:
        raise build_drop(class_name, field, text, str(error)) from error


def read_description(class_name: str, written: str) -> tuple[str, tuple[MapNote, ...]]:
    """Return the description on 1 line, or an empty text and a note that says why."""
    name = " ".join(written.split())
    if not name:
        cause = "the record has no description"
    elif len(name) > MAX_DESCRIPTION_LENGTH:
        cause = f"the description has {len(name)} characters, over {MAX_DESCRIPTION_LENGTH}"
    else:
        return name, ()
    note = MapNote(
        class_name=class_name,
        field=RECORD_DESCRIPTION_FIELD,
        value=name,
        cause=cause + NAMED_BY_ID_SUFFIX,
    )
    return "", (note,)


def is_same_edge(link: ResolvedLink, other: ResolvedLink) -> bool:
    return link.property_iri == other.property_iri and link.target == other.target


def build_drop(class_name: str, field: str, value: str, cause: str) -> DroppedRecordError:
    return DroppedRecordError(MapNote(class_name=class_name, field=field, value=value, cause=cause))


def decide_state(mapped: MappedDraft, proposal_count: int) -> ExtractionState:
    """Return the state of a mapped draft. A dropped record counts as a gap, and an answer
    with nothing in it means that the text states no fact."""
    has_gap = proposal_count > 0 or bool(mapped.notes)
    if mapped.records:
        return ExtractionState.PARTIAL if has_gap else ExtractionState.EXTRACTED
    return ExtractionState.GAP if has_gap else ExtractionState.STAYS_IN_TEXT
