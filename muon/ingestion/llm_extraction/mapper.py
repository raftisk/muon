"""Turns a filled draft into records, stubs and notes, with no graph read.

Map: `map_draft` resolves the targets of each drafted record through the A-Box and the
job's reference index, asks the job for its `id` and builds its node and edges. A record
that cannot be mapped is dropped with a note. `decide_state` names the outcome.
"""

from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel

from muon.ingestion.batch import NODE_ID_PATTERN, EdgeRecord, NodeRecord, NodeRef, PropertyValue
from muon.ingestion.llm_extraction.draft import (
    ABOX_ID_FIELD,
    NAME_FIELD,
    QUOTE_FIELD,
    TARGET_FIELD,
)
from muon.ingestion.llm_extraction.job import (
    Job,
    MapNote,
    MappedDraft,
    MappedRecord,
    ResolvedLink,
    ResolvedRecord,
)
from muon.ingestion.llm_extraction.slice import ClassTerm, EdgeTerm, PropertyTerm, SchemaSlice
from muon.ontology.model import CORE_NAMESPACE

EXTRACTED_BY = CORE_NAMESPACE + "extractedBy"
ID_FIELD = "id"


class ExtractionState(StrEnum):
    EXTRACTED = "extracted"
    PARTIAL = "partial"
    STAYS_IN_TEXT = "stays_in_text"
    GAP = "gap"
    FAILED = "failed"
    REJECTED = "rejected"


# The states whose stored batch holds records to plan and to score.
PLANNED_STATES = frozenset({ExtractionState.EXTRACTED, ExtractionState.PARTIAL})


class DroppedRecordError(Exception):
    """A drafted record cannot be mapped. `note` says why."""

    def __init__(self, note: MapNote) -> None:
        super().__init__(note.cause)
        self.note = note


def format_extracted_by(job_name: str, prompt_label: str, model: str) -> str:
    return f"{job_name}:{prompt_label}:{model}"


def map_draft(draft: BaseModel, slice_: SchemaSlice, job: Job, extracted_by: str) -> MappedDraft:
    """Map every record of `draft`, keeping the order of the slice and of the draft."""
    mapper = RecordMapper(slice_, job, extracted_by)
    records: dict[NodeRef, MappedRecord] = {}
    stubs: dict[NodeRef, NodeRecord] = {}
    notes: list[MapNote] = []
    for class_term in slice_.classes:
        for drafted in getattr(draft, class_term.name):
            try:
                record, targets = mapper.map_record(class_term, drafted)
            except DroppedRecordError as error:
                notes.append(error.note)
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
    return MappedDraft(
        records=tuple(records.values()), stubs=tuple(stubs.values()), notes=tuple(notes)
    )


class RecordMapper:
    """Maps the drafted records of 1 draft."""

    def __init__(self, slice_: SchemaSlice, job: Job, extracted_by: str) -> None:
        self.slice_ = slice_
        self.job = job
        self.extracted_by = extracted_by

    def map_record(
        self, class_term: ClassTerm, drafted: BaseModel
    ) -> tuple[MappedRecord, tuple[NodeRecord, ...]]:
        """Return the record and the nodes its edges end at."""
        links: list[ResolvedLink] = []
        targets: list[NodeRecord] = []
        for edge in class_term.edges:
            for entry in list_entries(drafted, edge):
                link, target = self.resolve_link(class_term.name, edge, entry)
                if any(is_same_edge(link, earlier) for earlier in links):
                    cause = "the record lists this target twice"
                    raise build_drop(class_term.name, edge.name, target.id, cause)
                links.append(link)
                targets.append(target)
        resolved = ResolvedRecord(
            class_iri=class_term.iri,
            properties=read_values(drafted, class_term.properties, by_iri=True),
            links=tuple(links),
            quote=getattr(drafted, QUOTE_FIELD),
        )
        return self.build_record(class_term.name, resolved), tuple(targets)

    def resolve_link(
        self, class_name: str, edge: EdgeTerm, entry: object
    ) -> tuple[ResolvedLink, NodeRecord]:
        properties: dict[str, PropertyValue] = {}
        if edge.edge_properties and isinstance(entry, BaseModel):
            properties = read_values(entry, edge.edge_properties, by_iri=False)
            entry = getattr(entry, TARGET_FIELD)
        value, matches = self.find_targets(edge, entry)
        if len(matches) != 1:
            found = ", ".join(f"{node.class_iri} {node.id}" for node in matches)
            cause = f"the name matches {len(matches)} nodes: {found}" if matches else "unknown"
            raise build_drop(class_name, edge.name, value, cause)
        target = matches[0]
        link = ResolvedLink(property_iri=edge.iri, target=target.node_ref, properties=properties)
        return link, target

    def find_targets(self, edge: EdgeTerm, entry: object) -> tuple[str, tuple[NodeRecord, ...]]:
        """Return the drafted value and a name-only stub per node it may refer to."""
        name = getattr(entry, NAME_FIELD, None)
        if name is not None:
            return name, self.job.reference_index.resolve(edge.range_classes, name)
        abox_id = entry if isinstance(entry, str) else getattr(entry, ABOX_ID_FIELD)
        matches = tuple(
            NodeRecord(class_iri=node.class_iri, id=node.id, name=node.name)
            for node in self.slice_.abox_nodes
            if node.id == abox_id and node.class_iri in edge.range_classes
        )
        return abox_id, matches

    def build_record(self, class_name: str, resolved: ResolvedRecord) -> MappedRecord:
        node_id = self.job.build_id(resolved)
        if not NODE_ID_PATTERN.fullmatch(node_id):
            raise build_drop(class_name, ID_FIELD, node_id, "the job built an invalid id")
        node = NodeRecord(
            class_iri=resolved.class_iri,
            id=node_id,
            name=node_id,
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


def list_entries(drafted: BaseModel, edge: EdgeTerm) -> Sequence[object]:
    value = getattr(drafted, edge.name)
    if edge.is_list:
        return list(value)
    return [] if value is None else [value]


def read_values(
    drafted: BaseModel, terms: Sequence[PropertyTerm], *, by_iri: bool
) -> dict[str, PropertyValue]:
    """Return the non-null values of `terms`, keyed by IRI or by local name."""
    values = {(term.iri if by_iri else term.name): getattr(drafted, term.name) for term in terms}
    return {key: value for key, value in values.items() if value is not None}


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
