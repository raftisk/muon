"""A job built from 1 `[[extraction]]` entry of a universe manifest, with no code of its own.

Map: `build_job` resolves the names of the entry against the ontology, builds the slice
spec, the write policy and the inputs, and stops at the first name that fits nothing, so a
broken entry costs no model call. `ConfiguredJob` builds the ids and the batches.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from muon.ingestion.batch import EdgeRecord, GraphBatch, NodeRecord, NodeRef
from muon.ingestion.llm_extraction.job import (
    ClassSlice,
    EdgeSlice,
    InputItem,
    JobError,
    MappedDraft,
    ReferenceIndex,
    ResolvedRecord,
    SliceSpec,
    SubjectText,
    TextSection,
    VersionTerms,
)
from muon.ingestion.llm_extraction.mapper import EXTRACTED_BY
from muon.ingestion.llm_extraction.slice import (
    SliceError,
    SliceSources,
    TargetKind,
    build_slice,
)
from muon.ingestion.policy import WritePolicy
from muon.ontology.model import CORE_NAMESPACE, extract_local_name
from muon.plugins import ExtractionEntry, ExtractionNotes, UniverseManifest

EXPECTED_OUTPUT_TOKENS = 1500  # per input, until the folder holds a measured answer
ID_HASH_LENGTH = 8


@dataclass(frozen=True)
class JobInputs:
    """What the source and the plugin give the job of an entry.

    `build_index` reads every page, so it is called only when a target takes names. `notes`
    are the extraction notes by local name.
    """

    texts: Sequence[SubjectText]
    build_index: Callable[[], ReferenceIndex] | None = None
    notes: ExtractionNotes = ExtractionNotes(notes={})


class NoReferenceIndex:
    """Finds nothing: every target of an entry is an A-Box id, so no name is looked up."""

    def resolve(self, class_iris: frozenset[str], name: str) -> tuple[NodeRecord, ...]:
        return ()


@dataclass(frozen=True)
class ConfiguredJob:
    """The `Job` of 1 entry."""

    name: str
    universe: str
    slice_spec: SliceSpec
    policy: WritePolicy
    link_iri: str
    items: tuple[InputItem, ...]
    versions: VersionTerms | None = None
    detail_fields: tuple[str, ...] = ()
    expected_output_tokens: int = EXPECTED_OUTPUT_TOKENS
    reference_index: ReferenceIndex = NoReferenceIndex()

    def load_items(self) -> tuple[InputItem, ...]:
        return self.items

    def build_id(self, item: InputItem, record: ResolvedRecord) -> str:
        """Return `{subject id}:{hash}`, over everything the record states but its quote."""
        links = [
            [
                link.property_iri,
                link.target.class_iri,
                link.target.id,
                sorted(link.properties.items()),
            ]
            for link in record.links
        ]
        parts = [
            record.class_iri,
            sorted(record.properties.items()),
            sorted(links, key=lambda link: json.dumps(link, ensure_ascii=False)),
        ]
        text = json.dumps(parts, ensure_ascii=False)
        return f"{item.key}:{hashlib.sha256(text.encode()).hexdigest()[:ID_HASH_LENGTH]}"

    def build_batch(self, item: InputItem, mapped: MappedDraft) -> GraphBatch | None:
        """Return the records with their targets and 1 link edge each from the subject."""
        if not mapped.records:
            return None
        subject = NodeRecord(class_iri=item.owner.class_iri, id=item.owner.id, name=item.name)
        stubs = {stub.node_ref: stub for stub in (subject, *mapped.stubs)}
        links = (
            EdgeRecord(property_iri=self.link_iri, start=item.owner, end=record.node.node_ref)
            for record in mapped.records
        )
        return GraphBatch(
            universe=self.universe,
            scope=self.policy.owned_classes,
            nodes=(*(record.node for record in mapped.records), *stubs.values()),
            edges=(*(edge for record in mapped.records for edge in record.edges), *links),
        )


def build_job(
    entry: ExtractionEntry,
    manifest: UniverseManifest,
    sources: SliceSources,
    inputs: JobInputs,
) -> ConfiguredJob:
    """Build the job of an entry. Raises `JobError` or `SliceError` for a broken one."""
    namespace = manifest.namespace
    class_notes = resolve_class_notes(entry, sources, namespace, inputs.notes.class_notes)
    spec = build_slice_spec(entry, sources, namespace, class_notes).model_copy(
        update={"notes": resolve_notes(entry, sources, namespace, inputs.notes.notes)}
    )
    reference_index = build_index(entry, spec, sources, inputs)
    link_iri = resolve_term(entry.link, entry, sources, namespace)
    if link_iri not in sources.model.object_properties:
        raise build_entry_error(entry, f"link {entry.link!r} is not an edge")
    inherited_iris = tuple(resolve_term(name, entry, sources, namespace) for name in entry.inherit)
    check_inherited(entry, inherited_iris, spec)
    versions = build_versions(entry, sources, namespace, spec)
    fact_iris = inherited_iris if versions is None else (*inherited_iris, versions.since)
    return ConfiguredJob(
        name=entry.name,
        universe=manifest.prefix,
        slice_spec=spec,
        policy=build_policy(entry, spec, link_iri),
        link_iri=link_iri,
        items=build_items(entry, inputs.texts, fact_iris),
        versions=versions,
        detail_fields=tuple(
            resolve_term(name, entry, sources, namespace) for name in entry.detail_fields
        ),
        reference_index=reference_index,
    )


def build_entry_error(entry: ExtractionEntry, cause: str) -> JobError:
    return JobError(f"Extraction entry {entry.name!r}: {cause}")


def resolve_term(name: str, entry: ExtractionEntry, sources: SliceSources, namespace: str) -> str:
    """Return the IRI of a class or property, of the universe first and then of the core."""
    model = sources.model
    declared = model.classes | model.object_properties | model.datatype_properties
    for iri in (namespace + name, CORE_NAMESPACE + name):
        if iri in declared:
            return iri
    raise build_entry_error(entry, f"the ontology has no term {name!r}")


def resolve_notes(
    entry: ExtractionEntry, sources: SliceSources, namespace: str, notes: Mapping[str, str]
) -> Mapping[str, str]:
    """Return the notes by term IRI. Raises `JobError` for a name the ontology lacks."""
    return {resolve_term(name, entry, sources, namespace): text for name, text in notes.items()}


def resolve_class_notes(
    entry: ExtractionEntry,
    sources: SliceSources,
    namespace: str,
    class_notes: Mapping[str, Mapping[str, str]],
) -> Mapping[str, Mapping[str, str]]:
    """Return the notes of each class by class IRI and term IRI.

    A class the entry does not use is resolved too, so that a wrong name always raises
    `JobError`.
    """
    resolved = {}
    for class_name, notes in class_notes.items():
        class_iri = resolve_term(class_name, entry, sources, namespace)
        if class_iri not in sources.model.classes:
            raise build_entry_error(entry, f"class_notes has {class_name!r}, which is no class")
        resolved[class_iri] = resolve_notes(entry, sources, namespace, notes)
    return resolved


def build_slice_spec(
    entry: ExtractionEntry,
    sources: SliceSources,
    namespace: str,
    class_notes: Mapping[str, Mapping[str, str]],
) -> SliceSpec:
    """`class_notes` holds the notes of a class by class IRI."""
    classes = []
    for class_name, names in entry.classes.items():
        class_iri = resolve_term(class_name, entry, sources, namespace)
        properties = []
        edges = []
        for name in names:
            iri = resolve_term(name, entry, sources, namespace)
            if iri in sources.model.object_properties:
                edges.append(build_edge_slice(name, entry, sources, namespace))
            elif name in entry.edge_values or name in entry.skip_unknown:
                raise build_entry_error(entry, f"field {name!r} is not an edge")
            else:
                properties.append(iri)
        classes.append(
            ClassSlice(
                class_iri=class_iri,
                datatype_properties=tuple(properties),
                edges=tuple(edges),
                notes=class_notes.get(class_iri, {}),
            )
        )
    return SliceSpec(classes=tuple(classes))


def build_edge_slice(
    name: str, entry: ExtractionEntry, sources: SliceSources, namespace: str
) -> EdgeSlice:
    property_values = {}
    for property_name, values in entry.edge_values.get(name, {}).items():
        iri = resolve_term(property_name, entry, sources, namespace)
        if iri not in sources.model.datatype_properties:
            raise build_entry_error(entry, f"edge property {property_name!r} is not a property")
        property_values[iri] = values
    return EdgeSlice(
        property_iri=resolve_term(name, entry, sources, namespace),
        edge_properties=tuple(property_values),
        property_values=property_values,
        can_skip_unknown=name in entry.skip_unknown,
    )


def build_index(
    entry: ExtractionEntry, spec: SliceSpec, sources: SliceSources, inputs: JobInputs
) -> ReferenceIndex:
    """Return the lookup the targets of the entry need. Raises `JobError` when a field takes
    names and the source has no lookup, and `SliceError` for a slice that cannot be built."""
    named = find_named_field(entry, spec, sources)
    if named is None:
        return NoReferenceIndex()
    if inputs.build_index is None:
        cause = f"field {named!r} takes names, and its source has no name lookup"
        raise build_entry_error(entry, cause)
    return inputs.build_index()


def find_named_field(entry: ExtractionEntry, spec: SliceSpec, sources: SliceSources) -> str | None:
    """Return the first field whose target is not only an A-Box id."""
    try:
        slice_ = build_slice(spec, sources)
    except SliceError as error:
        raise SliceError(f"Extraction entry {entry.name!r}: {error}") from error
    return next(
        (
            edge.name
            for class_term in slice_.classes
            for edge in class_term.edges
            if edge.targets.kind is not TargetKind.ABOX
        ),
        None,
    )


def check_inherited(entry: ExtractionEntry, inherited_iris: Sequence[str], spec: SliceSpec) -> None:
    fields = {
        iri
        for class_slice in spec.classes
        for iri in (
            *class_slice.datatype_properties,
            *(edge.property_iri for edge in class_slice.edges),
        )
    }
    for iri in inherited_iris:
        if iri not in fields:
            cause = f"inherited fact {extract_local_name(iri)!r} is a field of no class"
            raise build_entry_error(entry, cause)


def build_versions(
    entry: ExtractionEntry, sources: SliceSources, namespace: str, spec: SliceSpec
) -> VersionTerms | None:
    """Return the version terms. The field is an edge of a class, `since` any edge."""
    if entry.versions is None:
        return None
    names = (entry.versions.field, entry.versions.since)
    field_iri, since_iri = (resolve_term(name, entry, sources, namespace) for name in names)
    for iri, name in zip((field_iri, since_iri), names, strict=True):
        if iri not in sources.model.object_properties:
            raise build_entry_error(entry, f"version term {name!r} is not an edge")
    if not any(edge.property_iri == field_iri for item in spec.classes for edge in item.edges):
        cause = f"version field {entry.versions.field!r} is a field of no class"
        raise build_entry_error(entry, cause)
    return VersionTerms(field=field_iri, since=since_iri)


def build_policy(entry: ExtractionEntry, spec: SliceSpec, link_iri: str) -> WritePolicy:
    """Return the policy that allows the fields of the entry, the stamp and the link."""
    properties = {iri for item in spec.classes for iri in item.datatype_properties}
    edges = {edge.property_iri for item in spec.classes for edge in item.edges}
    return WritePolicy(
        job=entry.name,
        owned_classes=frozenset(item.class_iri for item in spec.classes),
        owner_properties=frozenset({*properties, EXTRACTED_BY}),
        required_owner_properties=frozenset({EXTRACTED_BY}),
        edge_properties=frozenset({*edges, link_iri}),
    )


def build_items(
    entry: ExtractionEntry, texts: Sequence[SubjectText], fact_iris: Sequence[str]
) -> tuple[InputItem, ...]:
    """Return 1 input per subject that has text in the sections of the entry."""
    check_section_titles(entry, texts)
    items = []
    for text in texts:
        sections = tuple(section for section in text.sections if is_sent(entry, section))
        if not sections:
            continue
        items.append(
            InputItem(
                key=text.subject.id,
                owner=NodeRef(class_iri=text.subject.class_iri, id=text.subject.id),
                name=text.subject.name,
                inherited=tuple(fact for fact in text.facts if fact.property_iri in fact_iris),
                sections=sections,
            )
        )
    repeated = sorted(
        key for key, count in Counter(item.key for item in items).items() if count > 1
    )
    if repeated:
        raise build_entry_error(entry, f"2 subjects have the id {repeated[0]!r}")
    return tuple(items)


def check_section_titles(entry: ExtractionEntry, texts: Sequence[SubjectText]) -> None:
    """Raise `JobError` for a title that no text stands under: it is likely misspelled."""
    paths = {section.path for text in texts for section in text.sections}
    top_titles = {path[0] for path in paths if path}
    titles = {title for path in paths for title in path}
    for title in entry.sections:
        if title not in top_titles:
            raise build_entry_error(entry, f"no text stands under the top section {title!r}")
    for title in entry.skip_sections:
        if title not in titles:
            raise build_entry_error(entry, f"no text stands under the skipped section {title!r}")


def is_sent(entry: ExtractionEntry, section: TextSection) -> bool:
    is_wanted = bool(section.path) and section.path[0] in entry.sections
    return is_wanted and not set(section.path) & set(entry.skip_sections)
