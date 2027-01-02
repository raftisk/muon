"""The contract of an extraction job: what it reads, what the model fills and what it writes."""

import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from muon.ingestion.batch import EdgeRecord, GraphBatch, NodeRecord, NodeRef, PropertyValue
from muon.ingestion.policy import WritePolicy
from muon.ontology.model import OntologyModel


class JobError(Exception):
    """A job declares something its policy or the ontology does not allow."""


class JobModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class EdgeSlice(JobModel):
    """1 edge the model fills. `edge_properties` are the IRIs of the properties it carries.

    `property_values` maps such an IRI to the values the form offers. A property with no
    entry offers all of them.
    """

    property_iri: str
    edge_properties: tuple[str, ...] = ()
    property_values: Mapping[str, tuple[str, ...]] = {}
    # A target that names no node, or is listed twice with different values, loses its link and
    # the record stays.
    can_skip_unknown: bool = False


class ClassSlice(JobModel):
    """1 owned class with the datatype properties and edges the model fills on it.

    `notes` maps a term IRI to what the model is told about it in this class. Such a note
    replaces the one of the slice spec.
    """

    class_iri: str
    datatype_properties: tuple[str, ...] = ()
    edges: tuple[EdgeSlice, ...] = ()
    notes: Mapping[str, str] = {}


class SliceSpec(JobModel):
    """`notes` maps a term IRI to what the model is told about it in every class."""

    classes: tuple[ClassSlice, ...]
    notes: Mapping[str, str] = {}


class TextSection(JobModel):
    """1 text of a page with the titles of the sections it stands under, the top one first."""

    path: tuple[str, ...]
    text: str


class SubjectFact(JobModel):
    """1 known fact of a subject: a property `value`, or the `target` of an edge."""

    property_iri: str
    value: PropertyValue | None = None
    target: NodeRecord | None = None


class InputItem(JobModel):
    """1 unit of work: a subject, its text and the known facts a record takes over."""

    key: str
    owner: NodeRef
    name: str
    inherited: tuple[SubjectFact, ...]
    sections: tuple[TextSection, ...]


def compute_input_hash(item: InputItem) -> str:
    """Return the SHA-256 of the item's JSON with sorted keys."""
    text = json.dumps(item.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


class ResolvedLink(JobModel):
    """An edge of a drafted record with its target resolved to a node."""

    property_iri: str
    target: NodeRef
    properties: Mapping[str, PropertyValue]


class ResolvedRecord(JobModel):
    """A drafted record with every target resolved, before it has an `id`."""

    class_iri: str
    properties: Mapping[str, PropertyValue]
    links: tuple[ResolvedLink, ...]
    quote: str
    # The description of the model, on 1 line. Empty when it gave no usable one.
    name: str


class MappedRecord(JobModel):
    node: NodeRecord
    edges: tuple[EdgeRecord, ...]
    quote: str


class MapNote(JobModel):
    """Why a drafted record was dropped, or why 1 of its links was left out."""

    class_name: str
    field: str
    value: str
    cause: str


class MappedDraft(JobModel):
    """The records of 1 draft. `stubs` are the nodes their edges end at."""

    records: tuple[MappedRecord, ...] = ()
    stubs: tuple[NodeRecord, ...] = ()
    notes: tuple[MapNote, ...] = ()


class ReferenceIndex(Protocol):
    def resolve(self, class_iris: frozenset[str], name: str) -> tuple[NodeRecord, ...]:
        """Return a name-only stub per node that `name` may refer to.

        A match has a class in `class_iris` or a subclass of one, and has the `id`
        `build_node_id(name)` or lists `name` among its aliases.
        """
        ...


class VersionTerms(JobModel):
    """`field` is the edge to each version a record holds in. `since` is the edge of the
    subject to its first version."""

    field: str
    since: str


class Job(Protocol):
    """1 extraction task."""

    @property
    def name(self) -> str: ...

    @property
    def universe(self) -> str: ...

    @property
    def slice_spec(self) -> SliceSpec: ...

    @property
    def policy(self) -> WritePolicy: ...

    @property
    def versions(self) -> VersionTerms | None:
        """Return the version terms, or `None` when no record states its versions."""
        ...

    @property
    def detail_fields(self) -> tuple[str, ...]:
        """Return the IRIs of the fields that only detail a fact."""
        ...

    @property
    def expected_output_tokens(self) -> int: ...

    @property
    def reference_index(self) -> ReferenceIndex: ...

    def load_items(self) -> tuple[InputItem, ...]: ...

    def build_id(self, item: InputItem, record: ResolvedRecord) -> str:
        """Return the node `id` of an owned record of the input."""
        ...

    def build_batch(self, item: InputItem, mapped: MappedDraft) -> GraphBatch | None:
        """Return the batch of the item, with the edges and defaults the job owns."""
        ...


class SubjectText(JobModel):
    """1 subject of a page with its known facts and its texts, in page order."""

    subject: NodeRecord
    facts: tuple[SubjectFact, ...]
    sections: tuple[TextSection, ...]


# Reads the parsed pages of 1 page type under the data folder.
TextReader = Callable[[Path, str], tuple[SubjectText, ...]]


def check_job(job: Job, model: OntologyModel) -> None:
    """Raise `JobError` at the first slice term the policy or the ontology does not allow."""
    policy = job.policy
    for class_slice in job.slice_spec.classes:
        check_term(job, class_slice.class_iri, model.classes, "a declared class")
        check_term(job, class_slice.class_iri, policy.owned_classes, "an owned class of the policy")
        for property_iri in class_slice.datatype_properties:
            check_term(job, property_iri, model.datatype_properties, "a declared datatype property")
            check_term(
                job, property_iri, policy.owner_properties, "an owner property of the policy"
            )
        for edge in class_slice.edges:
            check_term(
                job, edge.property_iri, model.object_properties, "a declared object property"
            )
            check_term(
                job, edge.property_iri, policy.edge_properties, "an edge property of the policy"
            )
            for property_iri in edge.edge_properties:
                check_term(
                    job, property_iri, model.datatype_properties, "a declared datatype property"
                )


def check_term(job: Job, term_iri: str, allowed: frozenset[str], expected: str) -> None:
    if term_iri not in allowed:
        raise JobError(f"Job {job.name!r}: slice term {term_iri} is not {expected}")
