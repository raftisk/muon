"""The versions a record holds in: fills an empty field, joins records and names versions.

Map: `read_version_index` takes from the A-Box what orders the versions and what is part of
one. `fill_versions` gives a record that names no version those of the games it names, or
else every version since the subject's first. `merge_versions` joins the records of 1 answer
that differ only in their versions. `describe_versions` writes a set of versions for a name.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from muon.ingestion.batch import GraphBatch, NodeRef
from muon.ingestion.llm_extraction.job import ResolvedLink, ResolvedRecord, VersionTerms
from muon.ontology.model import CORE_NAMESPACE
from muon.validation.projection import index_parents

SEQUENCE_NUMBER = CORE_NAMESPACE + "sequenceNumber"
RUN_LENGTH = 3  # versions in a row from which a run is written as first to last


@dataclass(frozen=True)
class VersionIndex:
    """`numbers` orders the nodes that have a sequence number. `parents` holds what each
    node is part of, and `names` the display name of every node."""

    numbers: Mapping[NodeRef, int]
    parents: Mapping[NodeRef, tuple[NodeRef, ...]]
    names: Mapping[NodeRef, str]


def read_version_index(abox: GraphBatch) -> VersionIndex:
    numbers: dict[NodeRef, int] = {}
    for node in abox.nodes:
        number = node.properties.get(SEQUENCE_NUMBER)
        if isinstance(number, int):
            numbers[node.node_ref] = number
    return VersionIndex(
        numbers=numbers,
        parents=index_parents(abox.edges),
        names={node.node_ref: node.name for node in abox.nodes},
    )


def fill_versions(
    record: ResolvedRecord, terms: VersionTerms, since: NodeRef | None, index: VersionIndex
) -> ResolvedRecord:
    """Return the record with its version field filled.

    `since` is the first version of the subject. Without it, a record that names no game
    stays as it is.
    """
    if read_versions(record, terms):
        return record
    versions = find_named_versions(record, since, index) or list_later_versions(since, index)
    return record.model_copy(
        update={"links": (*record.links, *build_version_links(terms, versions))}
    )


def find_named_versions(
    record: ResolvedRecord, since: NodeRef | None, index: VersionIndex
) -> list[NodeRef]:
    """Return the versions that the targets of the record are part of."""
    parents = {
        parent
        for link in record.links
        for parent in index.parents.get(link.target, ())
        if parent in index.numbers and (since is None or parent.class_iri == since.class_iri)
    }
    return sort_versions(parents, index)


def list_later_versions(since: NodeRef | None, index: VersionIndex) -> list[NodeRef]:
    """Return `since` and every version of its class with a higher sequence number."""
    if since is None or since not in index.numbers:
        return []
    return sort_versions(
        (
            node_ref
            for node_ref, number in index.numbers.items()
            if node_ref.class_iri == since.class_iri and number >= index.numbers[since]
        ),
        index,
    )


def merge_versions(
    records: Sequence[ResolvedRecord], terms: VersionTerms, index: VersionIndex
) -> tuple[ResolvedRecord, ...]:
    """Join the records that state 1 fact into 1 with the union of their versions.

    A record with no version, or with a version that has no sequence number, stays as it is.
    """
    groups: dict[object, list[ResolvedRecord]] = {}
    for position, record in enumerate(records):
        versions = read_versions(record, terms)
        is_comparable = bool(versions) and all(version in index.numbers for version in versions)
        key = build_fact_key(record, terms) if is_comparable else position
        groups.setdefault(key, []).append(record)
    return tuple(join_group(group, terms, index) for group in groups.values())


def join_group(
    group: Sequence[ResolvedRecord], terms: VersionTerms, index: VersionIndex
) -> ResolvedRecord:
    """Return the record with the earliest version, holding the versions of the group."""
    if len(group) == 1:
        return group[0]
    earliest = min(
        group,
        key=lambda record: min(index.numbers[each] for each in read_versions(record, terms)),
    )
    versions = sort_versions(
        {version for record in group for version in read_versions(record, terms)}, index
    )
    kept = tuple(link for link in earliest.links if link.property_iri != terms.field)
    return earliest.model_copy(update={"links": (*kept, *build_version_links(terms, versions))})


def read_versions(record: ResolvedRecord, terms: VersionTerms) -> list[NodeRef]:
    return [link.target for link in record.links if link.property_iri == terms.field]


def sort_versions(versions: Iterable[NodeRef], index: VersionIndex) -> list[NodeRef]:
    return sorted(versions, key=lambda version: (index.numbers[version], version.id))


def build_version_links(terms: VersionTerms, versions: Sequence[NodeRef]) -> list[ResolvedLink]:
    return [
        ResolvedLink(property_iri=terms.field, target=version, properties={})
        for version in versions
    ]


def describe_versions(versions: Iterable[NodeRef], index: VersionIndex) -> str:
    """Return the names of the versions in order, a run of 3 or more as first to last."""
    runs: list[list[NodeRef]] = []
    for version in sort_versions((each for each in versions if each in index.numbers), index):
        if runs and index.numbers[version] == index.numbers[runs[-1][-1]] + 1:
            runs[-1].append(version)
        else:
            runs.append([version])
    parts = []
    for run in runs:
        names = [index.names[version] for version in run]
        parts += [f"{names[0]} to {names[-1]}"] if len(run) >= RUN_LENGTH else names
    return ", ".join(parts)


def build_fact_key(record: ResolvedRecord, terms: VersionTerms) -> object:
    """Return what the record states, without its versions, name and quote."""
    links = frozenset(
        build_link_key(link) for link in record.links if link.property_iri != terms.field
    )
    return record.class_iri, frozenset(record.properties.items()), links


def build_link_key(link: ResolvedLink) -> object:
    return link.property_iri, link.target, frozenset(link.properties.items())
