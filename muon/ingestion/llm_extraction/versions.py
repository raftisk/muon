"""Joins the records of 1 answer that state the same fact for touching version ranges.

A model may write a fact twice because a detail of the text changed between 2 versions.
The record of a fact keeps 1 range, from the first version it applies in to the last.

Map: `merge_versions` first joins the records that are equal apart from their range, also
when the ranges overlap. `join_details` then joins those that differ in a detail field too,
and only when their ranges follow each other with no gap and no overlap.
"""

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

from muon.ingestion.batch import NodeRecord, NodeRef
from muon.ingestion.llm_extraction.job import ResolvedLink, ResolvedRecord, VersionRange
from muon.ontology.model import CORE_NAMESPACE

SEQUENCE_NUMBER = CORE_NAMESPACE + "sequenceNumber"


@dataclass(frozen=True)
class Span:
    """The versions of a record by sequence number. An open end is infinite."""

    first: float
    last: float


def read_version_order(nodes: Sequence[NodeRecord]) -> dict[NodeRef, int]:
    """Return the sequence number of every node that has one."""
    order: dict[NodeRef, int] = {}
    for node in nodes:
        number = node.properties.get(SEQUENCE_NUMBER)
        if isinstance(number, int):
            order[node.node_ref] = number
    return order


def merge_versions(
    records: Sequence[ResolvedRecord], fields: VersionRange, order: Mapping[NodeRef, int]
) -> tuple[ResolvedRecord, ...]:
    """Join records that differ only in their range, or in their range and details.

    Equal records are joined when their ranges touch or overlap. A joined record takes the
    place, start and quote of its earliest part. A record whose range is reversed or has a
    version with no sequence number stays as it is.
    """
    range_iris = frozenset({fields.first, fields.last})
    groups: dict[object, list[tuple[Span, ResolvedRecord]]] = {}
    for position, record in enumerate(records):
        span = read_span(record, fields, order)
        key = position if span is None else build_fact_key(record, range_iris)
        groups.setdefault(key, []).append((span or Span(-math.inf, math.inf), record))
    joined = tuple(record for group in groups.values() for record in join_group(group, fields))
    return join_details(joined, fields, order)


def join_details(
    records: Sequence[ResolvedRecord], fields: VersionRange, order: Mapping[NodeRef, int]
) -> tuple[ResolvedRecord, ...]:
    """Join records that differ only in their range and in `fields.details`.

    Records that hold in the same version state 2 facts, so a group is joined as a whole or
    stays as it is. A joined record takes the details of its latest part.
    """
    if not fields.details:
        return tuple(records)
    left_out = frozenset({fields.first, fields.last, *fields.details})
    groups: dict[object, list[ResolvedRecord]] = {}
    for record in records:
        groups.setdefault(build_fact_key(record, left_out), []).append(record)
    return tuple(
        record for group in groups.values() for record in join_detail_group(group, fields, order)
    )


def join_detail_group(
    group: Sequence[ResolvedRecord], fields: VersionRange, order: Mapping[NodeRef, int]
) -> Sequence[ResolvedRecord]:
    parts = [(span, record) for record in group if (span := read_span(record, fields, order))]
    if len(parts) < len(group):
        return group
    parts.sort(key=lambda part: part[0].first)
    if not is_unbroken([span for span, _ in parts]):
        return group
    earliest, latest = parts[0][1], parts[-1][1]
    kept = {iri: value for iri, value in earliest.properties.items() if iri not in fields.details}
    details = {iri: value for iri, value in latest.properties.items() if iri in fields.details}
    joined = extend_range(earliest, latest, fields)
    return [joined.model_copy(update={"properties": {**kept, **details}})]


def is_unbroken(spans: Sequence[Span]) -> bool:
    """Whether each span, sorted by start, starts 1 version after the end of the one before."""
    return all(later.first == earlier.last + 1 for earlier, later in pairwise(spans))


def join_group(
    group: Sequence[tuple[Span, ResolvedRecord]], fields: VersionRange
) -> list[ResolvedRecord]:
    joined: list[tuple[Span, ResolvedRecord]] = []
    for span, record in sorted(group, key=lambda entry: entry[0].first):
        if not joined or span.first > joined[-1][0].last + 1:
            joined.append((span, record))
            continue
        earlier_span, earlier = joined[-1]
        if span.last > earlier_span.last:
            joined[-1] = (
                Span(earlier_span.first, span.last),
                extend_range(earlier, record, fields),
            )
    return [record for _, record in joined]


def extend_range(
    earlier: ResolvedRecord, later: ResolvedRecord, fields: VersionRange
) -> ResolvedRecord:
    """Return `earlier` with the end of `later`, open when `later` has none."""
    kept = tuple(link for link in earlier.links if link.property_iri != fields.last)
    end = tuple(link for link in later.links if link.property_iri == fields.last)
    return earlier.model_copy(update={"links": (*kept, *end)})


def read_span(
    record: ResolvedRecord, fields: VersionRange, order: Mapping[NodeRef, int]
) -> Span | None:
    """Return the range of a record, or `None` when it cannot be compared."""
    ends = {link.property_iri: link.target for link in record.links}
    first, last = ends.get(fields.first), ends.get(fields.last)
    if any(end is not None and end not in order for end in (first, last)):
        return None
    span = Span(
        first=-math.inf if first is None else order[first],
        last=math.inf if last is None else order[last],
    )
    return span if span.first <= span.last else None


def build_fact_key(record: ResolvedRecord, left_out: Collection[str]) -> object:
    """Return what the record states, without its quote and the properties in `left_out`."""
    links = frozenset(
        build_link_key(link) for link in record.links if link.property_iri not in left_out
    )
    properties = frozenset(
        (iri, value) for iri, value in record.properties.items() if iri not in left_out
    )
    return record.class_iri, properties, links


def build_link_key(link: ResolvedLink) -> object:
    return link.property_iri, link.target, frozenset(link.properties.items())
