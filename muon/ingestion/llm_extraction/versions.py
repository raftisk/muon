"""Joins the records of 1 answer that state the same fact for touching version ranges.

A model may write a fact twice because a detail of the text changed between 2 versions.
The record of a fact keeps 1 range, from the first version it applies in to the last.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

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
    """Join records that differ only in `fields` and whose ranges touch or overlap.

    A joined record takes the place, start and quote of its earliest part. A record whose
    range is reversed or has a version with no sequence number stays as it is.
    """
    groups: dict[object, list[tuple[Span, ResolvedRecord]]] = {}
    for position, record in enumerate(records):
        span = read_span(record, fields, order)
        key = position if span is None else build_fact_key(record, fields)
        groups.setdefault(key, []).append((span or Span(-math.inf, math.inf), record))
    return tuple(record for group in groups.values() for record in join_group(group, fields))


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


def build_fact_key(record: ResolvedRecord, fields: VersionRange) -> object:
    """Return what the record states, without its versions and quote."""
    links = frozenset(
        build_link_key(link)
        for link in record.links
        if link.property_iri not in (fields.first, fields.last)
    )
    return record.class_iri, frozenset(record.properties.items()), links


def build_link_key(link: ResolvedLink) -> object:
    return link.property_iri, link.target, frozenset(link.properties.items())
