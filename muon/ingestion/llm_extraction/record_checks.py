"""Checks on mapped records that a person reads in the run report. No finding drops a record."""

import math
from collections.abc import Sequence
from itertools import combinations

from muon.ingestion.batch import NodeRef, PropertyValue
from muon.ingestion.llm_extraction.job import MappedRecord
from muon.ingestion.llm_extraction.mapper import EXTRACTED_BY
from muon.ingestion.llm_extraction.number_text import ASCII_SIGNS, find_numbers, parse_number

NAME_SEPARATOR = ": "
NUMBER_TOLERANCE = 0.001
PERCENT_FACTOR = 100
# A percent value is a whole number, so a written fraction may differ by half a percent.
PERCENT_TOLERANCE = 0.005


def list_unknown_numbers(record: MappedRecord) -> tuple[str, ...]:
    """Return the numbers of the record name that neither its quote nor its values give.

    A value gives a number when the number is the value, its size without the sign,
    100 times it, or the change that a factor makes (1.3 and 30%).
    """
    quoted = set(find_numbers(record.quote.translate(ASCII_SIGNS)))
    values = [
        value
        for value in record.node.properties.values()
        if isinstance(value, int | float) and not isinstance(value, bool)
    ]
    return tuple(
        number
        for number in find_numbers(read_written_name(record).translate(ASCII_SIGNS))
        if number not in quoted and not is_given(number, values)
    )


def read_written_name(record: MappedRecord) -> str:
    """Return the name the model wrote: without the subject and without the id suffix.

    A record that the model did not name has its id as its name, and this returns nothing.
    """
    written = record.node.name.partition(NAME_SEPARATOR)[2] or record.node.name
    if written == record.node.id:
        return ""
    id_hash = record.node.id.partition(":")[2]
    return written.removesuffix(f" ({id_hash})")


def is_given(number: str, values: Sequence[float]) -> bool:
    try:
        parsed = abs(parse_number(number))
    except ValueError:
        return False
    given = [
        candidate
        for value in values
        for candidate in (
            (abs(value), NUMBER_TOLERANCE),
            (abs(value - 1), NUMBER_TOLERANCE),
            (abs(value) / PERCENT_FACTOR, PERCENT_TOLERANCE),
        )
    ]
    return any(math.isclose(parsed, value, abs_tol=tolerance) for value, tolerance in given)


def find_overlaps(
    records: Sequence[MappedRecord],
    version_field: str | None,
    detail_fields: Sequence[str],
) -> tuple[tuple[str, str], ...]:
    """Return the id pairs of records that share a version and differ only in details.

    A record with no version holds in every version.
    """
    details = frozenset(detail_fields)
    if not details:
        return ()
    ignored = details | {EXTRACTED_BY, version_field}
    return tuple(
        (first.node.id, second.node.id)
        for first, second in combinations(records, 2)
        if list_facts(first, ignored) == list_facts(second, ignored)
        and list_details(first, details) != list_details(second, details)
        and is_shared_version(first, second, version_field)
    )


def list_facts(record: MappedRecord, ignored: frozenset[str | None]) -> tuple[str, frozenset[str]]:
    """Return the class and the facts of a record, without those of the ignored fields."""
    node = record.node
    facts = {f"{iri}={value!r}" for iri, value in node.properties.items() if iri not in ignored}
    facts |= {
        f"{edge.property_iri}>{edge.end.class_iri} {edge.end.id} {sorted(edge.properties.items())}"
        for edge in record.edges
        if edge.property_iri not in ignored
    }
    return node.class_iri, frozenset(facts)


def list_details(
    record: MappedRecord, details: frozenset[str]
) -> tuple[frozenset[tuple[str, PropertyValue]], frozenset[tuple[str, NodeRef]]]:
    properties = frozenset(
        (iri, value) for iri, value in record.node.properties.items() if iri in details
    )
    links = frozenset(
        (edge.property_iri, edge.end) for edge in record.edges if edge.property_iri in details
    )
    return properties, links


def is_shared_version(first: MappedRecord, second: MappedRecord, version_field: str | None) -> bool:
    versions = [
        {edge.end for edge in record.edges if edge.property_iri == version_field}
        for record in (first, second)
    ]
    return not all(versions) or bool(versions[0] & versions[1])
