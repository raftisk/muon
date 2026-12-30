"""Records that state 1 fact for touching version ranges are joined."""

import pytest

from muon.ingestion.batch import NodeRecord, NodeRef
from muon.ingestion.llm_extraction.job import ResolvedLink, ResolvedRecord, VersionRange
from muon.ingestion.llm_extraction.versions import (
    SEQUENCE_NUMBER,
    merge_versions,
    read_version_order,
)

NS = "https://w3id.org/muon/runes#"
FIELDS = VersionRange(first=NS + "since", last=NS + "until")
AGES = tuple(
    NodeRecord(
        class_iri=NS + "Age", id=f"age-{n}", name=f"Age {n}", properties={SEQUENCE_NUMBER: n}
    )
    for n in range(1, 7)
)
ORDER = read_version_order(AGES)
Range = tuple[int | None, int | None]


def build_record(first: int | None, last: int | None, luck: int = 1) -> ResolvedRecord:
    ends = ((FIELDS.first, first), (FIELDS.last, last))
    return ResolvedRecord(
        class_iri=NS + "Boon",
        properties={NS + "luck": luck},
        links=tuple(
            ResolvedLink(
                property_iri=iri, target=NodeRef(class_iri=NS + "Age", id=f"age-{n}"), properties={}
            )
            for iri, n in ends
            if n is not None
        ),
        quote=f"from {first}",
        name=f"from {first}",
    )


def read_range(record: ResolvedRecord) -> Range:
    ends = {link.property_iri: int(link.target.id.removeprefix("age-")) for link in record.links}
    return ends.get(FIELDS.first), ends.get(FIELDS.last)


@pytest.mark.parametrize(
    ("ranges", "expected"),
    [
        ([(3, 4), (5, None)], [(3, None)]),
        ([(5, None), (3, 4)], [(3, None)]),
        ([(3, 3), (5, None), (4, 4)], [(3, None)]),
        ([(1, 4), (2, 3)], [(1, 4)]),
        ([(3, None), (3, 5)], [(3, None)]),
        ([(None, 2), (3, 4)], [(None, 4)]),
        ([(1, 3), (4, 6)], [(1, 6)]),
        ([(1, 3), (5, 6)], [(1, 3), (5, 6)]),
        ([(3, 4), (6, None)], [(3, 4), (6, None)]),
        ([(4, 3), (4, None)], [(4, 3), (4, None)]),
    ],
    ids=[
        "touch",
        "order",
        "3-parts",
        "inside",
        "open",
        "no-start",
        "next",
        "gap",
        "open-gap",
        "reversed",
    ],
)
def test_ranges_are_joined_when_they_touch(ranges: list[Range], expected: list[Range]) -> None:
    merged = merge_versions([build_record(*each) for each in ranges], FIELDS, ORDER)

    assert [read_range(record) for record in merged] == expected


def test_a_different_value_keeps_2_records() -> None:
    records = [build_record(3, 4), build_record(5, None, luck=2)]

    assert merge_versions(records, FIELDS, ORDER) == tuple(records)


def test_different_conditions_keep_1_record_each() -> None:
    records = [
        build_record(first, last).model_copy(update={"properties": {NS + "condition": text}})
        for first, last, text in [(1, 3, "At dawn."), (4, 4, "At noon."), (5, None, "At dawn.")]
    ]

    assert set(map(read_range, merge_versions(records, FIELDS, ORDER))) == {
        (1, 3),
        (4, 4),
        (5, None),
    }


def test_a_joined_record_keeps_the_quote_of_its_earliest_part() -> None:
    (record,) = merge_versions([build_record(5, None), build_record(3, 4)], FIELDS, ORDER)

    assert record.quote == "from 3"


def test_a_version_with_no_number_is_left_alone() -> None:
    records = [build_record(3, 4), build_record(5, None)]

    assert merge_versions(records, FIELDS, {}) == tuple(records)
