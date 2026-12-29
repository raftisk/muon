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
WORDING = NS + "wording"
DETAIL_FIELDS = FIELDS.model_copy(update={"details": frozenset({WORDING})})
AGES = tuple(
    NodeRecord(
        class_iri=NS + "Age", id=f"age-{n}", name=f"Age {n}", properties={SEQUENCE_NUMBER: n}
    )
    for n in range(1, 7)
)
ORDER = read_version_order(AGES)
Range = tuple[int | None, int | None]


def build_record(
    first: int | None, last: int | None, luck: int = 1, wording: str | None = None
) -> ResolvedRecord:
    ends = ((FIELDS.first, first), (FIELDS.last, last))
    return ResolvedRecord(
        class_iri=NS + "Boon",
        properties={NS + "luck": luck, **({} if wording is None else {WORDING: wording})},
        links=tuple(
            ResolvedLink(
                property_iri=iri, target=NodeRef(class_iri=NS + "Age", id=f"age-{n}"), properties={}
            )
            for iri, n in ends
            if n is not None
        ),
        quote=f"from {first}",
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
        ([(3, 4), (6, None)], [(3, 4), (6, None)]),
        ([(4, 3), (4, None)], [(4, 3), (4, None)]),
    ],
    ids=["touch", "order", "3-parts", "inside", "open", "no-start", "gap", "reversed"],
)
def test_ranges_are_joined_when_they_touch(ranges: list[Range], expected: list[Range]) -> None:
    merged = merge_versions([build_record(*each) for each in ranges], FIELDS, ORDER)

    assert [read_range(record) for record in merged] == expected


def test_a_different_value_keeps_2_records() -> None:
    records = [build_record(3, 4), build_record(5, None, luck=2)]

    assert merge_versions(records, FIELDS, ORDER) == tuple(records)


def test_a_joined_record_keeps_the_quote_of_its_earliest_part() -> None:
    (record,) = merge_versions([build_record(5, None), build_record(3, 4)], FIELDS, ORDER)

    assert record.quote == "from 3"


def test_a_version_with_no_number_is_left_alone() -> None:
    records = [build_record(3, 4), build_record(5, None)]

    assert merge_versions(records, FIELDS, {}) == tuple(records)


def test_2_parts_that_differ_in_a_detail_are_1_record() -> None:
    records = [build_record(5, None, wording="new"), build_record(3, 4, wording="old")]

    (record,) = merge_versions(records, DETAIL_FIELDS, ORDER)

    assert read_range(record) == (3, None)
    assert record.properties == {NS + "luck": 1, WORDING: "new"}
    assert record.quote == "from 3"


def test_3_parts_take_the_detail_and_the_end_of_the_latest() -> None:
    records = [
        build_record(1, 1, wording="a"),
        build_record(3, 5, wording="c"),
        build_record(2, 2, wording="b"),
    ]

    (record,) = merge_versions(records, DETAIL_FIELDS, ORDER)

    assert read_range(record) == (1, 5)
    assert record.properties[WORDING] == "c"


def test_a_detail_the_latest_part_lacks_is_absent() -> None:
    records = [build_record(3, 4, wording="old"), build_record(5, None)]

    (record,) = merge_versions(records, DETAIL_FIELDS, ORDER)

    assert WORDING not in record.properties


@pytest.mark.parametrize(
    "ranges",
    [
        [(1, 4), (5, None), (5, None)],
        [(3, 4), (6, None)],
        [(1, 1), (2, 3), (5, None)],
        [(3, 4), (6, 5)],
    ],
    ids=["overlap", "gap", "chain-with-1-gap", "reversed"],
)
def test_a_broken_chain_keeps_every_part(ranges: list[Range]) -> None:
    records = [
        build_record(first, last, wording=f"part {position}")
        for position, (first, last) in enumerate(ranges)
    ]

    assert merge_versions(records, DETAIL_FIELDS, ORDER) == tuple(records)


def test_another_property_that_differs_keeps_2_records() -> None:
    records = [build_record(3, 4, wording="old"), build_record(5, None, luck=2, wording="new")]

    assert merge_versions(records, DETAIL_FIELDS, ORDER) == tuple(records)


def test_equal_records_that_overlap_are_joined_before_the_details() -> None:
    records = [
        build_record(1, 3, wording="old"),
        build_record(2, 4, wording="old"),
        build_record(5, None, wording="new"),
    ]

    (record,) = merge_versions(records, DETAIL_FIELDS, ORDER)

    assert read_range(record) == (1, None)


def test_with_no_detail_fields_a_changed_wording_keeps_2_records() -> None:
    records = [build_record(3, 4, wording="old"), build_record(5, None, wording="new")]

    assert merge_versions(records, FIELDS, ORDER) == tuple(records)
