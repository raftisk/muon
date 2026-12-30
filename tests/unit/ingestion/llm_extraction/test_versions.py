"""An empty version field is filled, records of 1 fact are joined and versions are named."""

import pytest

from muon.ingestion.batch import EdgeRecord, GraphBatch, NodeRecord, NodeRef
from muon.ingestion.llm_extraction.job import ResolvedLink, ResolvedRecord, VersionTerms
from muon.ingestion.llm_extraction.versions import (
    SEQUENCE_NUMBER,
    describe_versions,
    fill_versions,
    merge_versions,
    read_version_index,
)
from muon.validation.projection import PART_OF

NS = "https://w3id.org/muon/runes#"
TERMS = VersionTerms(field=NS + "heldIn", since=NS + "since")
GAMES_EDGE = NS + "inGame"
AGE = NS + "Age"
GAME = NS + "Game"


def build_ref(class_iri: str, node_id: str) -> NodeRef:
    return NodeRef(class_iri=class_iri, id=node_id)


def age(number: int) -> NodeRef:
    return build_ref(AGE, f"age-{number}")


GAME_AGES = {"early": 2, "late": 5, "late-again": 5}
ABOX = GraphBatch(
    universe="runes",
    scope=frozenset({AGE, GAME}),
    nodes=(
        *(
            NodeRecord(
                class_iri=AGE,
                id=f"age-{n}",
                name=f"Age {n}",
                properties={SEQUENCE_NUMBER: n},
            )
            for n in range(1, 10)
        ),
        *(NodeRecord(class_iri=GAME, id=name, name=name) for name in GAME_AGES),
    ),
    edges=tuple(
        EdgeRecord(property_iri=PART_OF, start=build_ref(GAME, name), end=age(n))
        for name, n in GAME_AGES.items()
    ),
)
INDEX = read_version_index(ABOX)


def build_record(*ages: int, games: tuple[str, ...] = (), luck: int = 1) -> ResolvedRecord:
    targets = [
        *((TERMS.field, age(number)) for number in ages),
        *((GAMES_EDGE, build_ref(GAME, name)) for name in games),
    ]
    return ResolvedRecord(
        class_iri=NS + "Boon",
        properties={NS + "luck": luck},
        links=tuple(
            ResolvedLink(property_iri=iri, target=target, properties={}) for iri, target in targets
        ),
        quote=f"from {min(ages, default=0)}",
        name=f"from {min(ages, default=0)}",
    )


def read_ages(record: ResolvedRecord) -> list[int]:
    return [
        int(link.target.id.removeprefix("age-"))
        for link in record.links
        if link.property_iri == TERMS.field
    ]


def test_an_empty_field_takes_every_version_since_the_first() -> None:
    filled = fill_versions(build_record(), TERMS, age(3), INDEX)

    assert read_ages(filled) == [3, 4, 5, 6, 7, 8, 9]


def test_a_filled_field_stays() -> None:
    record = build_record(3, 6)

    assert fill_versions(record, TERMS, age(1), INDEX) == record


@pytest.mark.parametrize(
    ("games", "ages"),
    [(("late",), [5]), (("late", "early", "late-again"), [2, 5])],
)
def test_an_empty_field_of_a_record_with_games_takes_their_versions(
    games: tuple[str, ...], ages: list[int]
) -> None:
    filled = fill_versions(build_record(games=games), TERMS, age(1), INDEX)

    assert read_ages(filled) == ages


def test_with_no_first_version_the_field_stays_empty() -> None:
    record = build_record()

    assert fill_versions(record, TERMS, None, INDEX) == record


@pytest.mark.parametrize(
    ("parts", "joined"),
    [
        ([(3,), (5, 6, 7)], [3, 5, 6, 7]),
        ([(5, 6), (3, 4)], [3, 4, 5, 6]),
        ([(1, 2), (2, 3)], [1, 2, 3]),
    ],
    ids=["gap", "order", "overlap"],
)
def test_records_of_1_fact_are_joined(parts: list[tuple[int, ...]], joined: list[int]) -> None:
    (record,) = merge_versions([build_record(*part) for part in parts], TERMS, INDEX)

    assert read_ages(record) == joined


def test_a_joined_record_keeps_the_quote_and_name_of_its_earliest_part() -> None:
    (record,) = merge_versions([build_record(5), build_record(3)], TERMS, INDEX)

    assert (record.quote, record.name) == ("from 3", "from 3")


@pytest.mark.parametrize(
    "records",
    [
        [build_record(3), build_record(4, luck=2)],
        [build_record(2, games=("early",)), build_record(5, games=("late",))],
        [build_record(), build_record()],
    ],
    ids=["another-value", "other-games", "no-version"],
)
def test_records_that_are_not_1_fact_stay(records: list[ResolvedRecord]) -> None:
    assert merge_versions(records, TERMS, INDEX) == tuple(records)


def test_records_with_the_same_games_are_joined() -> None:
    records = [build_record(5, games=("late",)), build_record(5, games=("late",))]

    assert len(merge_versions(records, TERMS, INDEX)) == 1


@pytest.mark.parametrize(
    ("ages", "text"),
    [
        ((3,), "Age 3"),
        ((3, 4), "Age 3, Age 4"),
        ((9, 7, 3, 5, 6), "Age 3, Age 5 to Age 7, Age 9"),
        ((), ""),
    ],
)
def test_versions_are_named_with_runs_of_3(ages: tuple[int, ...], text: str) -> None:
    assert describe_versions([age(number) for number in ages], INDEX) == text
