import pytest

from muon.ingestion.batch import EdgeRecord, NodeRecord, NodeRef, PropertyValue
from muon.ingestion.llm_extraction.job import MappedRecord
from muon.ingestion.llm_extraction.mapper import EXTRACTED_BY
from muon.ingestion.llm_extraction.record_checks import find_overlaps, list_unknown_numbers

NS = "https://w3id.org/muon/test#"
VERSION = NS + "validIn"
CONDITION = NS + "condition"
EXCEPTION = NS + "hasException"
DETAILS = (CONDITION, EXCEPTION)


def build_record(
    node_id: str,
    name: str = "Boost",
    quote: str = "a quote",
    properties: dict[str, PropertyValue] | None = None,
    versions: tuple[int, ...] = (3,),
    exceptions: tuple[str, ...] = (),
) -> MappedRecord:
    class_iri = NS + "Effect"
    start = NodeRef(class_iri=class_iri, id=node_id)
    ends = [(VERSION, f"g{number}") for number in versions]
    ends += [(EXCEPTION, target) for target in exceptions]
    edges = tuple(
        EdgeRecord(property_iri=iri, start=start, end=NodeRef(class_iri=NS + "Thing", id=target))
        for iri, target in ends
    )
    node = NodeRecord(
        class_iri=class_iri,
        id=node_id,
        name=f"Owner 2: {name}",
        properties={**(properties or {}), EXTRACTED_BY: f"model {node_id}"},
    )
    return MappedRecord(node=node, edges=edges, quote=quote)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("Heals 1/4", 0.25),
        ("Loses 1/8", -0.125),
        ("30% chance", 30),
        ("1/3 chance", 33),
        ("Power +30%", 1.3),
        ("Attack -25%", 0.75),
        ("Power x1.5", 1.5),
    ],
)
def test_a_number_that_a_value_gives_is_known(name: str, value: float) -> None:
    record = build_record("owner:1", name, properties={NS + "amount": value})

    assert list_unknown_numbers(record) == ()


def test_a_number_of_the_quote_is_known() -> None:
    record = build_record("owner:1", "Lower by 1\u20444", quote="It falls by 1/4.")

    assert list_unknown_numbers(record) == ()


def test_a_number_that_nothing_gives_is_listed() -> None:
    record = build_record("owner:1", "Power +50% under 60", properties={NS + "power": 1.3})

    assert list_unknown_numbers(record) == ("+50%", "60")


def test_the_subject_and_the_id_suffix_hold_no_number_of_the_name() -> None:
    record = build_record("owner:4a7", "Boost (4a7)")

    assert list_unknown_numbers(record) == ()


def test_a_record_named_by_its_id_has_no_number_to_check() -> None:
    record = build_record("owner:4a7", "owner:4a7")

    assert list_unknown_numbers(record) == ()


@pytest.mark.parametrize(
    "other",
    [
        build_record("owner:2", properties={CONDITION: "Only at night."}),
        build_record("owner:2", exceptions=("iron",)),
        build_record("owner:2", properties={CONDITION: "x"}, versions=(3, 4)),
        build_record("owner:2", properties={CONDITION: "x"}, versions=()),
    ],
)
def test_records_that_differ_only_in_details_overlap(other: MappedRecord) -> None:
    records = (build_record("owner:1"), other)

    assert find_overlaps(records, VERSION, DETAILS) == (("owner:1", "owner:2"),)


@pytest.mark.parametrize(
    "other",
    [
        build_record("owner:2"),
        build_record("owner:2", properties={CONDITION: "x"}, versions=(4,)),
        build_record("owner:2", properties={CONDITION: "x", NS + "amount": 2}),
    ],
)
def test_other_records_do_not_overlap(other: MappedRecord) -> None:
    records = (build_record("owner:1"), other)

    assert find_overlaps(records, VERSION, DETAILS) == ()


def test_a_job_with_no_detail_field_has_no_overlap() -> None:
    records = (build_record("owner:1"), build_record("owner:2", properties={CONDITION: "x"}))

    assert find_overlaps(records, VERSION, ()) == ()
