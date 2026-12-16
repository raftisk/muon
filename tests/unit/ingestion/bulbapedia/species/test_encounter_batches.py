import pytest

from muon.ingestion.bulbapedia.batching import (
    FOUND_IN,
    LOCATION,
    UNIVERSE,
    AboxIndex,
    build_abox_index,
    build_encounter_id,
)
from muon.ingestion.bulbapedia.species.batches import (
    ENCOUNTER,
    ENCOUNTER_KIND,
    ENCOUNTER_SCOPE,
    METHOD,
    VERSION,
    Coverage,
    build_encounter_batch,
    build_encounter_name,
)
from muon.ingestion.bulbapedia.species.extract import EncounterFact, SpeciesPageExtract
from muon.ingestion.bulbapedia.species.page import parse_species_page
from muon.ingestion.seed import read_abox
from muon.ontology.model import load_ontology_model
from tests.unit.ingestion.bulbapedia.species.synthetic_pages import (
    ALPHA,
    ONTOLOGY_DIR,
    build_page,
    species_wikitext,
)

ALOLA_ID = "alpha-alola"


@pytest.fixture(scope="module")
def abox() -> AboxIndex:
    return build_abox_index(read_abox(load_ontology_model(ONTOLOGY_DIR, UNIVERSE), ONTOLOGY_DIR))


@pytest.fixture(scope="module")
def extract() -> SpeciesPageExtract:
    parsed = parse_species_page(build_page(ALPHA, species_wikitext("Alpha", 1)))
    assert parsed is not None
    base = parsed.forms[0]
    alola = base.model_copy(update={"id": ALOLA_ID, "name": "Alolan Alpha", "is_default": False})
    return parsed.model_copy(update={"forms": (base, alola)})


def fact(
    location: str = "Vermilion City",
    version: str = "HeartGold",
    method: str | None = "rock-smash",
    species_id: str = "alpha",
) -> EncounterFact:
    return EncounterFact(
        species_id=species_id, location_title=location, version=version, method=method, kind="wild"
    )


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("rock-smash", "diglett:vermilion-city:heartgold:rock-smash"),
        (None, "diglett:vermilion-city:heartgold"),
    ],
)
def test_encounter_id(method: str | None, expected: str) -> None:
    assert build_encounter_id("diglett", "vermilion-city", "heartgold", method) == expected


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("rock-smash", "Diglett in Vermilion City (HeartGold, rock-smash)"),
        (None, "Diglett in Vermilion City (HeartGold)"),
    ],
)
def test_encounter_name(method: str | None, expected: str) -> None:
    assert build_encounter_name("Diglett", "Vermilion City", "HeartGold", method) == expected


def test_fact_gives_an_encounter_with_its_edges(
    extract: SpeciesPageExtract, abox: AboxIndex
) -> None:
    batch = build_encounter_batch(extract, [fact()], abox)

    encounter = next(node for node in batch.nodes if node.class_iri == ENCOUNTER)
    assert encounter.id == "alpha:vermilion-city:heartgold:rock-smash"
    assert encounter.name == "Alpha in Vermilion City (HeartGold, rock-smash)"
    assert encounter.properties == {ENCOUNTER_KIND: "wild", METHOD: "rock-smash"}
    assert batch.scope == ENCOUNTER_SCOPE
    assert {(e.property_iri.rsplit("#")[1], e.start.id, e.end.id) for e in batch.edges} == {
        ("hasEncounter", "alpha", encounter.id),
        ("atLocation", encounter.id, "vermilion-city"),
        ("inVersion", encounter.id, "heartgold"),
        ("foundIn", "alpha", "vermilion-city"),
    }


def test_encounter_with_no_method_carries_only_its_kind(
    extract: SpeciesPageExtract, abox: AboxIndex
) -> None:
    batch = build_encounter_batch(extract, [fact(method=None)], abox)

    encounter = next(node for node in batch.nodes if node.class_iri == ENCOUNTER)
    assert encounter.properties == {ENCOUNTER_KIND: "wild"}


def test_repeated_facts_collapse(extract: SpeciesPageExtract, abox: AboxIndex) -> None:
    batch = build_encounter_batch(extract, [fact(), fact()], abox)

    assert sum(node.class_iri == ENCOUNTER for node in batch.nodes) == 1


def test_found_in_once_per_species_and_location(
    extract: SpeciesPageExtract, abox: AboxIndex
) -> None:
    facts = [fact(), fact(version="SoulSilver"), fact(method="surf"), fact(species_id=ALOLA_ID)]
    batch = build_encounter_batch(extract, facts, abox)

    found_in = [(e.start.id, e.end.id) for e in batch.edges if e.property_iri == FOUND_IN]
    assert found_in == [("alpha", "vermilion-city"), (ALOLA_ID, "vermilion-city")]
    assert sum(node.class_iri == ENCOUNTER for node in batch.nodes) == 4


def test_page_with_no_fact_gives_an_empty_batch(
    extract: SpeciesPageExtract, abox: AboxIndex
) -> None:
    batch = build_encounter_batch(extract, [], abox)

    assert (batch.nodes, batch.edges) == ((), ())


def test_version_stub_carries_the_abox_id(extract: SpeciesPageExtract, abox: AboxIndex) -> None:
    batch = build_encounter_batch(extract, [fact(version="Let's Go Pikachu", method=None)], abox)

    versions = [node for node in batch.nodes if node.class_iri == VERSION]
    assert [(node.id, node.name) for node in versions] == [("lets-go-pikachu", "Let's Go Pikachu")]
    encounter = next(node for node in batch.nodes if node.class_iri == ENCOUNTER)
    assert encounter.id == "alpha:vermilion-city:lets-go-pikachu"


def test_location_stub_takes_its_id_from_the_title(
    extract: SpeciesPageExtract, abox: AboxIndex
) -> None:
    batch = build_encounter_batch(extract, [fact(location="Diglett's Cave")], abox)

    locations = [node for node in batch.nodes if node.class_iri == LOCATION]
    assert [(node.id, node.name, node.properties) for node in locations] == [
        ("digletts-cave", "Diglett's Cave", {})
    ]


COVERED = Coverage({("vermilion-city", "heartgold", "wild"): frozenset({"beta"})})


def test_a_covered_fact_gives_its_location_and_found_in_only(
    extract: SpeciesPageExtract, abox: AboxIndex
) -> None:
    batch = build_encounter_batch(extract, [fact(), fact(version="Gold")], abox, COVERED)

    encounters = [node for node in batch.nodes if node.class_iri == ENCOUNTER]
    assert [node.id for node in encounters] == ["alpha:vermilion-city:gold:rock-smash"]
    assert {
        (e.property_iri.rsplit("#")[1], e.end.id) for e in batch.edges if e.start.id == "alpha"
    } >= {
        ("foundIn", "vermilion-city"),
    }
    assert sum(e.property_iri == FOUND_IN for e in batch.edges) == 1


def test_a_covered_fact_with_no_other_fact_gives_no_encounter(
    extract: SpeciesPageExtract, abox: AboxIndex
) -> None:
    batch = build_encounter_batch(extract, [fact()], abox, COVERED)

    assert [n for n in batch.nodes if n.class_iri == ENCOUNTER] == []


def test_no_coverage_keeps_every_fact(extract: SpeciesPageExtract, abox: AboxIndex) -> None:
    with_none = build_encounter_batch(extract, [fact()], abox, None)
    without = build_encounter_batch(extract, [fact()], abox)

    assert with_none == without


def test_a_fact_of_a_kind_the_location_page_did_not_read_stays_coarse(
    extract: SpeciesPageExtract, abox: AboxIndex
) -> None:
    raid = EncounterFact(
        species_id="alpha",
        location_title="Vermilion City",
        version="HeartGold",
        method="max-raid",
        kind="raid",
    )

    batch = build_encounter_batch(extract, [fact(), raid], abox, COVERED)

    assert [n.id for n in batch.nodes if n.class_iri == ENCOUNTER] == [
        "alpha:vermilion-city:heartgold:max-raid"
    ]
