import pytest

from muon.config import DEFAULT_ONTOLOGY_DIR
from muon.ingestion.batch import NodeRecord
from muon.ingestion.bulbapedia.batching import ALIASES, HELD_ITEM, ITEM, MOVE
from muon.ingestion.bulbapedia.references import ParsedReferenceIndex
from muon.ingestion.bulbapedia.species.batches import POKEMON_SPECIES
from muon.ontology.model import load_ontology_model

PRISM_SCALE = NodeRecord(
    class_iri=HELD_ITEM,
    id="prism-scale",
    name="Prism Scale",
    properties={ALIASES: ("Schimmerschuppe",)},
)
MEGA_RAYQUAZA = NodeRecord(class_iri=POKEMON_SPECIES, id="rayquaza-mega", name="Mega Rayquaza")


@pytest.fixture(scope="module")
def index() -> ParsedReferenceIndex:
    model = load_ontology_model(DEFAULT_ONTOLOGY_DIR, "pkmn")
    return ParsedReferenceIndex((PRISM_SCALE, MEGA_RAYQUAZA), model)


@pytest.mark.parametrize("name", ["Prism Scale", "Schimmerschuppe"])
def test_resolve_by_id_and_alias_gives_a_stub(index: ParsedReferenceIndex, name: str) -> None:
    (stub,) = index.resolve(frozenset({HELD_ITEM}), name)

    assert stub == NodeRecord(class_iri=HELD_ITEM, id="prism-scale", name="Prism Scale")


def test_a_class_matches_its_subclasses(index: ParsedReferenceIndex) -> None:
    assert index.resolve(frozenset({ITEM}), "Prism Scale")


def test_a_form_resolves_by_its_name(index: ParsedReferenceIndex) -> None:
    (stub,) = index.resolve(frozenset({POKEMON_SPECIES}), "Mega Rayquaza")

    assert stub.id == "rayquaza-mega"


@pytest.mark.parametrize(("class_iri", "name"), [(ITEM, "Moss Rock"), (MOVE, "Prism Scale")])
def test_an_unknown_name_gives_nothing(
    index: ParsedReferenceIndex, class_iri: str, name: str
) -> None:
    assert index.resolve(frozenset({class_iri}), name) == ()
