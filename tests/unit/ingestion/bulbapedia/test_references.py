import tomllib
from pathlib import Path

import pytest

from muon.config import DEFAULT_ONTOLOGY_DIR, DEFAULT_UNIVERSES_DIR
from muon.ingestion.batch import NodeRecord
from muon.ingestion.bulbapedia.batching import ALIASES, HELD_ITEM, ITEM, MOVE
from muon.ingestion.bulbapedia.references import (
    PARSED_DIR,
    ParsedReferenceIndex,
    build_reference_index,
)
from muon.ingestion.bulbapedia.species.batches import POKEMON_SPECIES
from muon.ingestion.seed import read_abox
from muon.ontology.model import load_ontology_model

DATA_DIR = Path(__file__).resolve().parents[4] / "data"
ABILITY_GOLD_PATH = DEFAULT_UNIVERSES_DIR / "pkmn" / "gold" / "ability-effect.toml"
ABILITY = "https://w3id.org/muon/pkmn#Ability"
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


def list_named_targets() -> list[tuple[str, str]]:
    """Return the id and role of every `requires` and `hasException` target of the ability
    gold set."""
    content = tomllib.loads(ABILITY_GOLD_PATH.read_text(encoding="utf-8"))
    forms = [
        form
        for owner in content["owner"]
        for record in owner.get("record", ())
        for form in (record, *record.get("alternative", ()))
    ]
    return sorted(
        {
            (target["id"], target["role"])
            for form in forms
            for edge in ("requires", "hasException")
            for target in form.get(edge, ())
        }
    )


@pytest.mark.skipif(not (DATA_DIR / PARSED_DIR).is_dir(), reason="needs the parse output")
def test_every_named_target_of_the_ability_gold_set_is_1_node() -> None:
    real = build_reference_index(DATA_DIR, DEFAULT_ONTOLOGY_DIR)
    model = load_ontology_model(DEFAULT_ONTOLOGY_DIR, "pkmn")
    abox_ids = {node.id for node in read_abox(model, DEFAULT_ONTOLOGY_DIR).nodes}
    named = [(name, role) for name, role in list_named_targets() if name not in abox_ids]

    assert named
    for name, role in named:
        classes = frozenset({MOVE} if role == "move" else {ABILITY, ITEM, POKEMON_SPECIES})
        assert len(real.resolve(classes, name)) == 1, (name, role)
