from pathlib import Path

import pytest

from muon.ingestion.llm_extraction.gold import GoldError, GoldSet, load_gold_set
from muon.ingestion.llm_extraction.slice import SchemaSlice
from tests.unit.ingestion.llm_extraction.feebas_job import PKMN, FeebasJob
from tests.unit.ingestion.llm_extraction.gold_fakes import (
    BLAZE_GOLD,
    AbilityJob,
    build_ability_slice,
    write_gold,
)
from tests.unit.ingestion.llm_extraction.run_fakes import prepare_feebas

HEADER = 'scope_fields = ["introducedIn", "lastValidIn"]\n'
RECORD_HEAD = (
    HEADER + '[[owner]]\nid = "x"\n[[owner.record]]\nclass = "AbilityEffect"\n'
    'trigger = "passive"\n[[owner.record]]\nclass = "AbilityEffect"\n'
)
FEEBAS_GOLD = (
    HEADER
    + """
[[owner]]
id = "feebas"

[[owner.record]]
class = "Evolution"
fromSpecies = "feebas"
toSpecies = "milotic"
evoTrigger = "trade"
requires = [{ id = "prism-scale", role = "hold" }]
condition = "while holding it"
introducedIn = "generation-v"
"""
)


@pytest.fixture(scope="module")
def ability_slice() -> SchemaSlice:
    return build_ability_slice()


def load(folder: Path, text: str, slice_: SchemaSlice) -> GoldSet:
    gold = load_gold_set(write_gold(folder, text), AbilityJob(), slice_)
    assert gold is not None
    return gold


def test_the_blaze_file_loads(tmp_path: Path, ability_slice: SchemaSlice) -> None:
    gold = load(tmp_path, BLAZE_GOLD, ability_slice)

    blaze, technician = gold.owners
    required = [sum(not fact.is_optional for fact in record.facts) for record in blaze.records]
    optional = [sum(fact.is_optional for fact in record.facts) for record in blaze.records]
    assert required == [4, 6]
    assert optional == [0, 1]
    assert [len(record.scope_facts) for record in blaze.records] == [2, 1]
    assert technician.records == ()
    assert gold.scope_terms == {PKMN + "introducedIn", PKMN + "lastValidIn"}


def test_an_edge_property_and_free_text_load(tmp_path: Path) -> None:
    gold = load_gold_set(write_gold(tmp_path, FEEBAS_GOLD), FeebasJob(), prepare_feebas().slice_)

    assert gold is not None
    facts = gold.owners[0].records[0].facts
    requires = next(fact for fact in facts if fact.fact.term_iri == PKMN + "requires")
    assert requires.fact.target is not None
    assert requires.fact.target.id == "prism-scale"
    assert requires.fact.properties == {"role": "hold"}
    free = {fact.fact.term_iri for fact in facts if fact.is_free_text}
    assert free == {PKMN + "condition"}


def test_an_id_of_2_classes_needs_its_class(tmp_path: Path, ability_slice: SchemaSlice) -> None:
    with pytest.raises(GoldError, match="name 1 with `class`"):
        load(tmp_path, RECORD_HEAD + 'inflictsCondition = ["drowsy"]', ability_slice)

    text = RECORD_HEAD + 'inflictsCondition = [{ id = "drowsy", class = "VolatileCondition" }]'
    target = load(tmp_path, text, ability_slice).owners[0].records[1].facts[0].fact.target

    assert target is not None
    assert target.class_iri == PKMN + "VolatileCondition"


@pytest.mark.parametrize(
    ("line", "field", "cause"),
    [
        ("powerBoost = 2", "powerBoost", "no such field"),
        ("statStages = 1.5", "statStages", "expected int"),
        ("isOverworld = 1", "isOverworld", "expected bool"),
        ('trigger = "sometimes"', "trigger", "is not one of"),
        ('immuneTo = ["plasma"]', "immuneTo", "unknown target"),
        ('introducedIn = ["generation-i", "generation-ii"]', "introducedIn", "takes 1 target"),
        ('immuneTo = [{ id = "fire", role = "x" }]', "immuneTo", "has no property 'role'"),
        ('immuneTo = ["fire", "fire"]', "immuneTo", "listed twice"),
        ("immuneTo = [3]", "immuneTo", "needs a text id"),
        ('trigger = "passive"\noptional = ["target"]', "optional", "not a field of the record"),
        (
            'trigger = "passive"\nintroducedIn = "generation-v"\noptional = ["introducedIn"]',
            "optional",
            "is a scope field",
        ),
    ],
)
def test_a_wrong_field_is_named(
    tmp_path: Path, ability_slice: SchemaSlice, line: str, field: str, cause: str
) -> None:
    with pytest.raises(GoldError) as caught:
        load(tmp_path, RECORD_HEAD + line, ability_slice)

    message = str(caught.value)
    assert f"owner 'x', record 2, field '{field}': " in message
    assert cause in message


@pytest.mark.parametrize(
    "line", ['introducedIn = "generation-v"', 'target = "self"\noptional = ["target"]']
)
def test_a_record_needs_a_required_fact(
    tmp_path: Path, ability_slice: SchemaSlice, line: str
) -> None:
    with pytest.raises(GoldError, match="owner 'x', record 2: the record has no required fact"):
        load(tmp_path, RECORD_HEAD + line, ability_slice)


@pytest.mark.parametrize(
    ("text", "cause"),
    [
        ("scope_fields = [", "cannot read the file"),
        (HEADER, "owner"),
        (HEADER + '[[owner]]\nid = "x"\ncolour = 1\n', "colour"),
        (HEADER + '[[owner]]\nid = "x"\n[[owner]]\nid = "x"\n', "owner 'x': the id is listed"),
        (
            HEADER + '[[owner]]\nid = "x"\n[[owner.record]]\nclass = "Nope"\n',
            "owner 'x', record 1, field 'class'",
        ),
        ('scope_fields = ["sinceWhen"]\n[[owner]]\nid = "x"\n', "'sinceWhen'"),
    ],
)
def test_a_broken_file_is_named(
    tmp_path: Path, ability_slice: SchemaSlice, text: str, cause: str
) -> None:
    with pytest.raises(GoldError) as caught:
        load(tmp_path, text, ability_slice)

    assert str(tmp_path / "gold.toml") in str(caught.value)
    assert cause in str(caught.value)


def test_a_missing_file_gives_no_gold_set(tmp_path: Path, ability_slice: SchemaSlice) -> None:
    assert load_gold_set(tmp_path / "none.toml", AbilityJob(), ability_slice) is None
