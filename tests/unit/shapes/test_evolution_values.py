import pytest

from tests.unit.shapes.games_fixtures import GENERATION_NODE, IN_FIRST_GENERATION

MONS = """
ex:feebas a pkmn:PokemonSpecies ; pkmn:id "feebas" ; pkmn:pokedexNumber 349 ;
    pkmn:primaryType ex:water ; pkmn:isGenderless false ; pkmn:femaleRate 0.5 .
ex:milotic a pkmn:PokemonSpecies ; pkmn:id "milotic" ; pkmn:pokedexNumber 350 ;
    pkmn:primaryType ex:water ; pkmn:isGenderless false ; pkmn:femaleRate 0.5 .
ex:water a pkmn:Type ; pkmn:id "water" .
"""
RULE_ID = "V3"


def build_evolution(values: str) -> str:
    return (
        MONS
        + GENERATION_NODE
        + 'ex:evolution a pkmn:Evolution ; pkmn:id "feebas:milotic" ; '
        + f"{values} {IN_FIRST_GENERATION} ; "
        + "pkmn:fromSpecies ex:feebas ; pkmn:toSpecies ex:milotic ."
    )


def test_listed_values_conform(validate_fixture):
    data = build_evolution(
        'pkmn:evoTrigger "trade" ; pkmn:timeOfDay "dusk" ; pkmn:gender "female" ;'
    )

    assert RULE_ID not in validate_fixture(data).rule_ids


@pytest.mark.parametrize(
    "values",
    ['pkmn:evoTrigger "spin" ;', 'pkmn:evoTrigger "level" ; pkmn:timeOfDay "noon" ;'],
)
def test_unlisted_value_gives_1_violation(validate_fixture, values):
    report = validate_fixture(build_evolution(values))

    assert report.rule_ids == {RULE_ID}
    assert len(report.messages) == 1
