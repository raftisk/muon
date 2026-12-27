import pytest

from tests.unit.shapes.edge_fixtures import reified_edge, role_edge
from tests.unit.shapes.games_fixtures import GENERATION_NODE, IN_FIRST_GENERATION
from tests.unit.shapes.move_fixtures import build_move

FIRE = 'ex:fire a pkmn:Type ; pkmn:id "fire" .'


def species(name: str, dex: int) -> str:
    return (
        f'ex:{name} a pkmn:PokemonSpecies ; pkmn:id "{name}" ; pkmn:pokedexNumber {dex} ; '
        "pkmn:primaryType ex:fire ; pkmn:isGenderless false ; pkmn:femaleRate 0.5 ."
    )


BASE = FIRE + GENERATION_NODE + species("charmander", 4) + species("charmeleon", 5)

TARGETS = {
    "Item": GENERATION_NODE
    + 'ex:thing a pkmn:Item ; pkmn:id "thing" ; pkmn:introducedIn ex:gen1 .',
    "Move": (
        build_move("move", damage_class_local_name="physical")
        + 'ex:physical a pkmn:MoveDamageClass ; pkmn:id "physical" .'
        + GENERATION_NODE
    ),
    "Type": FIRE,
    "Location": 'ex:thing a mo:Location ; pkmn:id "thing" .',
    "PokemonSpecies": species("thing", 6),
}
ROLE_TARGETS = [
    ("use", "Item", "ex:thing"),
    ("hold", "Item", "ex:thing"),
    ("knownMove", "Move", "ex:move"),
    ("knownMoveType", "Type", "ex:fire"),
    ("partyType", "Type", "ex:fire"),
    ("atLocation", "Location", "ex:thing"),
    ("fieldMove", "Move", "ex:move"),
    ("fieldItem", "Item", "ex:thing"),
    ("partySpecies", "PokemonSpecies", "ex:thing"),
    ("tradedFor", "PokemonSpecies", "ex:thing"),
    ("fusesWith", "PokemonSpecies", "ex:thing"),
]


ZEN_MODE = 'ex:zen a pkmn:Ability ; pkmn:id "zen-mode" .'
SECOND_ABILITY = 'ex:schooling a pkmn:Ability ; pkmn:id "schooling" .'


def form_change(kind: str, battle_only: str) -> str:
    return (
        'ex:change a pkmn:FormChange ; pkmn:id "charmander:charmeleon" ; '
        "pkmn:fromSpecies ex:charmander ; pkmn:toSpecies ex:charmeleon ; "
        f'pkmn:formKind "{kind}" ; pkmn:isBattleOnly {battle_only} ; {IN_FIRST_GENERATION} .'
    )


def requires_edge(role: str, target: str) -> str:
    return reified_edge("ex:change", "requires", role, target)


def requirement(role: str, target: str = "ex:thing") -> str:
    """A REQUIRES edge of the form change `ex:change`."""
    return role_edge("ex:change", "requires", role, target)


def change_data(kind: str, *parts: str) -> str:
    """A battle-only form change, except for `alternate`, with its targets and `parts`."""
    battle_only = "false" if kind == "alternate" else "true"
    return (
        BASE
        + TARGETS["Item"]
        + ZEN_MODE
        + SECOND_ABILITY
        + form_change(kind, battle_only)
        + ("".join(parts))
    )


def change_facts(facts: str) -> str:
    return f"ex:change {facts} ."


def evolution(facts: str) -> str:
    """An evolution of Charmander with its species and `facts`."""
    return (
        'ex:evolution a pkmn:Evolution ; pkmn:id "charmander:charmeleon" ; '
        f"pkmn:fromSpecies ex:charmander ; pkmn:toSpecies ex:charmeleon ; {facts} ; "
        f"{IN_FIRST_GENERATION} ."
    )


@pytest.mark.parametrize("facts", ['pkmn:evoTrigger "level"', 'pkmn:condition "in the rain"'])
def test_evolution_with_a_method_conforms(validate_fixture, facts):
    assert validate_fixture(BASE + evolution(facts)).conforms


def test_evolution_without_a_method_fails(validate_fixture):
    data = BASE + evolution('pkmn:timeOfDay "day"')
    assert validate_fixture(data).rule_ids == {"V4"}


def test_evolution_with_both_species_conforms(validate_fixture):
    data = BASE + (
        'ex:evolution a pkmn:Evolution ; pkmn:id "charmander:charmeleon" ; '
        "pkmn:fromSpecies ex:charmander ; pkmn:toSpecies ex:charmeleon ; "
        f'pkmn:evoTrigger "level" ; {IN_FIRST_GENERATION} .'
    )
    assert validate_fixture(data).conforms


def test_evolution_without_target_species_fails(validate_fixture):
    data = BASE + (
        'ex:evolution a pkmn:Evolution ; pkmn:id "charmander:charmeleon" ; '
        f'pkmn:fromSpecies ex:charmander ; pkmn:evoTrigger "level" ; {IN_FIRST_GENERATION} .'
    )
    assert validate_fixture(data).rule_ids == {"V1"}


def test_evolution_with_two_source_species_fails(validate_fixture):
    data = BASE + (
        'ex:evolution a pkmn:Evolution ; pkmn:id "charmander:charmeleon" ; '
        "pkmn:fromSpecies ex:charmander , ex:charmeleon ; pkmn:toSpecies ex:charmeleon ; "
        f'pkmn:evoTrigger "level" ; {IN_FIRST_GENERATION} .'
    )
    assert validate_fixture(data).rule_ids == {"V1"}


def test_mega_form_change_battle_only_conforms(validate_fixture):
    # Charizard to Mega Charizard X holds Charizardite X.
    assert validate_fixture(change_data("mega", requirement("hold"))).conforms


def test_alternate_form_change_not_battle_only_conforms(validate_fixture):
    assert validate_fixture(change_data("alternate", requirement("use"))).conforms


def test_alternate_form_change_battle_only_fails(validate_fixture):
    data = BASE + TARGETS["Item"] + form_change("alternate", "true") + requirement("use")
    assert validate_fixture(data).rule_ids == {"V2"}


def test_mega_form_change_not_battle_only_fails(validate_fixture):
    data = BASE + TARGETS["Item"] + form_change("mega", "false") + requirement("hold")
    assert validate_fixture(data).rule_ids == {"V2"}


@pytest.mark.parametrize(
    ("kind", "parts"),
    [
        ("alternate", [requirement("hold"), change_facts('pkmn:trigger "passive"')]),
        (
            "alternate",
            [requirement("use"), requirement("fusesWith", "ex:charmeleon")],
        ),
        ("battle", [requirement("self", "ex:zen"), change_facts('pkmn:trigger "end_of_turn"')]),
        ("primal", [requirement("hold"), change_facts('pkmn:trigger "switch_in"')]),
        ("ultra_burst", [requirement("hold")]),
        ("gigantamax", []),
        ("terastal", []),
        (
            "terastal",
            [requirement("self", "ex:zen"), change_facts('pkmn:trigger "switch_in"')],
        ),
        ("mega", [TARGETS["Move"], requirement("knownMove", "ex:move")]),
        (
            "battle",
            [
                requirement("self", "ex:zen"),
                change_facts('pkmn:trigger "end_of_turn" ; pkmn:hpBelowThreshold 0.5'),
            ],
        ),
    ],
    ids=[
        "held-item",
        "fusion",
        "zen-mode",
        "primal",
        "ultra-burst",
        "gigantamax",
        "terastallization",
        "terastal-by-ability",
        "mega-by-known-move",
        "hp-limit",
    ],
)
def test_form_change_that_follows_its_kind_conforms(validate_fixture, kind, parts):
    assert validate_fixture(change_data(kind, *parts)).conforms


@pytest.mark.parametrize(
    ("kind", "parts"),
    [
        ("alternate", []),
        ("alternate", [requirement("hold")]),
        ("alternate", [requirement("use"), change_facts('pkmn:trigger "passive"')]),
        (
            "alternate",
            [
                requirement("hold"),
                requirement("fusesWith", "ex:charmeleon"),
                change_facts('pkmn:trigger "passive"'),
            ],
        ),
        ("battle", [change_facts('pkmn:trigger "end_of_turn"')]),
        ("battle", [requirement("self", "ex:zen")]),
        ("mega", []),
        ("mega", [requirement("hold"), change_facts('pkmn:trigger "passive"')]),
        ("ultra_burst", []),
        ("primal", [change_facts('pkmn:trigger "switch_in"')]),
        ("primal", [requirement("hold")]),
        ("gigantamax", [requirement("hold")]),
        ("gigantamax", [change_facts('pkmn:trigger "passive"')]),
        ("terastal", [change_facts('pkmn:trigger "switch_in"')]),
        ("ultra_burst", [TARGETS["Move"], requirement("knownMove", "ex:move")]),
        ("gigantamax", [change_facts("pkmn:hpAboveThreshold 1.5")]),
    ],
    ids=[
        "alternate-without-item",
        "held-item-without-trigger",
        "used-item-with-trigger",
        "fusion-without-use",
        "battle-without-ability",
        "battle-without-trigger",
        "mega-without-stone",
        "mega-with-trigger",
        "ultra-burst-without-item",
        "primal-without-orb",
        "primal-without-trigger",
        "gigantamax-with-item",
        "gigantamax-with-trigger",
        "terastal-trigger-without-ability",
        "ultra-burst-by-known-move",
        "hp-limit-above-1",
    ],
)
def test_form_change_that_breaks_its_kind_fails(validate_fixture, kind, parts):
    assert validate_fixture(change_data(kind, *parts)).rule_ids == {"E8"}


def test_form_change_with_2_abilities_fails(validate_fixture):
    abilities = requirement("self", "ex:zen") + requirement("self", "ex:schooling")
    data = change_data("battle", abilities, change_facts('pkmn:trigger "end_of_turn"'))
    assert validate_fixture(data).rule_ids == {"E3"}


def test_unknown_form_kind_fails(validate_fixture):
    assert "V2" in validate_fixture(BASE + form_change("giga", "true")).rule_ids


def test_form_change_without_species_fails(validate_fixture):
    data = GENERATION_NODE + (
        'ex:change a pkmn:FormChange ; pkmn:id "x" ; '
        f'pkmn:formKind "gigantamax" ; pkmn:isBattleOnly true ; {IN_FIRST_GENERATION} .'
    )
    assert validate_fixture(data).rule_ids == {"V1"}


@pytest.mark.parametrize(("role", "target_class", "target"), ROLE_TARGETS)
def test_role_with_matching_target_conforms(validate_fixture, role, target_class, target):
    data = BASE + TARGETS[target_class] + requires_edge(role, target)
    assert validate_fixture(data).conforms


def test_hold_pointing_at_a_move_fails(validate_fixture):
    data = BASE + TARGETS["Move"] + requires_edge("hold", "ex:move")
    assert validate_fixture(data).rule_ids == {"R1"}


def test_field_move_pointing_at_an_item_fails(validate_fixture):
    data = BASE + TARGETS["Item"] + requires_edge("fieldMove", "ex:thing")
    assert validate_fixture(data).rule_ids == {"R1"}


def test_unknown_role_fails(validate_fixture):
    data = BASE + TARGETS["Item"] + requires_edge("steal", "ex:thing")
    assert validate_fixture(data).rule_ids == {"R1"}


def test_missing_role_fails(validate_fixture):
    data = BASE + TARGETS["Item"] + "[] rdf:predicate pkmn:requires ; rdf:object ex:thing ."
    assert validate_fixture(data).rule_ids == {"R1"}


EVOLUTION = evolution('pkmn:evoTrigger "level"')
RAIN = 'ex:rain a pkmn:Weather ; pkmn:id "rain" ; pkmn:introducedIn ex:gen1 .'
SETTLEMENT = 'ex:town a mo:Settlement ; pkmn:id "town" .'
ROLE_OWNERS = BASE + EVOLUTION + SETTLEMENT + RAIN + ZEN_MODE + TARGETS["Item"] + TARGETS["Move"]


@pytest.mark.parametrize(
    ("subject", "role", "target"),
    [
        ("ex:evolution", "field", "ex:rain"),
        ("ex:evolution", "self", "ex:zen"),
        ("ex:town", "fieldMove", "ex:move"),
    ],
    ids=["evolution-field", "evolution-self", "settlement-field-move"],
)
def test_role_that_fits_its_start_node_conforms(validate_fixture, subject, role, target):
    data = ROLE_OWNERS + role_edge(subject, "requires", role, target)
    assert validate_fixture(data).conforms


@pytest.mark.parametrize(
    ("subject", "role", "target"),
    [
        ("ex:evolution", "move", "ex:move"),
        ("ex:evolution", "self", "ex:thing"),
        ("ex:evolution", "field", "ex:zen"),
        ("ex:town", "self", "ex:zen"),
    ],
    ids=["evolution-move", "self-to-item", "field-to-ability", "settlement-self"],
)
def test_role_that_does_not_fit_fails(validate_fixture, subject, role, target):
    data = ROLE_OWNERS + role_edge(subject, "requires", role, target)
    assert validate_fixture(data).rule_ids == {"R1"}
