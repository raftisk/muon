import pytest

from tests.unit.shapes.edge_fixtures import role_edge
from tests.unit.shapes.games_fixtures import (
    GENERATION_NODE,
    IN_FIRST_GENERATION,
    VALID_IN_FIRST_GENERATION,
    build_generation,
    build_version_group,
)

EFFECT_CLASSES = ["MoveEffect", "AbilityEffect", "ItemEffect"]


def effect(
    properties: str,
    effect_class: str = "MoveEffect",
    scope: str = VALID_IN_FIRST_GENERATION,
    local_name: str = "effect",
) -> str:
    pairs = " ; ".join(pair for pair in (properties, scope) if pair)
    node = f'ex:{local_name} a pkmn:{effect_class} ; pkmn:id "{local_name}" ; {pairs} .'
    return GENERATION_NODE + node


@pytest.mark.parametrize("effect_class", EFFECT_CLASSES)
def test_valid_effect_conforms(validate_fixture, effect_class):
    data = effect(
        'pkmn:probability 30 ; pkmn:powerMultiplier 1.5 ; pkmn:target "foe"', effect_class
    )
    assert validate_fixture(data).conforms


@pytest.mark.parametrize("effect_class", EFFECT_CLASSES)
def test_probability_above_100_fails(validate_fixture, effect_class):
    report = validate_fixture(
        effect("pkmn:probability 150 ; pkmn:powerMultiplier 1.5", effect_class)
    )
    assert report.rule_ids == {"E1"}


def test_negative_probability_fails(validate_fixture):
    assert validate_fixture(effect("pkmn:probability -1 ; pkmn:powerMultiplier 1.5")).rule_ids == {
        "E1"
    }


def test_stat_stages_above_six_fails(validate_fixture):
    assert validate_fixture(effect("pkmn:statStages 7 ; pkmn:powerMultiplier 1.5")).rule_ids == {
        "E1"
    }


def test_stat_stages_below_minus_six_fails(validate_fixture):
    assert validate_fixture(effect("pkmn:statStages -7 ; pkmn:powerMultiplier 1.5")).rule_ids == {
        "E1"
    }


def test_hp_below_threshold_above_one_fails(validate_fixture):
    data = effect("pkmn:hpBelowThreshold 2.0 ; pkmn:powerMultiplier 1.5", "AbilityEffect")
    assert validate_fixture(data).rule_ids == {"E1"}


def test_hp_below_threshold_half_conforms(validate_fixture):
    data = effect(
        'pkmn:hpBelowThreshold 0.5 ; pkmn:trigger "low_hp" ; pkmn:powerMultiplier 1.5',
        "AbilityEffect",
    )
    assert validate_fixture(data).conforms


@pytest.mark.parametrize("effect_class", EFFECT_CLASSES)
def test_a_duration_in_turns_conforms(validate_fixture, effect_class):
    data = effect("pkmn:durationTurns 5 ; pkmn:powerMultiplier 1.5", effect_class)
    assert validate_fixture(data).conforms


@pytest.mark.parametrize("value", ["0", "1.5", "4 , 5"])
def test_a_wrong_duration_fails(validate_fixture, value):
    data = effect(f"pkmn:durationTurns {value} ; pkmn:powerMultiplier 1.5", "AbilityEffect")
    assert validate_fixture(data).rule_ids == {"E1"}


@pytest.mark.parametrize("effect_class", EFFECT_CLASSES)
def test_low_hp_with_no_threshold_fails(validate_fixture, effect_class):
    data = effect('pkmn:trigger "low_hp" ; pkmn:powerMultiplier 1.5', effect_class)
    assert validate_fixture(data).rule_ids == {"E10"}


def test_unknown_trigger_fails(validate_fixture):
    data = effect('pkmn:trigger "on_sneeze" ; pkmn:powerMultiplier 1.5', "AbilityEffect")
    assert validate_fixture(data).rule_ids == {"E1"}


def test_unknown_target_fails(validate_fixture):
    data = effect('pkmn:target "everyone" ; pkmn:powerMultiplier 1.5')
    assert validate_fixture(data).rule_ids == {"E1"}


def test_effect_text_on_ability_conforms(validate_fixture):
    data = 'ex:static a pkmn:Ability ; pkmn:id "static" ; pkmn:effectText "May paralyze." .'
    assert validate_fixture(data).conforms


def test_effect_text_on_berry_conforms(validate_fixture):
    data = GENERATION_NODE + (
        'ex:oran a pkmn:Berry ; pkmn:id "oran" ; pkmn:introducedIn ex:gen1 ; '
        'pkmn:effectText "Restores 10 HP." .'
    )
    assert validate_fixture(data).conforms


def test_effect_text_on_type_fails(validate_fixture):
    data = 'ex:fire a pkmn:Type ; pkmn:id "fire" ; pkmn:effectText "Hot." .'
    assert validate_fixture(data).rule_ids == {"X3"}


def test_effect_text_on_effect_node_fails(validate_fixture):
    data = effect('pkmn:effectText "Hot." ; pkmn:powerMultiplier 1.5')
    assert validate_fixture(data).rule_ids == {"X3"}


def test_overworld_move_effect_without_action_edge_conforms(validate_fixture):
    data = effect('pkmn:isOverworld true ; pkmn:overworldEffect "Finds items."')
    assert validate_fixture(data).conforms


@pytest.mark.parametrize("effect_class", ["MoveEffect", "AbilityEffect"])
@pytest.mark.parametrize(
    "properties",
    [
        'pkmn:overworldEffect "Finds items."',
        'pkmn:isOverworld false ; pkmn:overworldEffect "Finds items."',
        'pkmn:isOverworld true ; pkmn:overworldEffect "Finds items." , "Finds Honey."',
        'pkmn:isOverworld true ; pkmn:overworldEffect ""',
    ],
    ids=["no-flag", "battle", "two-texts", "empty"],
)
def test_a_wrong_overworld_text_fails(validate_fixture, effect_class, properties):
    data = effect(f"{properties} ; pkmn:powerMultiplier 1.5", effect_class)
    assert validate_fixture(data).rule_ids == {"E1"}


def test_unseen_fist_effect_conforms(validate_fixture):
    contact = 'ex:contact a pkmn:MoveFlag ; pkmn:id "contact" .'
    properties = 'pkmn:isProtectable false ; pkmn:trigger "on_attack"'
    requirement = role_edge("ex:effect", "requires", "move", "ex:contact")
    data = contact + effect(properties, "AbilityEffect") + requirement
    assert validate_fixture(data).conforms


GAMES = build_version_group("games", "games")
TWO_GENERATIONS = build_generation(3) + build_generation(4)


def method(scope: str) -> str:
    """An evolution, the kind of node that still states its generations as a range."""
    species = "".join(
        f'ex:{name} a pkmn:PokemonSpecies ; pkmn:id "{name}" ; pkmn:pokedexNumber {dex} ; '
        "pkmn:primaryType ex:electric ; pkmn:isGenderless false ; pkmn:femaleRate 0.5 ."
        for name, dex in (("pichu", 172), ("pikachu", 25))
    )
    electric = 'ex:electric a pkmn:Type ; pkmn:id "electric" .'
    node = (
        'ex:method a pkmn:Evolution ; pkmn:id "pichu:pikachu" ; pkmn:fromSpecies ex:pichu ; '
        f'pkmn:toSpecies ex:pikachu ; pkmn:evoTrigger "friendship" ; {scope} .'
    )
    return GENERATION_NODE + TWO_GENERATIONS + species + electric + node


@pytest.mark.parametrize("effect_class", EFFECT_CLASSES)
def test_an_effect_with_2_generations_and_a_gap_conforms(validate_fixture, effect_class):
    scope = "pkmn:validIn ex:gen1 , ex:gen3"
    data = build_generation(3) + effect("pkmn:powerMultiplier 1.5", effect_class, scope)
    assert validate_fixture(data).conforms


@pytest.mark.parametrize("effect_class", EFFECT_CLASSES)
@pytest.mark.parametrize(
    "scope",
    [
        "",
        "pkmn:validIn ex:gen1 ; pkmn:introducedIn ex:gen1",
        "pkmn:validIn ex:gen1 ; pkmn:lastValidIn ex:gen1",
    ],
    ids=["no-generation", "introduced-in", "last-valid-in"],
)
def test_an_effect_with_wrong_generation_edges_fails(validate_fixture, effect_class, scope):
    data = effect("pkmn:powerMultiplier 1.5", effect_class, scope)
    assert validate_fixture(data).rule_ids == {"G5"}


@pytest.mark.parametrize(
    ("generations", "conforms"),
    [("ex:gen1", True), ("ex:gen1 , ex:gen3", False), ("ex:gen3", False)],
    ids=["same", "one-more", "another"],
)
def test_the_generations_of_the_games_are_those_of_the_effect(
    validate_fixture, generations, conforms
):
    scope = f"pkmn:validIn {generations} ; pkmn:inVersionGroup ex:games"
    data = GAMES + build_generation(3) + effect("pkmn:powerMultiplier 1.5", scope=scope)

    report = validate_fixture(data)

    assert report.rule_ids == (set() if conforms else {"G5"})


@pytest.mark.parametrize(
    "scope",
    ["", "pkmn:introducedIn ex:gen1 , ex:gen3"],
    ids=["no-start", "two-starts"],
)
def test_method_without_exactly_one_start_fails(validate_fixture, scope):
    assert validate_fixture(method(scope)).rule_ids == {"G3"}


def test_method_with_two_ends_fails(validate_fixture):
    scope = IN_FIRST_GENERATION + " ; pkmn:lastValidIn ex:gen3 , ex:gen4"
    assert validate_fixture(method(scope)).rule_ids == {"G3"}


def test_method_that_ends_before_it_starts_fails_and_names_both(validate_fixture):
    report = validate_fixture(method("pkmn:introducedIn ex:gen4 ; pkmn:lastValidIn ex:gen3"))

    assert report.rule_ids == {"G3"}
    assert any("gen3" in message and "gen4" in message for message in report.messages)


def test_method_that_starts_and_ends_in_1_generation_conforms(validate_fixture):
    report = validate_fixture(method("pkmn:introducedIn ex:gen3 ; pkmn:lastValidIn ex:gen3"))

    assert report.conforms, report.messages


@pytest.mark.parametrize(
    ("effect_class", "properties"),
    [
        ("MoveEffect", "pkmn:isOverworld true , false ; pkmn:powerMultiplier 1.5"),
        ("AbilityEffect", "pkmn:isOverworld true , false ; pkmn:powerMultiplier 1.5"),
        ("AbilityEffect", 'pkmn:isProtectable "no"'),
        ("AbilityEffect", "pkmn:isProtectable true , false"),
    ],
)
def test_wrong_effect_booleans_fail(validate_fixture, effect_class, properties):
    assert validate_fixture(effect(properties, effect_class)).rule_ids == {"E1"}


ATTACK = 'ex:attack a pkmn:Stat ; pkmn:id "attack" .'
DEFENSE = 'ex:defense a pkmn:Stat ; pkmn:id "defense" .'
HP = 'ex:hp a pkmn:Stat ; pkmn:id "hp" .'
CRITICAL = 'ex:critical a pkmn:BattleStat ; pkmn:id "critical-hit-ratio" .'
BURN = 'ex:burn a pkmn:StatusCondition ; pkmn:id "burn" .'
FIRE = 'ex:fire a pkmn:Type ; pkmn:id "fire" .'
ELECTRIC = 'ex:electric a pkmn:Type ; pkmn:id "electric" .'
FAIRY = 'ex:fairy a pkmn:Type ; pkmn:id "fairy" .'
CONTACT = 'ex:contact a pkmn:MoveFlag ; pkmn:id "contact" .'
STATIC = 'ex:static a pkmn:Ability ; pkmn:id "static" .'
TARGETS = ATTACK + DEFENSE + HP + CRITICAL + BURN + FIRE + ELECTRIC + FAIRY + CONTACT + STATIC


def effects(*effect_snippets: str) -> str:
    """Effect nodes with their targets. Each snippet comes from `effect`."""
    return TARGETS + "".join(effect_snippets)


def test_shell_smash_as_2_nodes_conforms(validate_fixture):
    raised = "pkmn:statStages 2 ; pkmn:affectsStat ex:attack , ex:defense"
    lowered = "pkmn:statStages -1 ; pkmn:affectsStat ex:defense"
    data = effects(effect(raised), effect(lowered, local_name="second"))
    assert validate_fixture(data).conforms


def test_2_action_properties_fail(validate_fixture):
    properties = "pkmn:inflictsCondition ex:burn ; pkmn:curesCondition ex:burn"
    data = effects(effect(properties, "AbilityEffect"))
    assert validate_fixture(data).rule_ids == {"E2"}


def test_rocky_helmet_without_an_action_edge_conforms(validate_fixture):
    properties = 'pkmn:hpChange -0.1667 ; pkmn:hpBasis "max_hp" ; pkmn:trigger "on_hit"'
    assert validate_fixture(effects(effect(properties, "ItemEffect"))).conforms


def test_fluffy_as_2_nodes_conforms(validate_fixture):
    contact = 'pkmn:damageMultiplier 0.5 ; pkmn:trigger "on_hit"'
    fire = 'pkmn:damageMultiplier 2.0 ; pkmn:trigger "on_hit"'
    data = effects(
        effect(contact, "AbilityEffect"),
        effect(fire, "AbilityEffect", local_name="second"),
        role_edge("ex:effect", "requires", "move", "ex:contact"),
        role_edge("ex:second", "requires", "move", "ex:fire"),
    )
    assert validate_fixture(data).conforms


def test_stat_multiplier_with_its_stat_conforms(validate_fixture):
    properties = "pkmn:statMultiplier 1.5 ; pkmn:affectsStat ex:attack"
    assert validate_fixture(effects(effect(properties, "ItemEffect"))).conforms


def test_critical_hit_ratio_can_be_raised(validate_fixture):
    properties = "pkmn:statStages 2 ; pkmn:affectsStat ex:critical"
    assert validate_fixture(effects(effect(properties))).conforms


@pytest.mark.parametrize(
    "properties",
    [
        "pkmn:statMultiplier 1.5",
        "pkmn:powerMultiplier 1.2 ; pkmn:damageMultiplier 1.3",
        "pkmn:powerMultiplier 1.2 ; pkmn:affectsStat ex:attack",
        "pkmn:damageMultiplier 1.2 ; pkmn:affectsStat ex:attack",
        "pkmn:damageMultiplier 0.0",
        "pkmn:powerMultiplier 1.2 , 1.5",
        "pkmn:statStages 1 ; pkmn:affectsStat ex:hp",
        "pkmn:blocksStatDrop ex:hp",
        "pkmn:blocksStatDrop ex:critical",
    ],
    ids=[
        "stat-multiplier-without-stat",
        "2-multipliers",
        "power-with-stat",
        "damage-with-stat",
        "zero-multiplier",
        "repeated-multiplier",
        "affects-hp",
        "blocks-hp-drop",
        "blocks-critical-drop",
    ],
)
def test_wrong_multiplier_or_stat_target_fails(validate_fixture, properties):
    data = effects(effect(properties, "ItemEffect"))
    assert validate_fixture(data).rule_ids == {"E4"}


@pytest.mark.parametrize(
    "properties",
    [
        'pkmn:hpChange 0.25 ; pkmn:hpBasis "max_hp" ; pkmn:restoresStat ex:hp',
        "pkmn:amount 10 ; pkmn:restoresStat ex:hp",
        'pkmn:hpChange -0.5 ; pkmn:hpBasis "current_hp"',
        'pkmn:hpChange 1.0 ; pkmn:hpBasis "damage_dealt" ; pkmn:restoresStat ex:hp',
    ],
    ids=["share", "amount", "loss", "whole"],
)
def test_valid_hp_effect_conforms(validate_fixture, properties):
    assert validate_fixture(effects(effect(properties, "ItemEffect"))).conforms


@pytest.mark.parametrize(
    "properties",
    [
        "pkmn:hpChange 0.25",
        'pkmn:hpBasis "max_hp"',
        'pkmn:hpChange 1.5 ; pkmn:hpBasis "max_hp"',
        'pkmn:hpChange 0.0 ; pkmn:hpBasis "max_hp"',
        'pkmn:hpChange 0.5 ; pkmn:hpBasis "base_hp"',
        "pkmn:restoresStat ex:hp",
        'pkmn:amount 10 ; pkmn:hpChange 0.25 ; pkmn:hpBasis "max_hp" ; pkmn:restoresStat ex:hp',
        'pkmn:hpChange -0.25 ; pkmn:hpBasis "max_hp" ; pkmn:restoresStat ex:hp',
        'pkmn:amount 10 ; pkmn:hpChange -0.25 ; pkmn:hpBasis "max_hp" ; pkmn:restoresStat ex:hp',
    ],
    ids=[
        "no-basis",
        "basis-alone",
        "above-1",
        "zero",
        "unknown-basis",
        "restore-without-value",
        "amount-and-share",
        "loss-that-restores",
        "loss-with-amount",
    ],
)
def test_wrong_hp_effect_fails(validate_fixture, properties):
    data = effects(effect(properties, "ItemEffect"))
    assert validate_fixture(data).rule_ids == {"E5"}


def test_pixilate_with_target_move_conforms(validate_fixture):
    properties = 'pkmn:target "move" ; pkmn:setsType ex:fairy ; pkmn:powerMultiplier 1.2'
    assert validate_fixture(effects(effect(properties, "AbilityEffect"))).conforms


def test_target_move_without_a_change_to_the_move_fails(validate_fixture):
    data = effects(effect('pkmn:target "move" ; pkmn:isProtectable false', "AbilityEffect"))
    assert validate_fixture(data).rule_ids == {"E6"}


def test_volt_absorb_as_immunity_and_reward_nodes_conforms(validate_fixture):
    immunity = 'pkmn:immuneTo ex:electric ; pkmn:trigger "passive"'
    reward = (
        'pkmn:hpChange 0.25 ; pkmn:hpBasis "max_hp" ; pkmn:restoresStat ex:hp ; '
        'pkmn:trigger "on_hit"'
    )
    data = effects(
        effect(immunity, "AbilityEffect"),
        effect(reward, "AbilityEffect", local_name="second"),
        role_edge("ex:second", "requires", "move", "ex:electric"),
    )
    assert validate_fixture(data).conforms


@pytest.mark.parametrize(
    "properties",
    [
        'pkmn:immuneTo ex:burn ; pkmn:trigger "passive"',
        "pkmn:immuneTo ex:electric",
        'pkmn:immuneTo ex:contact ; pkmn:trigger "on_hit"',
    ],
    ids=["condition-target", "no-trigger", "active-trigger"],
)
def test_wrong_immunity_fails(validate_fixture, properties):
    data = effects(effect(properties, "AbilityEffect"))
    assert validate_fixture(data).rule_ids == {"E7"}


SANDSTORM = 'ex:sandstorm a pkmn:Weather ; pkmn:id "sandstorm" ; pkmn:introducedIn ex:gen1 .'
FLINCH = 'ex:flinch a pkmn:VolatileCondition ; pkmn:id "flinch" .'
PIKACHU = (
    'ex:pikachu a pkmn:PokemonSpecies ; pkmn:id "pikachu" ; pkmn:pokedexNumber 25 ; '
    "pkmn:primaryType ex:electric ; pkmn:isGenderless false ; pkmn:femaleRate 0.5 ."
)
ITEM = 'ex:iron-ball a pkmn:Item ; pkmn:id "iron-ball" ; pkmn:introducedIn ex:gen1 .'
PHYSICAL = 'ex:physical a pkmn:MoveDamageClass ; pkmn:id "physical" .'
NAMED_THINGS = SANDSTORM + FLINCH + PIKACHU + ITEM + PHYSICAL
ROLE_PROPERTIES = ["requires", "hasException"]


def effect_edges(edge_property: str, role: str, target: str) -> str:
    data = effects(effect('pkmn:trigger "passive" ; pkmn:powerMultiplier 1.5', "AbilityEffect"))
    return data + NAMED_THINGS + role_edge("ex:effect", edge_property, role, target)


@pytest.mark.parametrize("edge_property", ROLE_PROPERTIES)
@pytest.mark.parametrize(
    ("role", "target"),
    [
        ("move", "ex:fire"),
        ("move", "ex:contact"),
        ("move", "ex:physical"),
        ("field", "ex:sandstorm"),
        ("self", "ex:flinch"),
        ("self", "ex:pikachu"),
        ("foe", "ex:static"),
        ("ally", "ex:iron-ball"),
    ],
)
def test_effect_role_with_matching_target_conforms(validate_fixture, edge_property, role, target):
    assert validate_fixture(effect_edges(edge_property, role, target)).conforms


@pytest.mark.parametrize("edge_property", ROLE_PROPERTIES)
@pytest.mark.parametrize(
    ("role", "target"),
    [
        ("field", "ex:fire"),
        ("move", "ex:static"),
        ("self", "ex:contact"),
        ("hold", "ex:iron-ball"),
    ],
    ids=["field-to-type", "move-to-ability", "self-to-flag", "hold"],
)
def test_effect_role_that_does_not_fit_fails(validate_fixture, edge_property, role, target):
    report = validate_fixture(effect_edges(edge_property, role, target))
    assert report.rule_ids == {"R1"}


@pytest.mark.parametrize("edge_property", ROLE_PROPERTIES)
def test_effect_edge_without_a_role_fails(validate_fixture, edge_property):
    properties = f"pkmn:{edge_property} ex:fire ; pkmn:powerMultiplier 1.5"
    data = effects(effect(properties, "AbilityEffect"))
    assert validate_fixture(data).rule_ids == {"R1"}


@pytest.mark.parametrize(
    "trigger", ["on_condition_gained", "on_stat_lowered", "on_other_faint", "on_self_faint"]
)
def test_new_trigger_conforms(validate_fixture, trigger):
    data = effect(f'pkmn:trigger "{trigger}" ; pkmn:powerMultiplier 1.5', "AbilityEffect")
    assert validate_fixture(data).conforms


def test_target_all_conforms(validate_fixture):
    data = effect('pkmn:target "all" ; pkmn:powerMultiplier 1.5')
    assert validate_fixture(data).conforms


@pytest.mark.parametrize(
    "properties",
    ['pkmn:action "force_switch" ; pkmn:target "self"', 'pkmn:action "block_forced_switch"'],
)
def test_action_alone_conforms(validate_fixture, properties):
    assert validate_fixture(effect(properties)).conforms


@pytest.mark.parametrize("effect_class", EFFECT_CLASSES)
@pytest.mark.parametrize("target", ["self", "foe"])
def test_faint_with_its_target_conforms(validate_fixture, effect_class, target):
    data = effect(f'pkmn:action "faint" ; pkmn:target "{target}"', effect_class)
    assert validate_fixture(data).conforms


@pytest.mark.parametrize("effect_class", EFFECT_CLASSES)
def test_faint_with_no_target_fails(validate_fixture, effect_class):
    assert validate_fixture(effect('pkmn:action "faint"', effect_class)).rule_ids == {"E11"}


def test_unknown_action_fails(validate_fixture):
    assert validate_fixture(effect('pkmn:action "explode"')).rule_ids == {"E1"}


@pytest.mark.parametrize(
    "properties",
    [
        'pkmn:action "endure" ; pkmn:affectsStat ex:attack',
        'pkmn:action "endure" ; pkmn:powerMultiplier 1.5',
    ],
    ids=["action-edge", "multiplier"],
)
def test_action_with_another_action_fails(validate_fixture, properties):
    assert validate_fixture(effects(effect(properties))).rule_ids == {"E2"}


def test_a_move_effect_with_only_a_power_basis_conforms(validate_fixture):
    assert validate_fixture(effect('pkmn:powerBasis "weight"')).conforms


@pytest.mark.parametrize(
    ("effect_class", "value"),
    [("MoveEffect", "height"), ("ItemEffect", "weight"), ("AbilityEffect", "weight")],
)
def test_wrong_power_basis_fails(validate_fixture, effect_class, value):
    data = effect(f'pkmn:powerBasis "{value}" ; pkmn:powerMultiplier 1.5', effect_class)
    assert validate_fixture(data).rule_ids == {"E1"}


def test_hp_above_threshold_of_1_conforms(validate_fixture):
    assert validate_fixture(
        effect("pkmn:hpAboveThreshold 1.0 ; pkmn:powerMultiplier 1.5", "AbilityEffect")
    ).conforms


def test_hp_above_threshold_above_1_fails(validate_fixture):
    data = effect("pkmn:hpAboveThreshold 1.5 ; pkmn:powerMultiplier 1.5", "AbilityEffect")
    assert validate_fixture(data).rule_ids == {"E1"}


def test_immunity_to_a_field_condition_conforms(validate_fixture):
    properties = 'pkmn:immuneTo ex:sandstorm ; pkmn:trigger "passive"'
    data = GENERATION_NODE + SANDSTORM + effect(properties, "AbilityEffect")
    assert validate_fixture(data).conforms


@pytest.mark.parametrize(
    "properties",
    [
        'pkmn:hpChange 0.25 ; pkmn:hpBasis "max_hp"',
        'pkmn:hpChange 0.25 ; pkmn:hpBasis "max_hp" ; pkmn:restoresStat ex:attack',
    ],
    ids=["no-restore", "restores-another-stat"],
)
def test_hp_gain_without_restoring_hp_fails(validate_fixture, properties):
    assert validate_fixture(effects(effect(properties, "ItemEffect"))).rule_ids == {"E5"}


ACTION_OWNERS = ["MoveEffect", "AbilityEffect"]


@pytest.mark.parametrize("effect_class", ACTION_OWNERS)
@pytest.mark.parametrize(
    "properties",
    [
        "",
        'pkmn:condition "Only at night."',
        'pkmn:trigger "on_hit"',
        "pkmn:isOverworld false",
        "pkmn:isOverworld true",
        "pkmn:probability 30",
    ],
    ids=["valid-in", "condition", "trigger", "not-overworld", "overworld-with-no-text", "filters"],
)
def test_an_effect_with_no_action_fails(validate_fixture, effect_class, properties):
    data = effects(effect(properties, effect_class))
    assert validate_fixture(data).rule_ids == {"E9"}


FIELD = 'ex:rain a pkmn:Weather ; pkmn:id "rain" .'


@pytest.mark.parametrize("effect_class", ACTION_OWNERS)
@pytest.mark.parametrize(
    "properties",
    [
        "pkmn:inflictsCondition ex:burn",
        "pkmn:curesCondition ex:burn",
        "pkmn:blocksCondition ex:burn",
        'pkmn:immuneTo ex:fire ; pkmn:trigger "passive"',
        "pkmn:setsField ex:rain",
        "pkmn:removesField ex:rain",
        "pkmn:setsType ex:fire",
        "pkmn:affectsStat ex:attack ; pkmn:statStages 1",
        "pkmn:blocksStatDrop ex:attack",
        'pkmn:restoresStat ex:hp ; pkmn:hpChange 0.25 ; pkmn:hpBasis "max_hp"',
        "pkmn:affectsStat ex:attack ; pkmn:statMultiplier 1.5",
        "pkmn:powerMultiplier 1.5",
        "pkmn:damageMultiplier 0.5",
        'pkmn:hpChange -0.125 ; pkmn:hpBasis "max_hp"',
        "pkmn:isProtectable false",
        'pkmn:action "endure"',
        'pkmn:isOverworld true ; pkmn:overworldEffect "Finds items."',
    ],
)
def test_an_effect_with_1_action_conforms(validate_fixture, effect_class, properties):
    assert validate_fixture(FIELD + effects(effect(properties, effect_class))).conforms
