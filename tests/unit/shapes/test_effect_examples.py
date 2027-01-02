"""Facts about real moves, abilities, items and methods, written with the pkmn terms.

Each example is 1 whole fact, so that a change to 1 rule shows which facts it breaks.
"""

import pytest

from tests.unit.shapes.edge_fixtures import role_edge
from tests.unit.shapes.games_fixtures import (
    GENERATION_NODE,
    IN_FIRST_GENERATION,
    VALID_IN_FIRST_GENERATION,
)
from tests.unit.shapes.move_fixtures import build_move


def declare(local_name: str, class_name: str) -> str:
    """A node that an edge points at. Items and weathers need their generation."""
    needs_start = class_name in ("pkmn:Item", "pkmn:Weather")
    start = " ; pkmn:introducedIn ex:gen1" if needs_start else ""
    return f'ex:{local_name} a {class_name} ; pkmn:id "{local_name}"{start} .'


def species(local_name: str, dex: int) -> str:
    return (
        f'ex:{local_name} a pkmn:PokemonSpecies ; pkmn:id "{local_name}" ; '
        f"pkmn:pokedexNumber {dex} ; pkmn:primaryType ex:electric ; "
        "pkmn:isGenderless false ; pkmn:femaleRate 0.5 ."
    )


def effect(effect_class: str, facts: str, local_name: str = "effect") -> str:
    return (
        f'ex:{local_name} a pkmn:{effect_class} ; pkmn:id "{local_name}" ; {facts} ; '
        f"{VALID_IN_FIRST_GENERATION} ."
    )


def requires(role: str, *targets: str, subject: str = "ex:effect") -> str:
    return "".join(role_edge(subject, "requires", role, f"ex:{target}") for target in targets)


def excepts(role: str, *targets: str, subject: str = "ex:effect") -> str:
    return "".join(role_edge(subject, "hasException", role, f"ex:{target}") for target in targets)


def method(method_class: str, facts: str) -> str:
    """An evolution or a form change between 2 species."""
    return (
        f'ex:method a pkmn:{method_class} ; pkmn:id "charjabug:vikavolt" ; '
        f"pkmn:fromSpecies ex:charjabug ; pkmn:toSpecies ex:vikavolt ; {facts} ; "
        f"{IN_FIRST_GENERATION} ."
    )


STATUSES = ("burn", "freeze", "paralysis", "poison", "badly-poisoned", "sleep")
NAMED_THINGS = GENERATION_NODE + "".join(
    [
        *(declare(status, "pkmn:StatusCondition") for status in STATUSES),
        *(declare(stat, "pkmn:Stat") for stat in ("attack", "special-attack", "defense", "speed")),
        *(
            declare(name, "pkmn:VolatileCondition")
            for name in ("flinch", "landed", "recharging", "sky-high")
        ),
        *(declare(name, "pkmn:Weather") for name in ("rain", "sandstorm")),
        *(declare(name, "pkmn:Type") for name in ("electric", "ground")),
        *(declare(name, "pkmn:Ability") for name in ("sword-of-ruin", "schooling", "zen-mode")),
        *(declare(name, "mo:Location") for name in ("vast-poni-canyon", "mount-lanakila")),
        declare("contact", "pkmn:MoveFlag"),
        declare("gravity", "pkmn:FieldEffect"),
        declare("iron-ball", "pkmn:Item"),
        declare("physical", "pkmn:MoveDamageClass"),
        build_move("thousand-arrows", type_local_name="ground", damage_class_local_name="physical"),
        species("pikachu", 25),
        species("charjabug", 737),
        species("vikavolt", 738),
    ]
)

STEADFAST = effect(
    "AbilityEffect",
    'pkmn:trigger "on_condition_gained" ; pkmn:statStages 1 ; pkmn:affectsStat ex:speed',
) + requires("self", "flinch")

GUTS = effect("AbilityEffect", "pkmn:statMultiplier 1.5 ; pkmn:affectsStat ex:attack") + requires(
    "self", *STATUSES
)

LIGHT_BALL = effect(
    "ItemEffect", "pkmn:statMultiplier 2.0 ; pkmn:affectsStat ex:attack , ex:special-attack"
) + requires("self", "pikachu")

SOUL_HEART = effect(
    "AbilityEffect",
    'pkmn:trigger "on_other_faint" ; pkmn:statStages 1 ; '
    'pkmn:affectsStat ex:special-attack ; pkmn:target "self"',
)

AFTERMATH = effect(
    "AbilityEffect",
    'pkmn:trigger "on_self_faint" ; pkmn:target "foe" ; pkmn:hpChange -0.25 ; '
    'pkmn:hpBasis "max_hp"',
) + requires("move", "contact")

SWORD_OF_RUIN = (
    effect(
        "AbilityEffect",
        'pkmn:statMultiplier 0.75 ; pkmn:affectsStat ex:defense ; pkmn:target "foe"',
    )
    + excepts("foe", "sword-of-ruin")
    + effect(
        "AbilityEffect",
        'pkmn:statMultiplier 0.75 ; pkmn:affectsStat ex:defense ; pkmn:target "ally"',
        local_name="second",
    )
    + excepts("ally", "sword-of-ruin", subject="ex:second")
)

FOCUS_SASH = effect(
    "ItemEffect",
    'pkmn:action "endure" ; pkmn:hpAboveThreshold 1.0 ; pkmn:trigger "on_hit" ; pkmn:target "self"',
)

VENOSHOCK = effect("MoveEffect", "pkmn:powerMultiplier 2.0") + requires(
    "foe", "poison", "badly-poisoned"
)

U_TURN = effect("MoveEffect", 'pkmn:action "force_switch" ; pkmn:target "self"')

SUCTION_CUPS = effect("AbilityEffect", 'pkmn:action "block_forced_switch" ; pkmn:trigger "passive"')

LEVITATE = (
    effect("AbilityEffect", 'pkmn:immuneTo ex:ground ; pkmn:trigger "passive"')
    + excepts("field", "gravity")
    + excepts("self", "iron-ball", "landed")
    + excepts("move", "thousand-arrows")
)

SMACK_DOWN = effect("MoveEffect", 'pkmn:inflictsCondition ex:landed ; pkmn:target "foe"')

HYPER_BEAM = effect("MoveEffect", 'pkmn:inflictsCondition ex:recharging ; pkmn:target "self"')

EXPLOSION = effect("MoveEffect", 'pkmn:action "faint" ; pkmn:target "self"')

METRONOME = effect("MoveEffect", 'pkmn:action "call_move" ; pkmn:target "self"')

GUST = effect("MoveEffect", 'pkmn:action "hit_semi_invulnerable"') + requires("foe", "sky-high")

CLOUD_NINE = effect(
    "AbilityEffect", 'pkmn:blocksCondition ex:rain , ex:sandstorm ; pkmn:trigger "passive"'
)

SAND_VEIL = effect("AbilityEffect", 'pkmn:immuneTo ex:sandstorm ; pkmn:trigger "passive"')

SCHOOLING = method(
    "FormChange",
    'pkmn:formKind "battle" ; pkmn:isBattleOnly true ; pkmn:trigger "switch_in" ; '
    "pkmn:hpAboveThreshold 0.25",
) + requires("self", "schooling", subject="ex:method")

ZEN_MODE = method(
    "FormChange",
    'pkmn:formKind "battle" ; pkmn:isBattleOnly true ; pkmn:trigger "end_of_turn" ; '
    "pkmn:hpBelowThreshold 0.5",
) + requires("self", "zen-mode", subject="ex:method")

CHARJABUG = method(
    "Evolution", 'pkmn:evoTrigger "level" ; pkmn:condition "In a special magnetic field."'
) + requires("atLocation", "vast-poni-canyon", "mount-lanakila", subject="ex:method")

EXAMPLES = {
    "steadfast": STEADFAST,
    "guts": GUTS,
    "light-ball": LIGHT_BALL,
    "soul-heart": SOUL_HEART,
    "aftermath": AFTERMATH,
    "sword-of-ruin": SWORD_OF_RUIN,
    "focus-sash": FOCUS_SASH,
    "venoshock": VENOSHOCK,
    "u-turn": U_TURN,
    "suction-cups": SUCTION_CUPS,
    "levitate": LEVITATE,
    "smack-down": SMACK_DOWN,
    "hyper-beam": HYPER_BEAM,
    "explosion": EXPLOSION,
    "metronome": METRONOME,
    "gust": GUST,
    "cloud-nine": CLOUD_NINE,
    "sand-veil": SAND_VEIL,
    "schooling": SCHOOLING,
    "zen-mode": ZEN_MODE,
    "charjabug-to-vikavolt": CHARJABUG,
}


@pytest.mark.parametrize("facts", EXAMPLES.values(), ids=EXAMPLES.keys())
def test_example_conforms(validate_fixture, facts):
    report = validate_fixture(NAMED_THINGS + facts)
    assert report.conforms, report.messages
