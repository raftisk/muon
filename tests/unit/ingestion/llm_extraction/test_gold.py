from pathlib import Path

import pytest

from muon.ingestion.batch import EdgeRecord, NodeRef
from muon.ingestion.llm_extraction.gold import (
    GoldError,
    GoldScore,
    GoldSet,
    Ratio,
    load_gold_set,
    score_gold,
)
from muon.ingestion.llm_extraction.job import InputItem
from muon.ingestion.llm_extraction.mapper import ExtractionState
from muon.ingestion.llm_extraction.slice import SchemaSlice
from tests.unit.ingestion.llm_extraction.feebas_job import PKMN, FeebasJob
from tests.unit.ingestion.llm_extraction.gold_fakes import (
    BLAZE_GOLD,
    FEEBAS_GOLD,
    AbilityJob,
    build_ability_item,
    build_ability_slice,
    build_effect_batch,
    store_answer,
    write_gold,
)
from tests.unit.ingestion.llm_extraction.run_fakes import build_items, prepare_feebas

HEADER = 'scope_fields = ["validIn"]\n'
RECORD_HEAD = (
    HEADER + '[[owner]]\nid = "x"\n[[owner.record]]\nclass = "AbilityEffect"\n'
    'trigger = "passive"\n[[owner.record]]\nclass = "AbilityEffect"\n'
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
    assert gold.scope_terms == {PKMN + "validIn"}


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
        ('immuneTo = [{ id = "fire", role = "x" }]', "immuneTo", "has no property 'role'"),
        ('immuneTo = ["fire", "fire"]', "immuneTo", "listed twice"),
        ("immuneTo = [3]", "immuneTo", "needs a text id"),
        ('trigger = "passive"\noptional = ["target"]', "optional", "not a field of the record"),
        (
            'trigger = "passive"\nvalidIn = ["generation-v"]\noptional = ["validIn"]',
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


def test_2_targets_on_a_single_edge_are_named(tmp_path: Path) -> None:
    line = 'introducedIn = ["generation-i", "generation-ii"]'
    text = FEEBAS_GOLD.replace('introducedIn = "generation-v"', line)

    with pytest.raises(GoldError, match="field 'introducedIn': the edge takes 1 target"):
        load_gold_set(write_gold(tmp_path, text), FeebasJob(), prepare_feebas().slice_)


@pytest.mark.parametrize(
    "line", ['validIn = ["generation-v"]', 'target = "self"\noptional = ["target"]']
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


FIRE = [("Type", "fire", {"role": "move"})]
ATTACK = ("Stat", "attack")
POWER_RECORD = {
    "powerMultiplier": 1.5,
    "hpBelowThreshold": 0.33,
    "trigger": "on_attack",
    "requires": FIRE,
    "validIn": [("Generation", "generation-iii"), ("Generation", "generation-iv")],
}
ATTACK_RECORD = {
    "statMultiplier": 1.5,
    "affectsStat": [ATTACK],
    "hpBelowThreshold": 0.3333,
    "trigger": "on_attack",
    "requires": FIRE,
    "validIn": [("Generation", "generation-v")],
}
STRAY_RECORD = {"damageMultiplier": 1.5, "trigger": "on_attack", "requires": FIRE}
BOTH_STATS = [ATTACK, ("Stat", "special-attack")]
FULL_RECORD = {**ATTACK_RECORD, "affectsStat": BOTH_STATS}


def score_blaze(
    folder: Path,
    slice_: SchemaSlice,
    records: list[dict[str, object]],
    state: ExtractionState = ExtractionState.EXTRACTED,
) -> GoldScore:
    items = AbilityJob().load_items()
    store_answer(folder, items[0], build_effect_batch(records), state)
    return score_gold(load(folder, BLAZE_GOLD, slice_), items, folder)


def list_numbers(score: GoldScore) -> list[tuple[int, int]]:
    ratios = (score.precision, score.recall, score.coverage, score.scope)
    return [(ratio.count, ratio.total) for ratio in ratios]


def test_the_blaze_example_gives_its_4_numbers(tmp_path: Path, ability_slice: SchemaSlice) -> None:
    score = score_blaze(tmp_path, ability_slice, [POWER_RECORD, ATTACK_RECORD, STRAY_RECORD])

    assert list_numbers(score) == [(1, 3), (1, 2), (9, 10), (1, 1)]
    assert score.waiting == ("technician",)


@pytest.mark.parametrize(("records", "extra"), [([], 0), ([STRAY_RECORD], 1)])
def test_an_owner_with_no_gold_record_only_adds_extras(
    tmp_path: Path, ability_slice: SchemaSlice, records: list[dict[str, object]], extra: int
) -> None:
    items = AbilityJob().load_items()
    store_answer(tmp_path, items[1], build_effect_batch(records))

    score = score_gold(load(tmp_path, BLAZE_GOLD, ability_slice), items, tmp_path)

    assert list_numbers(score) == [(0, extra), (0, 0), (0, 0), (0, 0)]
    assert score.precision.value == (0 if extra else None)


@pytest.mark.parametrize(
    ("field", "expected", "drafted", "is_right"),
    [
        ("hpBelowThreshold", "0.3333", 0.33, True),
        ("hpBelowThreshold", "0.0625", 0.06, False),
        ("statStages", "30", 33, False),
        ("isOverworld", "true", True, True),
        ("isOverworld", "true", False, False),
    ],
)
def test_numbers_are_compared_by_their_kind(
    tmp_path: Path,
    ability_slice: SchemaSlice,
    field: str,
    expected: str,
    drafted: object,
    is_right: bool,
) -> None:
    text = (
        HEADER + '[[owner]]\nid = "blaze"\n[[owner.record]]\nclass = "AbilityEffect"\n'
        f'trigger = "passive"\n{field} = {expected}\n'
    )
    items = (build_ability_item("blaze"),)
    store_answer(tmp_path, items[0], build_effect_batch([{"trigger": "passive", field: drafted}]))

    score = score_gold(load(tmp_path, text, ability_slice), items, tmp_path)

    assert score.precision.count == int(is_right)


@pytest.mark.parametrize(
    ("change", "is_right"), [({}, True), ({"target": "self"}, True), ({"target": "foe"}, False)]
)
def test_an_optional_field_is_right_when_absent_or_equal(
    tmp_path: Path, ability_slice: SchemaSlice, change: dict[str, object], is_right: bool
) -> None:
    score = score_blaze(tmp_path, ability_slice, [{**FULL_RECORD, **change}])

    assert score.precision.count == int(is_right)
    assert score.coverage.count == 6


def test_records_with_equal_facts_pair_by_scope(tmp_path: Path, ability_slice: SchemaSlice) -> None:
    text = (
        HEADER
        + '[[owner]]\nid = "blaze"\n'
        + "".join(
            '[[owner.record]]\nclass = "AbilityEffect"\ntrigger = "passive"\n'
            f'validIn = ["generation-{number}"]\n'
            for number in ("iii", "v")
        )
    )
    items = (build_ability_item("blaze"),)
    drafted = [
        {"trigger": "passive", "validIn": [("Generation", f"generation-{number}")]}
        for number in ("v", "iv")
    ]
    store_answer(tmp_path, items[0], build_effect_batch(drafted))

    score = score_gold(load(tmp_path, text, ability_slice), items, tmp_path)

    assert list_numbers(score) == [(2, 2), (2, 2), (2, 2), (1, 2)]


def test_edges_from_other_nodes_are_ignored(tmp_path: Path, ability_slice: SchemaSlice) -> None:
    batch = build_effect_batch([POWER_RECORD])
    stub = batch.stub_nodes[0].node_ref
    incoming = tuple(
        EdgeRecord(
            property_iri=PKMN + name,
            start=stub,
            end=NodeRef(class_iri=batch.owner_nodes[0].class_iri, id=batch.owner_nodes[0].id),
        )
        for name in ("hasEffect", "evolvesTo")
    )
    items = AbilityJob().load_items()
    store_answer(tmp_path, items[0], batch.model_copy(update={"edges": batch.edges + incoming}))

    score = score_gold(load(tmp_path, BLAZE_GOLD, ability_slice), items, tmp_path)

    assert score.precision.value == 1


@pytest.mark.parametrize(
    "state",
    [
        ExtractionState.FAILED,
        ExtractionState.REJECTED,
        ExtractionState.GAP,
        ExtractionState.STAYS_IN_TEXT,
    ],
)
def test_an_unplanned_state_gives_no_record(
    tmp_path: Path, ability_slice: SchemaSlice, state: ExtractionState
) -> None:
    score = score_blaze(tmp_path, ability_slice, [POWER_RECORD], state)

    assert list_numbers(score)[:2] == [(0, 0), (0, 2)]
    assert score.owners[0].states == (("blaze:effect:1", state),)


def test_a_changed_input_waits_and_an_owner_with_no_input_is_listed(
    tmp_path: Path, ability_slice: SchemaSlice
) -> None:
    store_answer(tmp_path, build_ability_item("blaze"), build_effect_batch([POWER_RECORD]))
    changed: tuple[InputItem, ...] = (build_ability_item("blaze", "new text"),)

    score = score_gold(load(tmp_path, BLAZE_GOLD, ability_slice), changed, tmp_path)

    assert score.owners == ()
    assert score.waiting == ("blaze",)
    assert score.without_input == ("technician",)


@pytest.mark.parametrize(
    ("role", "condition", "is_right"),
    [("hold", "other words", True), ("use", "while holding it", False)],
)
def test_free_text_counts_by_presence_and_edge_properties_by_value(
    tmp_path: Path, role: str, condition: str, is_right: bool
) -> None:
    record = {
        "evoTrigger": "trade",
        "condition": condition,
        "fromSpecies": [("PokemonSpecies", "feebas")],
        "toSpecies": [("PokemonSpecies", "milotic")],
        "requires": [("Item", "prism-scale", {"role": role})],
        "introducedIn": [("Generation", "generation-v")],
    }
    items = build_items()
    for item in items:
        store_answer(tmp_path, item, build_effect_batch([record], PKMN + "Evolution"))
    gold = load_gold_set(write_gold(tmp_path, FEEBAS_GOLD), FeebasJob(), prepare_feebas().slice_)
    assert gold is not None

    score = score_gold(gold, items, tmp_path)

    assert list_numbers(score)[0] == (int(is_right), 1)


ALTERNATIVE_GOLD = (
    HEADER
    + """
[[owner]]
id = "blaze"

[[owner.record]]
class = "AbilityEffect"
statMultiplier = 1.5
trigger = "on_attack"
requires = [{ id = "fire", role = "move" }]

[[owner.record.alternative]]
trigger = "passive"
requires = []
"""
)


@pytest.mark.parametrize(
    ("drafted", "is_right"),
    [
        ({"trigger": "on_attack", "requires": FIRE}, True),
        ({"trigger": "passive"}, True),
        ({"trigger": "passive", "requires": FIRE}, False),
        ({"trigger": "on_attack"}, False),
    ],
)
def test_a_record_is_right_when_it_matches_1_form(
    tmp_path: Path, ability_slice: SchemaSlice, drafted: dict[str, object], is_right: bool
) -> None:
    items = (build_ability_item("blaze"),)
    store_answer(tmp_path, items[0], build_effect_batch([{"statMultiplier": 1.5, **drafted}]))

    score = score_gold(load(tmp_path, ALTERNATIVE_GOLD, ability_slice), items, tmp_path)

    assert score.precision.count == int(is_right)
    assert score.recall.total == 1
    assert score.owners[0].missing == ()


@pytest.mark.parametrize(
    "line", ['alternative = "passive"', 'alternative = [{ class = "AbilityEffect" }]']
)
def test_a_wrong_alternative_is_named(
    tmp_path: Path, ability_slice: SchemaSlice, line: str
) -> None:
    with pytest.raises(GoldError, match="record 2, field 'alternative'"):
        load(tmp_path, RECORD_HEAD + 'trigger = "passive"\n' + line, ability_slice)


@pytest.mark.parametrize(
    ("unmodelled", "is_found"), [([{"quote": "q", "missing": "m"}], True), ([], False)]
)
def test_an_expected_unmodelled_fact_changes_no_other_number(
    tmp_path: Path, ability_slice: SchemaSlice, unmodelled: list[dict[str, str]], is_found: bool
) -> None:
    item = build_ability_item("blaze")
    batch = build_effect_batch([{"powerMultiplier": 1.5, "trigger": "on_attack"}])
    draft = {"unmodelled": unmodelled, "proposals": []}
    store_answer(tmp_path, item, batch, draft=draft)
    marked = BLAZE_GOLD.replace('id = "blaze"\n', 'id = "blaze"\nhas_unmodelled = true\n')

    plain, asked = (
        score_gold(load(tmp_path, text, ability_slice), (item,), tmp_path)
        for text in (BLAZE_GOLD, marked)
    )

    assert plain.unmodelled.total == 0
    assert plain.owners[0].is_unmodelled_found is None
    assert asked.unmodelled == Ratio(int(is_found), 1)
    assert asked.owners[0].is_unmodelled_found is is_found
    assert (asked.precision, asked.recall, asked.coverage, asked.scope) == (
        plain.precision,
        plain.recall,
        plain.coverage,
        plain.scope,
    )
