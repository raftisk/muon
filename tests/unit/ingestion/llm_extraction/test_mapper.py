import copy
import json
from dataclasses import replace
from typing import Any

import pytest
from pydantic import BaseModel

from muon.config import DEFAULT_ONTOLOGY_DIR, DEFAULT_UNIVERSES_DIR
from muon.ingestion.batch import NodeRecord, NodeRef
from muon.ingestion.llm_extraction.configured import ConfiguredJob
from muon.ingestion.llm_extraction.job import (
    ClassSlice,
    EdgeSlice,
    InputItem,
    MapNote,
    MappedDraft,
    MappedRecord,
    ResolvedRecord,
    SliceSpec,
    SubjectFact,
    VersionTerms,
)
from muon.ingestion.llm_extraction.mapper import (
    EXTRACTED_BY,
    KEPT_ONCE_CAUSE,
    MAX_DESCRIPTION_LENGTH,
    DroppedRecordError,
    ExtractionState,
    MapTools,
    RecordMapper,
    decide_state,
    format_extracted_by,
    map_draft,
)
from muon.ingestion.llm_extraction.run import PreparedJob, prepare_job
from muon.ingestion.llm_extraction.slice import load_slice_sources
from muon.ingestion.policy import WritePolicy
from muon.plugins import read_manifest
from tests.unit.ingestion.llm_extraction.feebas_job import (
    BERRY,
    FROM_SPECIES,
    INTRODUCED_IN,
    ITEM,
    PKMN,
    REQUIRES,
    SPECIES,
    TO_SPECIES,
    FeebasJob,
    build_stub,
    build_text_item,
)
from tests.unit.ingestion.llm_extraction.run_fakes import prepare_feebas
from tests.unit.ingestion.llm_extraction.test_draft import WORKED_EXAMPLE

STAMP = format_extracted_by("feebas-evolution", "v1", "test-model")


@pytest.fixture(scope="module")
def prepared() -> PreparedJob:
    return prepare_feebas()


@pytest.fixture(scope="module")
def draft_model(prepared: PreparedJob) -> type[BaseModel]:
    return prepared.draft_model


def run_mapper(
    draft_model: type[BaseModel],
    prepared: PreparedJob,
    answer: dict[str, Any],
    job: FeebasJob | None = None,
    item: InputItem | None = None,
) -> MappedDraft:
    draft = draft_model.model_validate_json(json.dumps(answer))
    job = job or FeebasJob()
    tools = MapTools(prepared.slice_, job, prepared.checker, STAMP, prepared.versions)
    return map_draft(draft, item or job.items[0], tools)


def build_two_methods(second_item: str) -> dict[str, Any]:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    second = copy.deepcopy(answer["Evolution"][0])
    second["introducedIn"] = "generation-vi"
    second["requires"] = [{"target": {"name": second_item}, "role": "hold"}]
    answer["Evolution"].append(second)
    return answer


def test_the_worked_example_maps_to_1_record(
    draft_model: type[BaseModel], prepared: PreparedJob
) -> None:
    mapped = run_mapper(draft_model, prepared, WORKED_EXAMPLE)

    (record,) = mapped.records
    assert record.node.id == "feebas:milotic:gen5"
    assert record.node.properties == {
        PKMN + "evoTrigger": "trade",
        EXTRACTED_BY: "feebas-evolution:v1:test-model",
    }
    ends = {edge.property_iri: edge.end for edge in record.edges}
    assert ends[FROM_SPECIES] == NodeRef(class_iri=SPECIES, id="feebas")
    assert ends[TO_SPECIES] == NodeRef(class_iri=SPECIES, id="milotic")
    assert ends[REQUIRES] == NodeRef(class_iri=ITEM, id="prism-scale")
    assert ends[INTRODUCED_IN] == NodeRef(class_iri=PKMN + "Generation", id="generation-v")
    requires = next(edge for edge in record.edges if edge.property_iri == REQUIRES)
    assert requires.properties == {"role": "hold"}
    assert {stub.id for stub in mapped.stubs} == {
        "feebas",
        "milotic",
        "prism-scale",
        "generation-v",
    }
    assert all(not stub.properties for stub in mapped.stubs)
    assert decide_state(mapped, 1) is ExtractionState.PARTIAL


def test_an_abox_id_resolves_in_a_mixed_range(
    draft_model: type[BaseModel], prepared: PreparedJob
) -> None:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"][0]["requires"] = [{"target": "water", "role": "partyType"}]

    mapped = run_mapper(draft_model, prepared, answer)

    assert NodeRef(class_iri=PKMN + "Type", id="water") in {
        edge.end for edge in mapped.records[0].edges
    }


def test_an_unknown_name_drops_that_record_only(
    draft_model: type[BaseModel], prepared: PreparedJob
) -> None:
    mapped = run_mapper(draft_model, prepared, build_two_methods("Moon Pearl"))

    assert [record.node.id for record in mapped.records] == ["feebas:milotic:gen5"]
    assert mapped.notes == (
        MapNote(class_name="Evolution", field="requires", value="Moon Pearl", cause="unknown"),
    )
    assert "moon-pearl" not in {stub.id for stub in mapped.stubs}


def test_an_ambiguous_name_drops_the_record_and_lists_both(
    draft_model: type[BaseModel], prepared: PreparedJob
) -> None:
    job = FeebasJob()
    job.reference_index.nodes += (build_stub(BERRY, "Prism Scale"),)

    mapped = run_mapper(draft_model, prepared, WORKED_EXAMPLE, job)

    assert mapped.records == ()
    assert mapped.stubs == ()
    assert "Item prism-scale" in mapped.notes[0].cause
    assert "Berry prism-scale" in mapped.notes[0].cause
    assert decide_state(mapped, 0) is ExtractionState.GAP


def test_an_invalid_id_drops_the_record(
    draft_model: type[BaseModel], prepared: PreparedJob
) -> None:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"][0]["fromSpecies"] = None

    mapped = run_mapper(draft_model, prepared, answer)

    assert mapped.records == ()
    assert mapped.notes[0].field == "id"


def test_a_second_record_with_the_same_id_is_dropped(
    draft_model: type[BaseModel], prepared: PreparedJob
) -> None:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"] *= 2

    mapped = run_mapper(draft_model, prepared, answer)

    assert len(mapped.records) == 1
    assert mapped.notes[0].value == "feebas:milotic:gen5"


@pytest.mark.parametrize(
    ("records", "proposals", "state"),
    [
        (True, 0, ExtractionState.EXTRACTED),
        (True, 1, ExtractionState.PARTIAL),
        (False, 1, ExtractionState.GAP),
        (False, 0, ExtractionState.STAYS_IN_TEXT),
    ],
)
def test_the_state_follows_what_was_mapped(
    draft_model: type[BaseModel],
    prepared: PreparedJob,
    records: bool,
    proposals: int,
    state: ExtractionState,
) -> None:
    answer = WORKED_EXAMPLE if records else {**WORKED_EXAMPLE, "Evolution": []}
    mapped = run_mapper(draft_model, prepared, answer)

    assert decide_state(mapped, proposals) is state


@pytest.mark.parametrize(
    ("records", "state"), [(True, ExtractionState.PARTIAL), (False, ExtractionState.GAP)]
)
def test_a_dropped_record_counts_as_a_gap(
    draft_model: type[BaseModel],
    prepared: PreparedJob,
    records: bool,
    state: ExtractionState,
) -> None:
    answer = build_two_methods("Moon Pearl")
    if not records:
        del answer["Evolution"][0]

    mapped = run_mapper(draft_model, prepared, answer)

    assert len(mapped.notes) == 1
    assert decide_state(mapped, 0) is state


DEBUT = SubjectFact(
    property_iri=INTRODUCED_IN,
    target=NodeRecord(class_iri=PKMN + "Generation", id="generation-iii", name="Generation III"),
)


def build_debut_item() -> InputItem:
    return FeebasJob().items[0].model_copy(update={"inherited": (DEBUT,)})


def test_a_null_field_and_its_inherited_value_give_1_record(
    draft_model: type[BaseModel], prepared: PreparedJob
) -> None:
    left_null, explicit = copy.deepcopy(WORKED_EXAMPLE), copy.deepcopy(WORKED_EXAMPLE)
    left_null["Evolution"][0]["introducedIn"] = None
    explicit["Evolution"][0]["introducedIn"] = "generation-iii"

    first, second = (
        run_mapper(draft_model, prepared, answer, item=build_debut_item())
        for answer in (left_null, explicit)
    )

    assert first == second
    (record,) = first.records
    assert record.node.id == "feebas:milotic"
    assert "generation-iii" in {stub.id for stub in first.stubs}


def test_a_drafted_value_wins_over_the_inherited_one(
    draft_model: type[BaseModel], prepared: PreparedJob
) -> None:
    mapped = run_mapper(draft_model, prepared, WORKED_EXAMPLE, item=build_debut_item())

    ends = [edge.end.id for edge in mapped.records[0].edges if edge.property_iri == INTRODUCED_IN]
    assert ends == ["generation-v"]
    assert "generation-iii" not in {stub.id for stub in mapped.stubs}


def test_a_record_that_breaks_a_shape_is_dropped_and_the_next_is_kept(
    draft_model: type[BaseModel], prepared: PreparedJob
) -> None:
    answer = build_two_methods("Prism Scale")
    answer["Evolution"][0]["lastValidIn"] = "generation-iii"

    mapped = run_mapper(draft_model, prepared, answer)

    assert [record.node.id for record in mapped.records] == ["feebas:milotic:gen6"]
    (note,) = mapped.notes
    assert (note.field, note.value) == ("G3", "feebas:milotic:gen5")
    assert "before it starts" in note.cause


@pytest.mark.parametrize(
    ("target", "class_name"), [({"name": "Psychic"}, "Move"), ({"abox_id": "psychic"}, "Type")]
)
def test_a_name_and_a_choice_of_the_same_word_give_their_own_node(
    draft_model: type[BaseModel], prepared: PreparedJob, target: dict[str, str], class_name: str
) -> None:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"][0]["requires"] = [{"target": target, "role": "move"}]
    draft = draft_model.model_validate_json(json.dumps(answer))
    job = FeebasJob()
    job.reference_index.nodes += (build_stub(PKMN + "Move", "Psychic"),)
    mapper = RecordMapper(
        job.items[0], MapTools(prepared.slice_, job, prepared.checker, STAMP, prepared.versions)
    )

    record, _ = mapper.resolve_record(prepared.slice_.classes[0], draft.Evolution[0])

    ends = [link.target for link in record.links if link.property_iri == REQUIRES]
    assert ends == [NodeRef(class_iri=PKMN + class_name, id="psychic")]


def allow_skipping(prepared: PreparedJob) -> PreparedJob:
    """Return the job with `requires` as an edge whose unknown targets are left out."""
    (class_term,) = prepared.slice_.classes
    edges = tuple(replace(edge, can_skip_unknown=edge.iri == REQUIRES) for edge in class_term.edges)
    slice_ = replace(prepared.slice_, classes=(replace(class_term, edges=edges),))
    return replace(prepared, slice_=slice_)


@pytest.mark.parametrize(
    ("name", "cause"),
    [
        ("Moon Pearl", "unknown, link left out"),
        ("Prism Scale", "the name matches 2 nodes: "),
    ],
)
def test_a_target_with_no_single_node_leaves_its_link_out(
    draft_model: type[BaseModel], prepared: PreparedJob, name: str, cause: str
) -> None:
    job = FeebasJob()
    if name == "Prism Scale":
        job.reference_index.nodes += (build_stub(BERRY, name),)
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"][0]["requires"] = [{"target": {"name": name}, "role": "hold"}]

    mapped = run_mapper(draft_model, allow_skipping(prepared), answer, job)

    (record,) = mapped.records
    assert REQUIRES not in {edge.property_iri for edge in record.edges}
    (note,) = mapped.notes
    assert (note.field, note.value) == ("requires", name)
    assert note.cause.startswith(cause)
    assert note.cause.endswith(", link left out")
    assert decide_state(mapped, 0) is ExtractionState.PARTIAL


def set_names(*names: str) -> dict[str, Any]:
    answer = build_two_methods("Prism Scale")
    for record, name in zip(answer["Evolution"], names, strict=True):
        record["description"] = name
    return answer


def test_a_node_is_named_by_the_subject_and_the_name_of_the_record(
    draft_model: type[BaseModel], prepared: PreparedJob
) -> None:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"][0]["description"] = "  evolves\n when   traded "

    (record,) = run_mapper(draft_model, prepared, answer).records

    assert record.node.name == "Feebas: evolves when traded"


def test_another_name_keeps_the_id(draft_model: type[BaseModel], prepared: PreparedJob) -> None:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"][0]["description"] = "another name"

    first, second = (
        run_mapper(draft_model, prepared, each).records[0] for each in (WORKED_EXAMPLE, answer)
    )

    assert first.node.id == second.node.id
    assert first.node.name != second.node.name


@pytest.mark.parametrize(
    ("name", "cause"),
    [
        ("  ", "the record has no description"),
        ("x" * (MAX_DESCRIPTION_LENGTH + 1), "the description has 121 characters"),
    ],
    ids=["empty", "too-long"],
)
def test_an_unusable_name_keeps_the_record_under_its_id(
    draft_model: type[BaseModel], prepared: PreparedJob, name: str, cause: str
) -> None:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"][0]["description"] = name

    mapped = run_mapper(draft_model, prepared, answer)

    (record,) = mapped.records
    assert record.node.name == f"Feebas: {record.node.id}"
    (note,) = mapped.notes
    assert note.field == "description"
    assert note.cause.startswith(cause)


def test_equal_names_get_the_hash_part_of_their_id(
    draft_model: type[BaseModel], prepared: PreparedJob
) -> None:
    mapped = run_mapper(draft_model, prepared, set_names("same", "same"))

    assert [record.node.name for record in mapped.records] == [
        "Feebas: same (milotic:gen5)",
        "Feebas: same (milotic:gen6)",
    ]


def test_different_names_stay(draft_model: type[BaseModel], prepared: PreparedJob) -> None:
    mapped = run_mapper(draft_model, prepared, set_names("first", "second"))

    assert [record.node.name for record in mapped.records] == ["Feebas: first", "Feebas: second"]


@pytest.mark.parametrize("can_skip", [True, False])
def test_an_identical_link_is_kept_once(
    draft_model: type[BaseModel], prepared: PreparedJob, can_skip: bool
) -> None:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"][0]["requires"] *= 3

    mapped = run_mapper(draft_model, allow_skipping(prepared) if can_skip else prepared, answer)

    (record,) = mapped.records
    assert [edge.end.id for edge in record.edges if edge.property_iri == REQUIRES] == [
        "prism-scale"
    ]
    (note,) = mapped.notes
    assert (note.field, note.value, note.cause) == ("requires", "prism-scale", KEPT_ONCE_CAUSE)


@pytest.mark.parametrize("can_skip", [True, False])
def test_a_target_listed_twice_with_different_values(
    draft_model: type[BaseModel], prepared: PreparedJob, can_skip: bool
) -> None:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"][0]["requires"] = [
        {"target": {"name": "Prism Scale"}, "role": role} for role in ("hold", "self", "foe")
    ]

    mapped = run_mapper(draft_model, allow_skipping(prepared) if can_skip else prepared, answer)

    roles = [
        edge.properties["role"]
        for record in mapped.records
        for edge in record.edges
        if edge.property_iri == REQUIRES
    ]
    assert roles == (["hold"] if can_skip else [])
    causes = [note.cause for note in mapped.notes]
    if can_skip:
        assert causes == ["the record lists this target twice, link left out"] * 2
    else:
        assert causes == ["the record lists this target twice"]


ABILITY_EFFECT = PKMN + "AbilityEffect"
VALID_IN = PKMN + "validIn"
IN_VERSION_GROUP = PKMN + "inVersionGroup"
EFFECT_VALUES = ("powerMultiplier", "hpChange", "condition")
EFFECT_EDGES = (VALID_IN, IN_VERSION_GROUP)
BLAZE = NodeRef(class_iri=PKMN + "Ability", id="blaze")


class EffectJob(FeebasJob):
    """A job with decimal and version fields, which the evolution class lacks."""

    name = "ability-effect"
    versions = VersionTerms(field=VALID_IN, since=INTRODUCED_IN)
    slice_spec = SliceSpec(
        classes=(
            ClassSlice(
                class_iri=ABILITY_EFFECT,
                datatype_properties=tuple(PKMN + name for name in EFFECT_VALUES),
                edges=tuple(EdgeSlice(property_iri=iri) for iri in EFFECT_EDGES),
            ),
        )
    )
    policy = WritePolicy(
        job="ability-effect",
        owned_classes=frozenset({ABILITY_EFFECT}),
        owner_properties=frozenset({*(PKMN + name for name in EFFECT_VALUES), EXTRACTED_BY}),
        required_owner_properties=frozenset({EXTRACTED_BY}),
        edge_properties=frozenset(EFFECT_EDGES),
    )
    build_id = ConfiguredJob.build_id


def prepare_effects() -> PreparedJob:
    manifest = read_manifest(DEFAULT_UNIVERSES_DIR / "pkmn")
    sources = load_slice_sources(DEFAULT_ONTOLOGY_DIR, "pkmn")
    return prepare_job(EffectJob(), sources, manifest)


@pytest.fixture(scope="module")
def effects() -> PreparedJob:
    return prepare_effects()


def build_effect(**values: object) -> dict[str, Any]:
    return {
        "quote": "q",
        "powerMultiplier": "1.5",
        "hpChange": None,
        "validIn": [],
        "inVersionGroup": [],
        "condition": None,
        "description": "boosts",
        **values,
    }


def build_blaze_item(debut: str | None = "generation-iii") -> InputItem:
    item = build_text_item("blaze", BLAZE, "t")
    if debut is None:
        return item
    generation = NodeRecord(class_iri=PKMN + "Generation", id=debut, name=debut)
    fact = SubjectFact(property_iri=INTRODUCED_IN, target=generation)
    return item.model_copy(update={"inherited": (fact,)})


def map_effects(
    effects: PreparedJob, *records: dict[str, Any], item: InputItem | None = None
) -> MappedDraft:
    answer = {"AbilityEffect": list(records), "unmodelled": [], "proposals": []}
    return run_mapper(effects.draft_model, effects, answer, EffectJob(), item or build_blaze_item())


def list_ends(record: MappedRecord, property_iri: str) -> list[str]:
    ends = [edge.end.id for edge in record.edges if edge.property_iri == property_iri]
    return [end.removeprefix("generation-") for end in ends]


def test_a_record_with_no_generation_takes_every_one_since_the_debut(
    effects: PreparedJob,
) -> None:
    mapped = map_effects(effects, build_effect())

    (record,) = mapped.records
    assert mapped.notes == ()
    assert list_ends(record, VALID_IN) == ["iii", "iv", "v", "vi", "vii", "viii", "ix"]
    assert "generation-ix" in {stub.id for stub in mapped.stubs}


def test_a_gap_stays_in_1_record(effects: PreparedJob) -> None:
    generations = ["generation-iii", *(f"generation-{n}" for n in ("v", "vi", "vii"))]

    (record,) = map_effects(effects, build_effect(validIn=generations)).records

    assert list_ends(record, VALID_IN) == ["iii", "v", "vi", "vii"]


def test_2_records_of_1_fact_are_joined(effects: PreparedJob) -> None:
    mapped = map_effects(
        effects,
        build_effect(validIn=["generation-v"], description="later", quote="later"),
        build_effect(validIn=["generation-iii"], description="first", quote="first"),
    )

    (record,) = mapped.records
    assert list_ends(record, VALID_IN) == ["iii", "v"]
    assert (record.node.name, record.quote) == ("Blaze: first", "first")


def test_records_that_differ_in_condition_stay(effects: PreparedJob) -> None:
    mapped = map_effects(
        effects,
        build_effect(validIn=["generation-iii"], condition="At dawn."),
        build_effect(
            validIn=["generation-v", "generation-vi", "generation-vii"], condition="At noon."
        ),
    )

    assert [record.node.name for record in mapped.records] == [
        "Blaze: boosts (Generation III)",
        "Blaze: boosts (Generation V to Generation VII)",
    ]


def test_records_with_1_name_and_1_set_of_versions_get_the_hash_too(
    effects: PreparedJob,
) -> None:
    mapped = map_effects(
        effects, build_effect(condition="At dawn."), build_effect(condition="At noon.")
    )

    first, second = (record.node for record in mapped.records)
    assert first.name != second.name
    for node in (first, second):
        assert node.name.endswith(f"({node.id.partition(':')[2]})")
        assert "(Generation III to Generation IX)" in node.name


def test_a_game_with_no_generation_takes_the_generation_of_the_game(
    effects: PreparedJob,
) -> None:
    record = build_effect(inVersionGroup=["heartgold-soulsilver"])

    mapped = map_effects(effects, record)

    assert mapped.notes == ()
    assert list_ends(mapped.records[0], VALID_IN) == ["iv"]
    assert list_ends(mapped.records[0], IN_VERSION_GROUP) == ["heartgold-soulsilver"]


@pytest.mark.parametrize(
    "values",
    [
        {"validIn": []},
        {"validIn": ["generation-v"], "inVersionGroup": ["heartgold-soulsilver"]},
    ],
    ids=["no-debut", "another-generation"],
)
def test_wrong_generations_drop_the_record(effects: PreparedJob, values: dict[str, Any]) -> None:
    mapped = map_effects(effects, build_effect(**values), item=build_blaze_item(None))

    assert mapped.records == ()
    assert {note.field for note in mapped.notes} == {"G5"}


def resolve_effect(**values: str) -> ResolvedRecord:
    """Return the record of 1 drafted effect, before the shapes see it."""
    job = EffectJob()
    prepared = prepare_effects()
    record = {
        "quote": "q",
        "powerMultiplier": None,
        "hpChange": None,
        "validIn": ["generation-iii"],
        "inVersionGroup": [],
        "condition": None,
        "description": "boosts",
        **values,
    }
    answer = {"AbilityEffect": [record], "unmodelled": [], "proposals": []}
    draft = prepared.draft_model.model_validate_json(json.dumps(answer))
    item = build_text_item("blaze:effect:1", NodeRef(class_iri=PKMN + "Ability", id="blaze"), "t")
    mapper = RecordMapper(
        item, MapTools(prepared.slice_, job, prepared.checker, STAMP, prepared.versions)
    )
    resolved, _ = mapper.resolve_record(prepared.slice_.classes[0], draft.AbilityEffect[0])
    return resolved


@pytest.mark.parametrize(
    ("field", "text", "value"),
    [
        ("powerMultiplier", "1.3", 1.3),
        ("hpChange", "1/16", 0.0625),
        ("hpChange", "\u22121/8", -0.125),
        ("hpChange", "30%", 0.3),
        ("hpChange", "1/3", 0.3333),
    ],
)
def test_a_written_number_becomes_a_decimal(field: str, text: str, value: float) -> None:
    assert resolve_effect(**{field: text}).properties[PKMN + field] == value


@pytest.mark.parametrize("text", ["half", "1/0", "1/2 or 1/4"])
def test_a_value_that_is_no_number_drops_the_record(text: str) -> None:
    with pytest.raises(DroppedRecordError) as caught:
        resolve_effect(hpChange=text)

    (note,) = caught.value.notes
    assert (note.field, note.value) == ("hpChange", text)
