from collections.abc import Mapping
from dataclasses import replace

import pytest
from rdflib import Graph, URIRef
from rdflib.namespace import SKOS

from muon.config import DEFAULT_ONTOLOGY_DIR, DEFAULT_UNIVERSES_DIR
from muon.ingestion.llm_extraction.job import (
    ClassSlice,
    EdgeSlice,
    JobError,
    SliceSpec,
    check_job,
)
from muon.ingestion.llm_extraction.slice import (
    ClassTerm,
    EdgeTerm,
    PropertyTerm,
    SliceError,
    SliceSources,
    TargetKind,
    build_slice,
    load_slice_sources,
    read_class_shapes,
    render_slice_text,
)
from muon.plugins import read_extraction_notes, read_manifest
from tests.unit.ingestion.llm_extraction.feebas_job import (
    FROM_SPECIES,
    INTRODUCED_IN,
    PKMN,
    REQUIRES,
    ROLE,
    FeebasJob,
)
from tests.unit.ingestion.llm_extraction.gold_fakes import ABILITY_EFFECT, ABILITY_SLICE_SPEC
from tests.unit.ingestion.llm_extraction.link_specs import ABILITY_LINK_SPEC

ROLE_COUNT = 16
GENERATION_COUNT = 9
TIME_OF_DAY = PKMN + "timeOfDay"
NO_WEATHER_SHAPE = """
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix pkmn: <https://w3id.org/muon/pkmn#> .
[] a sh:NodeShape ;
    sh:targetClass pkmn:AbilityEffect ;
    sh:property [ sh:path pkmn:setsField ; sh:not [ sh:class pkmn:Weather ] ] .
"""


@pytest.fixture(scope="module")
def sources() -> SliceSources:
    return load_slice_sources(DEFAULT_ONTOLOGY_DIR, "pkmn")


def read_class_term(sources: SliceSources) -> ClassTerm:
    return build_slice(FeebasJob.slice_spec, sources).classes[0]


def read_effect_term(sources: SliceSources, name: str) -> PropertyTerm | EdgeTerm:
    class_term = build_slice(ABILITY_SLICE_SPEC, sources).classes[0]
    return next(term for term in (*class_term.properties, *class_term.edges) if term.name == name)


def read_edge_term(sources: SliceSources, iri: str) -> EdgeTerm:
    return next(edge for edge in read_class_term(sources).edges if edge.iri == iri)


def list_choices(edge: EdgeTerm) -> tuple[str, ...]:
    return tuple(choice.text for choice in edge.targets.choices)


def test_the_feebas_job_passes_the_check(sources: SliceSources) -> None:
    check_job(FeebasJob(), sources.model)


@pytest.mark.parametrize(
    ("field", "term"),
    [
        ("owned_classes", "Evolution"),
        ("owner_properties", "condition"),
        ("edge_properties", "requires"),
    ],
)
def test_a_slice_term_outside_the_policy_is_named(
    sources: SliceSources, field: str, term: str
) -> None:
    job = FeebasJob()
    allowed = getattr(job.policy, field) - {PKMN + term}
    job.policy = job.policy.model_copy(update={field: allowed})

    with pytest.raises(JobError, match=term) as error:
        check_job(job, sources.model)

    assert job.name in str(error.value)


def test_an_undeclared_edge_property_is_named(sources: SliceSources) -> None:
    job = FeebasJob()
    edge = EdgeSlice(property_iri=REQUIRES, edge_properties=(PKMN + "nope",))
    job.slice_spec = SliceSpec(classes=(ClassSlice(class_iri=PKMN + "Evolution", edges=(edge,)),))

    with pytest.raises(JobError, match="nope"):
        check_job(job, sources.model)


def read_notes() -> Mapping[str, str]:
    folder = DEFAULT_UNIVERSES_DIR / "pkmn"
    notes = read_extraction_notes(folder, read_manifest(folder))
    return {PKMN + name: note for name, note in notes.notes.items()}


def test_a_property_shows_its_extraction_note_or_else_its_definition(
    sources: SliceSources,
) -> None:
    notes = read_notes()
    spec = ABILITY_SLICE_SPEC.model_copy(update={"notes": notes})
    terms = {term.name: term for term in build_slice(spec, sources).classes[0].properties}

    plain = URIRef(terms["statStages"].iri)
    assert terms["probability"].note == notes[PKMN + "probability"]
    assert terms["statStages"].note == str(sources.tbox.value(plain, SKOS.definition))


def test_a_class_shows_its_definition_then_its_extraction_note(sources: SliceSources) -> None:
    notes = read_notes()
    spec = ABILITY_SLICE_SPEC.model_copy(update={"notes": notes})

    note = build_slice(spec, sources).classes[0].note

    definition = sources.tbox.value(URIRef(ABILITY_EFFECT), SKOS.definition)
    assert note == f"{definition}\n{notes[ABILITY_EFFECT]}"


def test_the_notes_of_a_class_go_before_the_shared_ones(sources: SliceSources) -> None:
    notes = read_notes()
    (class_slice,) = ABILITY_LINK_SPEC.classes
    own_notes = {ROLE: "Whose it is.", ABILITY_EFFECT: "What a record is."}
    spec = SliceSpec(classes=(class_slice.model_copy(update={"notes": own_notes}),), notes=notes)

    (class_term,) = build_slice(spec, sources).classes

    definition = sources.tbox.value(URIRef(ABILITY_EFFECT), SKOS.definition)
    assert class_term.note == f"{definition}\nWhat a record is."
    for edge in class_term.edges:
        assert edge.note == notes[PKMN + edge.name]
        assert edge.edge_properties[0].note == "Whose it is."


def test_the_edges_and_their_role_show_their_extraction_notes(sources: SliceSources) -> None:
    notes = read_notes()
    spec = ABILITY_LINK_SPEC.model_copy(update={"notes": notes})

    (class_term,) = build_slice(spec, sources).classes

    for edge in class_term.edges:
        assert edge.note == notes[PKMN + edge.name]
        assert edge.edge_properties[0].note == notes[ROLE]
    assert "Skip the details of an effect: exceptions" not in class_term.note


def test_the_values_of_a_property_come_from_the_shapes_of_its_class(
    sources: SliceSources,
) -> None:
    target = read_effect_term(sources, "target")

    assert isinstance(target, PropertyTerm)
    assert target.enum == ("all", "ally", "field", "foe", "move", "self")


def test_an_or_of_classes_limits_a_range(sources: SliceSources) -> None:
    immune_to = read_effect_term(sources, "immuneTo")

    assert isinstance(immune_to, EdgeTerm)
    assert immune_to.targets.range_classes == {
        PKMN + "Type",
        PKMN + "MoveFlag",
        PKMN + "FieldCondition",
        PKMN + "Weather",
        PKMN + "Terrain",
        PKMN + "EntryHazard",
        PKMN + "FieldEffect",
    }
    assert "burn" not in list_choices(immune_to)


def test_a_negated_class_leaves_a_range_and_its_ids(sources: SliceSources) -> None:
    shapes = Graph() + sources.shapes
    shapes.parse(data=NO_WEATHER_SHAPE, format="turtle")

    sets_field = read_effect_term(replace(sources, shapes=shapes), "setsField")

    assert isinstance(sets_field, EdgeTerm)
    assert PKMN + "Weather" not in sets_field.targets.range_classes
    assert PKMN + "Terrain" in sets_field.targets.range_classes
    assert sets_field.targets.kind is TargetKind.ABOX


@pytest.mark.parametrize(
    ("name", "is_list"), [("validIn", True), ("affectsStat", True), ("requires", True)]
)
def test_a_max_count_of_1_gives_a_single_target(
    sources: SliceSources, name: str, is_list: bool
) -> None:
    edge = read_effect_term(sources, name)

    assert isinstance(edge, EdgeTerm)
    assert edge.is_list is is_list


def test_an_edge_with_a_max_count_of_1_takes_a_single_target(sources: SliceSources) -> None:
    assert read_edge_term(sources, INTRODUCED_IN).is_list is False


def test_a_count_inside_an_or_of_the_node_shape_states_no_limit(sources: SliceSources) -> None:
    class_shapes = read_class_shapes(sources.shapes, ABILITY_EFFECT, sources.model)

    assert PKMN + "affectsStat" not in class_shapes
    assert [shape.max_count for shape in class_shapes[PKMN + "statMultiplier"]] == [1]


def test_a_term_with_no_definition_stops_the_build(sources: SliceSources) -> None:
    undefined = Graph() + sources.tbox
    undefined.remove((URIRef(TIME_OF_DAY), SKOS.definition, None))
    spec = SliceSpec(
        classes=(ClassSlice(class_iri=PKMN + "Evolution", datatype_properties=(TIME_OF_DAY,)),)
    )

    with pytest.raises(SliceError, match="timeOfDay"):
        build_slice(spec, replace(sources, tbox=undefined))


def test_the_role_enum_holds_every_role_of_the_shapes(sources: SliceSources) -> None:
    role = read_edge_term(sources, REQUIRES).edge_properties[0]

    assert role.enum is not None
    assert len(role.enum) == ROLE_COUNT
    assert role.value_type is str


def test_a_range_of_abox_leaves_gives_the_abox_ids(sources: SliceSources) -> None:
    edge = read_edge_term(sources, INTRODUCED_IN)

    assert edge.targets.kind is TargetKind.ABOX
    assert len(list_choices(edge)) == GENERATION_COUNT
    assert "generation-v" in list_choices(edge)


def test_a_range_with_no_abox_leaf_takes_a_name(sources: SliceSources) -> None:
    edge = read_edge_term(sources, FROM_SPECIES)

    assert edge.targets.kind is TargetKind.NAME
    assert list_choices(edge) == ()


def test_a_range_with_both_kinds_of_leaf_takes_either(sources: SliceSources) -> None:
    edge = read_edge_term(sources, REQUIRES)

    assert edge.targets.kind is TargetKind.MIXED
    assert "water" in list_choices(edge)
    assert PKMN + "Berry" in edge.targets.range_classes


def read_link_term(sources: SliceSources) -> EdgeTerm:
    return build_slice(ABILITY_LINK_SPEC, sources).classes[0].edges[0]


def test_the_5_roles_of_an_effect_give_3_groups(sources: SliceSources) -> None:
    groups = {group.values: group.targets for group in read_link_term(sources).groups}

    assert {values: len(targets.choices) for values, targets in groups.items()} == {
        ("move",): 41,
        ("field",): 28,
        ("ally", "foe", "self"): 56,
    }


def test_the_groups_show_no_class_outside_the_offered_roles(sources: SliceSources) -> None:
    text = render_slice_text(build_slice(ABILITY_LINK_SPEC, sources))

    assert "  - role move: a choice, or a name of: Move\n" in text
    assert "  - role field: a choice\n" in text
    assert "  - role ally, foe, self: a choice, or a name of: Ability, Item, PokemonSpecies" in text
    assert "Location" not in text
    assert "Berry" not in text


def test_a_job_that_declares_no_value_gets_every_role(sources: SliceSources) -> None:
    groups = read_edge_term(sources, REQUIRES).groups

    assert len([value for group in groups for value in group.values]) == ROLE_COUNT
    assert ("fieldItem", "hold", "use") in [group.values for group in groups]


def test_the_slice_text_holds_notes_and_types_and_no_allowed_value(sources: SliceSources) -> None:
    text = render_slice_text(build_slice(FeebasJob.slice_spec, sources))

    assert "## Evolution" in text
    assert "- minLevel (integer): " in text
    assert "- evoTrigger (choice): " in text
    assert "- introducedIn (choice): " in text
    assert "- requires (list, each a choice, or a name of: " in text
    assert "generation-v" not in text
    assert "aurora-veil" not in text


def test_the_slice_text_names_a_list_of_choices(sources: SliceSources) -> None:
    text = render_slice_text(build_slice(ABILITY_SLICE_SPEC, sources))

    assert "- immuneTo (list of choices): " in text
    assert "- powerMultiplier (number, written as in the text): " in text
    assert "- isOverworld (boolean): " in text


def test_a_choice_names_its_class_only_when_2_nodes_share_its_id(sources: SliceSources) -> None:
    blocks = read_effect_term(sources, "blocksCondition")

    assert isinstance(blocks, EdgeTerm)
    choices = list_choices(blocks)
    assert {"poison", "StatusCondition:drowsy", "VolatileCondition:drowsy"} <= set(choices)
    assert "drowsy" not in choices


def test_a_range_of_statuses_and_types_offers_both_forms_of_poison(sources: SliceSources) -> None:
    choices = list_choices(read_edge_term(sources, REQUIRES))

    assert {"StatusCondition:poison", "Type:poison"} <= set(choices)
    assert "poison" not in choices
