from dataclasses import replace

import pytest
from rdflib import Graph, URIRef
from rdflib.namespace import SKOS

from muon.config import DEFAULT_ONTOLOGY_DIR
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
    SliceError,
    SliceSources,
    TargetKind,
    build_slice,
    load_slice_sources,
    render_slice_text,
)
from tests.unit.ingestion.llm_extraction.feebas_job import (
    CONDITION,
    FROM_SPECIES,
    INTRODUCED_IN,
    PKMN,
    REQUIRES,
    FeebasJob,
)

ROLE_COUNT = 11
GENERATION_COUNT = 9
TIME_OF_DAY = PKMN + "timeOfDay"


@pytest.fixture(scope="module")
def sources() -> SliceSources:
    return load_slice_sources(DEFAULT_ONTOLOGY_DIR, "pkmn")


def read_class_term(sources: SliceSources) -> ClassTerm:
    return build_slice(FeebasJob.slice_spec, sources).classes[0]


def read_edge_term(sources: SliceSources, iri: str) -> EdgeTerm:
    return next(edge for edge in read_class_term(sources).edges if edge.iri == iri)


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


def test_each_term_has_its_definition(sources: SliceSources) -> None:
    class_term = read_class_term(sources)

    expected = str(sources.tbox.value(URIRef(CONDITION), SKOS.definition))
    condition = next(term for term in class_term.properties if term.iri == CONDITION)
    assert condition.definition == expected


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

    assert edge.target_kind is TargetKind.ABOX
    assert len(edge.abox_ids) == GENERATION_COUNT
    assert "generation-v" in edge.abox_ids


def test_a_range_with_no_abox_leaf_takes_a_name(sources: SliceSources) -> None:
    edge = read_edge_term(sources, FROM_SPECIES)

    assert edge.target_kind is TargetKind.NAME
    assert edge.abox_ids == ()


def test_a_range_with_both_kinds_of_leaf_takes_either(sources: SliceSources) -> None:
    edge = read_edge_term(sources, REQUIRES)

    assert edge.target_kind is TargetKind.MIXED
    assert "water" in edge.abox_ids
    assert PKMN + "Berry" in edge.range_classes


def test_the_slice_text_holds_terms_enums_and_rows(sources: SliceSources) -> None:
    job = FeebasJob()
    text = render_slice_text(
        build_slice(job.slice_spec, sources), job.rule_rows, job.stays_in_text_rows
    )

    assert "## Evolution" in text
    assert "- minLevel (integer):" in text
    assert "generation-v" in text
    assert "tradedFor" in text
    assert job.rule_rows in text
    assert "- F1: " in text
