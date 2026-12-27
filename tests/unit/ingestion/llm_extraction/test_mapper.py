import copy
import json
from dataclasses import replace
from typing import Any

import pytest
from pydantic import BaseModel

from muon.ingestion.batch import NodeRecord, NodeRef
from muon.ingestion.llm_extraction.job import (
    InputItem,
    MapNote,
    MappedDraft,
    SubjectFact,
    VersionRange,
)
from muon.ingestion.llm_extraction.mapper import (
    EXTRACTED_BY,
    ExtractionState,
    MapTools,
    RecordMapper,
    decide_state,
    format_extracted_by,
    map_draft,
)
from muon.ingestion.llm_extraction.run import PreparedJob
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
    tools = MapTools(prepared.slice_, job, prepared.checker, STAMP)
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


def test_equal_facts_with_touching_generations_give_1_record(
    draft_model: type[BaseModel], prepared: PreparedJob
) -> None:
    answer = build_two_methods("Prism Scale")
    first, second = answer["Evolution"]
    answer["Evolution"] = [first, {**copy.deepcopy(first), "introducedIn": second["introducedIn"]}]
    answer["Evolution"][0]["lastValidIn"] = "generation-v"
    job = FeebasJob()
    job.version_range = VersionRange(first=INTRODUCED_IN, last=PKMN + "lastValidIn")

    split = run_mapper(draft_model, prepared, answer)
    joined = run_mapper(draft_model, prepared, answer, job=job)

    assert len(split.records) == 2
    (record,) = joined.records
    ends = {edge.property_iri: edge.end.id for edge in record.edges}
    assert ends[INTRODUCED_IN] == "generation-v"
    assert PKMN + "lastValidIn" not in ends
    assert joined.notes == ()


def test_a_choice_with_a_class_maps_to_that_node_only(
    draft_model: type[BaseModel], prepared: PreparedJob
) -> None:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"][0]["requires"] = [
        {"target": {"abox_id": "StatusCondition:poison"}, "role": "self"}
    ]

    mapped = run_mapper(draft_model, prepared, answer)

    ends = [edge.end for edge in mapped.records[0].edges if edge.property_iri == REQUIRES]
    assert ends == [NodeRef(class_iri=PKMN + "StatusCondition", id="poison")]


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
    mapper = RecordMapper(job.items[0], MapTools(prepared.slice_, job, prepared.checker, STAMP))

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
