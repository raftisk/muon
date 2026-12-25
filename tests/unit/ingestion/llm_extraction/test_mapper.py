import copy
import json
from typing import Any

import pytest
from pydantic import BaseModel

from muon.config import DEFAULT_ONTOLOGY_DIR
from muon.ingestion.batch import NodeRef
from muon.ingestion.llm_extraction.draft import build_draft_model
from muon.ingestion.llm_extraction.job import MapNote, MappedDraft
from muon.ingestion.llm_extraction.mapper import (
    EXTRACTED_BY,
    ExtractionState,
    decide_state,
    format_extracted_by,
    map_draft,
)
from muon.ingestion.llm_extraction.slice import SchemaSlice, build_slice, load_slice_sources
from tests.unit.ingestion.llm_extraction.feebas_job import (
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
from tests.unit.ingestion.llm_extraction.test_draft import WORKED_EXAMPLE

STAMP = format_extracted_by("feebas_evolution", "v1", "test-model")


@pytest.fixture(scope="module")
def feebas_slice() -> SchemaSlice:
    return build_slice(FeebasJob.slice_spec, load_slice_sources(DEFAULT_ONTOLOGY_DIR, "pkmn"))


@pytest.fixture(scope="module")
def draft_model(feebas_slice: SchemaSlice) -> type[BaseModel]:
    return build_draft_model(feebas_slice)


def run_mapper(
    draft_model: type[BaseModel],
    feebas_slice: SchemaSlice,
    answer: dict[str, Any],
    job: FeebasJob | None = None,
) -> MappedDraft:
    draft = draft_model.model_validate_json(json.dumps(answer))
    return map_draft(draft, feebas_slice, job or FeebasJob(), STAMP)


def build_two_methods(second_item: str) -> dict[str, Any]:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    second = copy.deepcopy(answer["Evolution"][0])
    second["introducedIn"] = "generation-vi"
    second["requires"] = [{"target": {"name": second_item}, "role": "hold"}]
    answer["Evolution"].append(second)
    return answer


def test_the_worked_example_maps_to_1_record(
    draft_model: type[BaseModel], feebas_slice: SchemaSlice
) -> None:
    mapped = run_mapper(draft_model, feebas_slice, WORKED_EXAMPLE)

    (record,) = mapped.records
    assert record.node.id == "feebas:milotic:gen5"
    assert record.node.properties == {
        PKMN + "evoTrigger": "trade",
        EXTRACTED_BY: "feebas_evolution:v1:test-model",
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
    draft_model: type[BaseModel], feebas_slice: SchemaSlice
) -> None:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"][0]["requires"] = [{"target": {"abox_id": "water"}, "role": "partyType"}]

    mapped = run_mapper(draft_model, feebas_slice, answer)

    assert NodeRef(class_iri=PKMN + "Type", id="water") in {
        edge.end for edge in mapped.records[0].edges
    }


def test_an_unknown_name_drops_that_record_only(
    draft_model: type[BaseModel], feebas_slice: SchemaSlice
) -> None:
    mapped = run_mapper(draft_model, feebas_slice, build_two_methods("Moon Pearl"))

    assert [record.node.id for record in mapped.records] == ["feebas:milotic:gen5"]
    assert mapped.notes == (
        MapNote(class_name="Evolution", field="requires", value="Moon Pearl", cause="unknown"),
    )
    assert "moon-pearl" not in {stub.id for stub in mapped.stubs}


def test_an_ambiguous_name_drops_the_record_and_lists_both(
    draft_model: type[BaseModel], feebas_slice: SchemaSlice
) -> None:
    job = FeebasJob()
    job.reference_index.nodes += (build_stub(PKMN + "Berry", "Prism Scale"),)

    mapped = run_mapper(draft_model, feebas_slice, WORKED_EXAMPLE, job)

    assert mapped.records == ()
    assert mapped.stubs == ()
    assert "Item prism-scale" in mapped.notes[0].cause
    assert "Berry prism-scale" in mapped.notes[0].cause
    assert decide_state(mapped, 0) is ExtractionState.GAP


def test_an_invalid_id_drops_the_record(
    draft_model: type[BaseModel], feebas_slice: SchemaSlice
) -> None:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"][0]["fromSpecies"] = None

    mapped = run_mapper(draft_model, feebas_slice, answer)

    assert mapped.records == ()
    assert mapped.notes[0].field == "id"


def test_a_second_record_with_the_same_id_is_dropped(
    draft_model: type[BaseModel], feebas_slice: SchemaSlice
) -> None:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"] *= 2

    mapped = run_mapper(draft_model, feebas_slice, answer)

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
    feebas_slice: SchemaSlice,
    records: bool,
    proposals: int,
    state: ExtractionState,
) -> None:
    answer = WORKED_EXAMPLE if records else {**WORKED_EXAMPLE, "Evolution": []}
    mapped = run_mapper(draft_model, feebas_slice, answer)

    assert decide_state(mapped, proposals) is state


@pytest.mark.parametrize(
    ("records", "state"), [(True, ExtractionState.PARTIAL), (False, ExtractionState.GAP)]
)
def test_a_dropped_record_counts_as_a_gap(
    draft_model: type[BaseModel],
    feebas_slice: SchemaSlice,
    records: bool,
    state: ExtractionState,
) -> None:
    answer = build_two_methods("Moon Pearl")
    if not records:
        del answer["Evolution"][0]

    mapped = run_mapper(draft_model, feebas_slice, answer)

    assert len(mapped.notes) == 1
    assert decide_state(mapped, 0) is state
