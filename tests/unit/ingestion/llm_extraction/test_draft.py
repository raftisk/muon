import json
from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import BaseModel

from muon.config import DEFAULT_ONTOLOGY_DIR
from muon.ingestion.llm_extraction.draft import (
    MAX_ENUM_VALUES,
    DraftSchemaError,
    build_draft_model,
    build_draft_schema,
    iterate_schema_nodes,
)
from muon.ingestion.llm_extraction.slice import (
    ClassTerm,
    PropertyTerm,
    SchemaSlice,
    build_slice,
    load_slice_sources,
)
from muon.llm.batch import build_response_format
from tests.unit.ingestion.llm_extraction.feebas_job import FeebasJob

ROLE_COUNT = 16
GENERATION_COUNT = 9
ENVELOPE_FIELDS = {"Evolution", "unmodelled", "proposals"}
RECORD_FIELDS = {
    "quote",
    "evoTrigger",
    "minLevel",
    "condition",
    "fromSpecies",
    "toSpecies",
    "requires",
    "introducedIn",
    "lastValidIn",
}
WORKED_EXAMPLE = {
    "Evolution": [
        {
            "quote": "Starting from Generation V, Feebas will also evolve when traded while "
            "holding a Prism Scale.",
            "evoTrigger": "trade",
            "minLevel": None,
            "condition": None,
            "fromSpecies": {"name": "Feebas"},
            "toSpecies": {"name": "Milotic"},
            "requires": [{"target": {"name": "Prism Scale"}, "role": "hold"}],
            "introducedIn": "generation-v",
            "lastValidIn": None,
        }
    ],
    "unmodelled": [
        {
            "quote": "Feebas evolves into Milotic when leveled up with high Beauty.",
            "missing": "The form cannot state a contest condition.",
        }
    ],
    "proposals": [
        {
            "quote": "Feebas evolves into Milotic when leveled up with high Beauty.",
            "change": "new_field",
            "name": "contestCondition",
            "reason": "It holds a contest condition and its threshold.",
        }
    ],
}


@pytest.fixture(scope="module")
def feebas_slice() -> SchemaSlice:
    sources = load_slice_sources(DEFAULT_ONTOLOGY_DIR, "pkmn")
    return build_slice(FeebasJob.slice_spec, sources)


@pytest.fixture(scope="module")
def draft_model(feebas_slice: SchemaSlice) -> type[BaseModel]:
    return build_draft_model(feebas_slice)


@pytest.fixture(scope="module")
def schema(draft_model: type[BaseModel]) -> Mapping[str, Any]:
    return build_draft_schema(draft_model)


def resolve(schema: Mapping[str, Any], node: Mapping[str, Any]) -> Mapping[str, Any]:
    reference = node.get("$ref")
    return node if reference is None else schema["$defs"][reference.rsplit("/", 1)[1]]


def read_record_schema(schema: Mapping[str, Any]) -> Mapping[str, Any]:
    return resolve(schema, schema["properties"]["Evolution"]["items"])


def test_the_envelope_and_the_record_hold_the_slice_fields(schema: Mapping[str, Any]) -> None:
    assert set(schema["properties"]) == ENVELOPE_FIELDS
    assert set(read_record_schema(schema)["properties"]) == RECORD_FIELDS


def test_every_object_is_closed_and_requires_each_field(schema: Mapping[str, Any]) -> None:
    objects = [node for node in iterate_schema_nodes(schema) if "properties" in node]

    assert objects
    for node in objects:
        assert node["additionalProperties"] is False
        assert set(node["required"]) == set(node["properties"])


def test_an_optional_value_is_nullable(schema: Mapping[str, Any]) -> None:
    minimum = read_record_schema(schema)["properties"]["minLevel"]

    assert {"type": "null"} in minimum["anyOf"]
    assert "default" not in minimum


def test_the_role_is_an_enum_of_every_role(schema: Mapping[str, Any]) -> None:
    link = resolve(schema, read_record_schema(schema)["properties"]["requires"]["items"])
    role = link["properties"]["role"]["anyOf"][0]

    assert len(role["enum"]) == ROLE_COUNT


def test_an_abox_target_is_an_enum_and_a_name_target_an_object(
    schema: Mapping[str, Any],
) -> None:
    fields = read_record_schema(schema)["properties"]
    generations = fields["introducedIn"]["anyOf"][0]["enum"]
    species = resolve(schema, fields["fromSpecies"]["anyOf"][0])

    assert len(generations) == GENERATION_COUNT
    assert set(species["properties"]) == {"name"}


def test_a_mixed_target_is_a_choice_of_both(schema: Mapping[str, Any]) -> None:
    link = resolve(schema, read_record_schema(schema)["properties"]["requires"]["items"])
    choices = [resolve(schema, choice) for choice in link["properties"]["target"]["anyOf"]]

    assert [set(choice["properties"]) for choice in choices] == [{"abox_id"}, {"name"}]


def list_keys(node: object) -> set[str]:
    if isinstance(node, Mapping):
        return set(node) | {key for child in node.values() for key in list_keys(child)}
    if isinstance(node, list):
        return {key for child in node for key in list_keys(child)}
    return set()


def test_the_schema_has_no_description_at_any_depth(schema: Mapping[str, Any]) -> None:
    keys = list_keys(schema)

    assert "properties" in keys
    assert "description" not in keys


def test_the_worked_example_validates(draft_model: type[BaseModel]) -> None:
    draft = draft_model.model_validate_json(json.dumps(WORKED_EXAMPLE))

    assert draft.model_dump(mode="json") == WORKED_EXAMPLE


def test_the_response_format_is_strict(draft_model: type[BaseModel]) -> None:
    assert build_response_format(draft_model)["json_schema"]["strict"] is True


def test_too_many_enum_values_stop_the_build() -> None:
    values = tuple(f"v{number}" for number in range(MAX_ENUM_VALUES + 1))
    term = PropertyTerm(iri="x:p", name="p", note="d", value_type=str, enum=values)
    class_term = ClassTerm(iri="x:C", name="C", note="d", properties=(term,), edges=())
    slice_ = SchemaSlice(universe="x", classes=(class_term,), abox_nodes=())

    with pytest.raises(DraftSchemaError, match=f"enum values limit: .* over {MAX_ENUM_VALUES}"):
        build_draft_schema(build_draft_model(slice_))
