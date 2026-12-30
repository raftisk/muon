import copy
import json
from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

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
from tests.unit.ingestion.llm_extraction.gold_fakes import ABILITY_SLICE_SPEC
from tests.unit.ingestion.llm_extraction.link_specs import ABILITY_LINK_SPEC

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
    "description",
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
            "description": "evolves into Milotic when traded with a Prism Scale",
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


def list_group_links(schema: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    items = read_record_schema(schema)["properties"]["requires"]["items"]
    return [resolve(schema, link) for link in items["anyOf"]]


def list_roles(link: Mapping[str, Any]) -> list[str]:
    role = link["properties"]["role"]
    return role["enum"] if "enum" in role else [role["const"]]


def test_every_role_is_in_1_link_and_cannot_be_null(schema: Mapping[str, Any]) -> None:
    roles = [role for link in list_group_links(schema) for role in list_roles(link)]

    assert len(roles) == len(set(roles)) == ROLE_COUNT


def test_an_abox_target_is_an_enum_and_a_name_target_an_object(
    schema: Mapping[str, Any],
) -> None:
    fields = read_record_schema(schema)["properties"]
    generations = fields["introducedIn"]["anyOf"][0]["enum"]
    species = resolve(schema, fields["fromSpecies"]["anyOf"][0])

    assert len(generations) == GENERATION_COUNT
    assert set(species["properties"]) == {"name"}


def test_a_mixed_target_is_a_choice_of_both(schema: Mapping[str, Any]) -> None:
    (link,) = [link for link in list_group_links(schema) if "self" in list_roles(link)]
    choices = [resolve(schema, choice) for choice in link["properties"]["target"]["anyOf"]]

    assert [set(choice["properties"]) for choice in choices] == [{"abox_id"}, {"name"}]


def test_the_model_writes_free_text_after_the_edges_and_the_description_last(
    schema: Mapping[str, Any],
) -> None:
    order = list(read_record_schema(schema)["properties"])

    assert order[-2:] == ["condition", "description"]


def test_a_description_is_text_that_cannot_be_null(schema: Mapping[str, Any]) -> None:
    assert read_record_schema(schema)["properties"]["description"]["type"] == "string"


def test_a_decimal_field_is_nullable_text_in_the_form() -> None:
    sources = load_slice_sources(DEFAULT_ONTOLOGY_DIR, "pkmn")

    schema = build_draft_schema(build_draft_model(build_slice(ABILITY_SLICE_SPEC, sources)))

    record = resolve(schema, schema["properties"]["AbilityEffect"]["items"])
    types = [choice["type"] for choice in record["properties"]["powerMultiplier"]["anyOf"]]
    assert types == ["string", "null"]


def test_the_model_writes_the_role_before_the_target(schema: Mapping[str, Any]) -> None:
    orders = [list(link["properties"]) for link in list_group_links(schema)]

    assert orders
    assert all(order == ["role", "target"] for order in orders)


@pytest.mark.parametrize(
    ("role", "target"), [("field", "fire"), ("holder", {"name": "Prism Scale"})]
)
def test_a_role_with_a_foreign_target_or_no_role_of_the_shapes_fails_the_form(
    draft_model: type[BaseModel], role: str, target: object
) -> None:
    answer = copy.deepcopy(WORKED_EXAMPLE)
    answer["Evolution"][0]["requires"] = [{"target": target, "role": role}]

    with pytest.raises(ValidationError):
        draft_model.model_validate_json(json.dumps(answer))


def test_the_form_with_both_edges_of_the_ability_entry_is_within_strict_limits() -> None:
    sources = load_slice_sources(DEFAULT_ONTOLOGY_DIR, "pkmn")

    build_draft_schema(build_draft_model(build_slice(ABILITY_LINK_SPEC, sources)))


def test_the_schema_has_no_description_at_any_depth(schema: Mapping[str, Any]) -> None:
    nodes = list(iterate_schema_nodes(schema))

    assert any("properties" in node for node in nodes)
    assert not any("description" in node for node in nodes)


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
