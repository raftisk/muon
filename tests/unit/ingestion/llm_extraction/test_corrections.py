from dataclasses import replace
from typing import Any

import pytest

from muon.ingestion.llm_extraction.corrections import CorrectionError, map_corrections
from muon.ingestion.llm_extraction.mapper import EXTRACTED_BY
from muon.ingestion.llm_extraction.run import PreparedJob
from muon.plugins import CorrectedRecord
from tests.unit.ingestion.llm_extraction.feebas_job import FeebasJob
from tests.unit.ingestion.llm_extraction.run_fakes import KEYS, build_items, prepare_feebas

FIELDS = {
    "quote": "Feebas evolves into Milotic when traded.",
    "evoTrigger": "trade",
    "fromSpecies": {"name": "Feebas"},
    "toSpecies": {"name": "Milotic"},
    "introducedIn": "generation-v",
    "description": "evolves into Milotic when traded",
}


@pytest.fixture(scope="module")
def prepared() -> PreparedJob:
    job = FeebasJob()
    job.items = build_items()
    return replace(prepare_feebas(), job=job)


def build_record(class_name: str = "Evolution", **fields: Any) -> CorrectedRecord:
    return CorrectedRecord.model_validate(
        {
            "key": KEYS[0],
            "class": class_name,
            "reason": "The text says so.",
            "fields": {**FIELDS, **fields},
        }
    )


def test_a_record_with_only_its_written_fields_gives_a_batch(prepared: PreparedJob) -> None:
    batches = map_corrections(prepared, [build_record()])

    (record,) = [node for node in batches[KEYS[0]].nodes if EXTRACTED_BY in node.properties]
    assert list(batches) == [KEYS[0]]
    assert str(record.properties[EXTRACTED_BY]).endswith(":manual")


def test_no_record_gives_no_batch(prepared: PreparedJob) -> None:
    assert map_corrections(prepared, []) == {}


@pytest.mark.parametrize(
    ("record", "cause"),
    [
        (build_record(evoTrigger="by magic"), "evoTrigger"),
        (build_record(unknownField=1), "unknownField"),
        (build_record(quote=None), "quote"),
        (build_record("Gadget"), "unknown class Gadget"),
        (build_record(toSpecies={"name": "Nobody"}), "Nobody"),
    ],
)
def test_a_record_that_does_not_fit_raises(
    prepared: PreparedJob, record: CorrectedRecord, cause: str
) -> None:
    with pytest.raises(CorrectionError, match=cause):
        map_corrections(prepared, [record])
