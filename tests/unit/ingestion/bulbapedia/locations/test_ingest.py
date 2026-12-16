"""The plan of an location run on a synthetic page store, with a client that records every write."""

from pathlib import Path

import pytest

from muon.ingestion.bulbapedia.locations.ingest import build_page_run, plan_locations
from muon.ingestion.bulbapedia.locations.run import LocationParseRun
from tests.unit.ingestion.bulbapedia.locations.test_run import ONTOLOGY_DIR, SOOTOPOLIS, run_parse
from tests.unit.ingestion.bulbapedia.plan_fakes import build_request
from tests.unit.ingestion.recording_client import RecordingGraphClient


@pytest.fixture
def run(tmp_path: Path) -> LocationParseRun:
    return run_parse(tmp_path)


def test_a_unit_holds_the_batches_of_its_page_in_write_order(run: LocationParseRun) -> None:
    page_run = build_page_run(run)
    output = run.outputs[0]

    assert page_run.producer == "bulbapedia-location"
    assert page_run.batches[0].page_id == output.page.page_id
    assert page_run.batches[0].batches == (
        output.batch,
        output.chunk_batch,
        output.find_batch,
        output.encounter_batch,
    )


async def test_the_plan_holds_a_unit_per_page_and_writes_nothing(
    run: LocationParseRun, tmp_path: Path
) -> None:
    client = RecordingGraphClient()
    request = build_request(ONTOLOGY_DIR, tmp_path / "plans", build_page_run(run))

    header = await plan_locations(client, run, request)

    assert client.calls == []
    assert header.producer == "bulbapedia-location"
    assert header.units == len(run.outputs)
    assert header.rejected == ()
    assert header.totals.nodes


def test_the_synthetic_run_parses_sootopolis_city(run: LocationParseRun) -> None:
    assert SOOTOPOLIS in [output.page.title for output in run.outputs]
