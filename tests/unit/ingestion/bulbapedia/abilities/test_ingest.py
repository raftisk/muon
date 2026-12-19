"""The plan of an ability run on a synthetic page store, with a client that records every write."""

from pathlib import Path

import pytest

from muon.ingestion.bulbapedia.abilities.ingest import build_page_run, plan_abilities
from muon.ingestion.bulbapedia.abilities.run import AbilityParseRun
from tests.unit.ingestion.bulbapedia.abilities.test_run import ONTOLOGY_DIR, run_parse
from tests.unit.ingestion.bulbapedia.plan_fakes import build_request
from tests.unit.ingestion.recording_client import RecordingGraphClient


@pytest.fixture
def run(tmp_path: Path) -> AbilityParseRun:
    return run_parse(tmp_path)


def test_a_unit_holds_the_batches_of_its_page_in_write_order(run: AbilityParseRun) -> None:
    page_run = build_page_run(run)
    output = run.outputs[0]

    assert page_run.producer == "bulbapedia-ability"
    assert page_run.batches[0].page_id == output.page.page_id
    assert page_run.batches[0].batches == (output.batch, output.chunk_batch)


async def test_the_plan_holds_a_unit_per_page_and_writes_nothing(
    run: AbilityParseRun, tmp_path: Path
) -> None:
    client = RecordingGraphClient()
    request = build_request(ONTOLOGY_DIR, tmp_path / "plans", build_page_run(run))

    header = await plan_abilities(client, run, request)

    assert client.calls == []
    assert header.producer == "bulbapedia-ability"
    assert header.units == len(run.outputs)
    assert header.rejected == ()
    assert header.totals.nodes
