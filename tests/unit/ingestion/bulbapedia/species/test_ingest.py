"""The plan of a species run on the synthetic pages, with a client that records every write."""

from pathlib import Path

import pytest

from muon.ingestion.bulbapedia.pages import PageStore
from muon.ingestion.bulbapedia.species.ingest import build_page_run, plan_species
from tests.unit.ingestion.bulbapedia.plan_fakes import build_request
from tests.unit.ingestion.bulbapedia.species.synthetic_pages import ONTOLOGY_DIR, run_parse
from tests.unit.ingestion.recording_client import RecordingGraphClient

pytestmark = pytest.mark.usefixtures("no_overrides")


def test_a_unit_holds_the_batches_of_its_page_in_write_order(store: PageStore) -> None:
    run = run_parse(store)

    page_run = build_page_run(run)

    output = run.outputs[0]
    assert page_run.producer == "bulbapedia-species"
    assert page_run.batches[0].batches == (
        output.species_batch,
        output.evolution_batch,
        output.chunk_batch,
        output.encounter_batch,
    )


async def test_the_plan_holds_a_unit_per_page_and_writes_nothing(
    store: PageStore, tmp_path: Path
) -> None:
    run = run_parse(store)
    client = RecordingGraphClient()
    request = build_request(ONTOLOGY_DIR, tmp_path / "plans", build_page_run(run))

    header = await plan_species(client, run, request)

    assert client.calls == []
    assert header.units == len(run.outputs)
    assert header.rejected == ()
    assert header.totals.relationships
