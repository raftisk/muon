"""The plan of a move run on a synthetic page store, with a client that records every write."""

from collections.abc import Callable
from pathlib import Path

import pytest

from muon.ingestion.bulbapedia.moves import page as move_page
from muon.ingestion.bulbapedia.moves.ingest import build_page_run, plan_moves
from muon.ingestion.bulbapedia.moves.run import MoveParseRun
from tests.unit.ingestion.bulbapedia.moves.test_pokeapi import TABLES, write_snapshot
from tests.unit.ingestion.bulbapedia.moves.test_run import (
    BROKEN,
    ONTOLOGY_DIR,
    SHADOW_BALL,
    TWIN,
    build_store,
    default_wikitexts,
    move_wikitext,
    run_parse,
)
from tests.unit.ingestion.bulbapedia.plan_fakes import build_request
from tests.unit.ingestion.recording_client import RecordingGraphClient

ParseRunner = Callable[..., MoveParseRun]


@pytest.fixture
def parse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ParseRunner:
    """Parse Shadow Ball, Twin Ball and a page that fails, with the parser tables emptied."""
    monkeypatch.setattr(move_page, "PARSER_TABLES", {})
    monkeypatch.setattr(move_page, "MOVE_HITS", {})
    twin = move_wikitext("Twin Ball").replace("tm#2=30", "tm#2=31")
    broken = move_wikitext("Broken", type_name="Cosmic")
    wikitexts = {**default_wikitexts(), TWIN: twin, BROKEN: broken}
    store = build_store(tmp_path / "data", wikitexts)
    snapshot = write_snapshot(tmp_path / "pokeapi", TABLES)

    def run(*titles: str) -> MoveParseRun:
        return run_parse(store, snapshot, titles)

    return run


def test_a_unit_holds_the_batches_of_its_page_in_write_order(parse: ParseRunner) -> None:
    run = parse()

    page_run = build_page_run(run)

    output = run.outputs[0]
    assert page_run.producer == "bulbapedia-move"
    assert page_run.batches[0].batches == (output.batch, output.chunk_batch)


async def test_the_plan_leaves_out_the_failed_page_and_writes_nothing(
    parse: ParseRunner, tmp_path: Path
) -> None:
    run = parse()
    client = RecordingGraphClient()
    request = build_request(ONTOLOGY_DIR, tmp_path / "plans", build_page_run(run))

    header = await plan_moves(client, run, request)

    assert client.calls == []
    assert header.units == len(run.outputs)
    assert len(header.replaced) == len(run.report.pages) - run.report.pages_failed
    assert header.rejected == ()


async def test_a_title_run_replaces_only_the_named_page(parse: ParseRunner, tmp_path: Path) -> None:
    run = parse(SHADOW_BALL)
    request = build_request(
        ONTOLOGY_DIR, tmp_path / "plans", build_page_run(run), titles=(SHADOW_BALL,)
    )

    header = await plan_moves(RecordingGraphClient(), run, request)

    assert header.replaced == (str(run.outputs[0].page.page_id),)
