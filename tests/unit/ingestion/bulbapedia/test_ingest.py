"""Which pages a run replaces, and the seed check before planning."""

from pathlib import Path

import pytest

from muon.ingestion.bulbapedia.batching import PKMN
from muon.ingestion.bulbapedia.ingest import (
    MissingSeedError,
    PageRun,
    plan_pages,
    resolve_run_scope,
)
from muon.ingestion.bulbapedia.pages import PagePin
from muon.ingestion.bulbapedia.runs import PageResult, PageStatus
from tests.unit.ingestion.bulbapedia.plan_fakes import build_request
from tests.unit.ingestion.recording_client import RecordingGraphClient
from tests.unit.validation.conftest import ONTOLOGY_DIR


def build_result(page_id: int, status: PageStatus = PageStatus.PARSED) -> PageResult:
    return PageResult(
        title=f"Page {page_id}", page_id=page_id, revision_id=1, status=status, reason=None
    )


def build_pin(page_id: int) -> PagePin:
    return PagePin(title=f"Page {page_id}", page_id=page_id, revision_id=1, sha1="0" * 40)


RUN = PageRun(
    "move",
    pages=(
        build_result(1),
        build_result(2, PageStatus.FAILED),
        build_result(3, PageStatus.SKIPPED),
    ),
    batches=(),
)
PINS = (build_pin(1), build_pin(2), build_pin(3), build_pin(4))
GRAPH_PAGES = frozenset({"1", "2", "4", "9"})


def test_a_full_run_replaces_its_pages_and_the_unpinned_pages_of_the_graph() -> None:
    scope = resolve_run_scope(RUN, PINS, (), GRAPH_PAGES)

    assert scope.producer == "bulbapedia-move"
    # Page 2 failed, so it keeps its data, and page 4 is pinned but was not parsed.
    assert scope.replaced == {"1", "3", "9"}


def test_a_title_run_replaces_only_its_pages() -> None:
    scope = resolve_run_scope(RUN, PINS, ("Page 1",), GRAPH_PAGES)

    assert scope.replaced == {"1", "3"}


async def test_a_graph_without_the_seed_is_not_planned(tmp_path: Path) -> None:
    client = RecordingGraphClient(read_records=[[{"class_iri": PKMN + "Type", "id": "fire"}]])

    with pytest.raises(MissingSeedError, match="muon seed pkmn"):
        await plan_pages(client, RUN, build_request(ONTOLOGY_DIR, tmp_path / "plans", RUN))

    assert not (tmp_path / "plans").exists()
