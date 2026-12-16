"""Move ingest: each page of a `MoveParseRun` is 1 unit of the plan, with its batches in
write order.

This module knows the pkmn universe, as every ingestion module of a source does.
"""

from muon.graph import GraphClient
from muon.ingestion.bulbapedia.ingest import IngestRequest, PageBatches, PageRun, plan_pages
from muon.ingestion.bulbapedia.moves.run import MoveParseRun
from muon.ingestion.plan import PlanHeader

PAGE_TYPE = "move"


def build_page_run(run: MoveParseRun) -> PageRun:
    batches = tuple(
        PageBatches(
            output.page.page_id,
            (
                output.batch,
                output.chunk_batch,
            ),
        )
        for output in run.outputs
    )
    return PageRun(PAGE_TYPE, tuple(run.report.pages), batches)


async def plan_moves(client: GraphClient, run: MoveParseRun, request: IngestRequest) -> PlanHeader:
    """Plan the pages of `run`. Raises `MissingSeedError` when the A-Box is not in the graph."""
    return await plan_pages(client, build_page_run(run), request)
