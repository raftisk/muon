"""Ability ingest: each page of a `AbilityParseRun` is 1 unit of the plan, with its batches in
write order.

This module knows the pkmn universe, as every ingestion module of a source does.
"""

from muon.graph import GraphClient
from muon.ingestion.bulbapedia.abilities.run import AbilityParseRun
from muon.ingestion.bulbapedia.ingest import IngestRequest, PageBatches, PageRun, plan_pages
from muon.ingestion.plan import PlanHeader

PAGE_TYPE = "ability"


def build_page_run(run: AbilityParseRun) -> PageRun:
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


async def plan_abilities(
    client: GraphClient, run: AbilityParseRun, request: IngestRequest
) -> PlanHeader:
    """Plan the pages of `run`. Raises `MissingSeedError` when the A-Box is not in the graph."""
    return await plan_pages(client, build_page_run(run), request)
