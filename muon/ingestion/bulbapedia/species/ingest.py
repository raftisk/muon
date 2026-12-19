"""Species ingest: each page of a `ParseRun` is 1 unit of the plan, with its batches in
write order.

This module knows the pkmn universe, as every ingestion module of a source does.
"""

from muon.graph import GraphClient
from muon.ingestion.bulbapedia.ingest import IngestRequest, PageBatches, PageRun, plan_pages
from muon.ingestion.bulbapedia.species.run import ParseRun
from muon.ingestion.plan import PlanHeader

PAGE_TYPE = "species"


def build_page_run(run: ParseRun) -> PageRun:
    batches = tuple(
        PageBatches(
            output.page.page_id,
            (
                output.species_batch,
                output.evolution_batch,
                output.chunk_batch,
                output.encounter_batch,
            ),
        )
        for output in run.outputs
    )
    return PageRun(PAGE_TYPE, tuple(run.report.pages), batches)


async def plan_species(client: GraphClient, run: ParseRun, request: IngestRequest) -> PlanHeader:
    """Plan the pages of `run`. Raises `MissingSeedError` when the A-Box is not in the graph."""
    return await plan_pages(client, build_page_run(run), request)
