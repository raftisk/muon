"""Ingest code that every Bulbapedia page type shares: the pages of a parse run become 1
plan.

Map:
- `resolve_run_scope` says which pages a run replaces.
- `plan_pages` checks that the graph holds the A-Box (`check_seed`), builds the Validator
  and plans 1 contribution per page. It writes no data: `muon apply` does.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from muon.graph import GraphClient
from muon.ingestion.batch import GraphBatch, NodeRef
from muon.ingestion.bulbapedia.batching import UNIVERSE
from muon.ingestion.bulbapedia.pages import PagePin
from muon.ingestion.bulbapedia.runs import PageResult, PageStatus
from muon.ingestion.changes import RunScope
from muon.ingestion.plan import (
    PLAN_ROOT,
    PREPARE_STAGE,
    PlanContext,
    PlanHeader,
    PlanProgress,
    plan_run,
)
from muon.ingestion.runner import Runner
from muon.ingestion.seed import find_missing_nodes, read_abox
from muon.ingestion.state import Contribution, Unit
from muon.ontology.materializer import LabelMaterializer, build_plugin_materializer
from muon.ontology.model import extract_local_name, load_ontology_model
from muon.plugins import discover_universes
from muon.validation import build_validator

MISSING_KEYS_SHOWN = 5
SEED_HINT = "muon seed pkmn"
PRODUCER_PREFIX = "bulbapedia-"


class MissingSeedError(Exception):
    """The graph lacks A-Box nodes. The message gives the count, some keys and the fix."""

    def __init__(self, missing: Sequence[NodeRef]) -> None:
        self.missing = tuple(missing)
        shown = ", ".join(
            f"{extract_local_name(ref.class_iri)} {ref.id!r}"
            for ref in self.missing[:MISSING_KEYS_SHOWN]
        )
        hidden = len(self.missing) - MISSING_KEYS_SHOWN
        more = f" and {hidden} more" if hidden > 0 else ""
        super().__init__(
            f"{len(self.missing)} A-Box nodes are missing from the graph: {shown}{more}. "
            f"Run `{SEED_HINT}` first."
        )


@dataclass(frozen=True)
class IngestRequest:
    """`pins` are all pinned pages of the page type, and `titles` limits the run to some."""

    ontology_dir: Path
    universes_dir: Path
    titles: tuple[str, ...]
    pins: tuple[PagePin, ...]
    on_progress: Callable[[PlanProgress], None] = lambda progress: None
    plan_root: Path = PLAN_ROOT


@dataclass(frozen=True)
class PageBatches:
    """The batches of 1 parsed page, in write order."""

    page_id: int
    batches: tuple[GraphBatch, ...]


@dataclass(frozen=True)
class PageRun:
    """A parse run of 1 page type: the batches per page and the outcome of each page."""

    page_type: str
    pages: tuple[PageResult, ...]
    batches: tuple[PageBatches, ...]

    @property
    def producer(self) -> str:
        return f"{PRODUCER_PREFIX}{self.page_type}"


def resolve_run_scope(
    run: PageRun, pins: Sequence[PagePin], titles: Sequence[str], graph_pages: frozenset[str]
) -> RunScope:
    """Return the pages whose earlier writes the run replaces.

    Those are the pages of the run, without the failed ones, and on a full run also the
    pages the graph holds that are no longer pinned.
    """
    replaced = {str(page.page_id) for page in run.pages if page.status is not PageStatus.FAILED}
    if not titles:
        replaced |= graph_pages - {str(pin.page_id) for pin in pins}
    return RunScope(run.producer, frozenset(replaced))


async def check_seed(
    client: GraphClient, materializer: LabelMaterializer, abox: GraphBatch
) -> None:
    """Raise `MissingSeedError` unless every A-Box node is in the graph."""
    missing = await find_missing_nodes(client, materializer, abox.nodes)
    if missing:
        raise MissingSeedError(missing)


async def plan_pages(client: GraphClient, run: PageRun, request: IngestRequest) -> PlanHeader:
    """Plan the pages of `run` and return the header of the plan.

    Raises `MissingSeedError` when the A-Box is not in the graph. A `GraphError` is not
    caught.
    """
    request.on_progress(PlanProgress(PREPARE_STAGE, 0, None))
    ontology_dir = request.ontology_dir
    model = load_ontology_model(ontology_dir, UNIVERSE)
    plugin = discover_universes(request.universes_dir, ontology_dir).get(UNIVERSE)
    materializer = build_plugin_materializer(model, plugin.manifest)
    await check_seed(client, materializer, read_abox(model, ontology_dir))
    runner = Runner(client, materializer)
    graph_pages = await runner.list_units(run.producer)
    scope = resolve_run_scope(run, request.pins, request.titles, graph_pages)
    contributions = [
        Contribution(Unit(run.producer, str(page.page_id)), page.batches)
        for page in run.batches
        if str(page.page_id) in scope.replaced
    ]
    context = PlanContext(
        client=client,
        runner=runner,
        validator=build_validator(client, ontology_dir, plugin),
        materializer=materializer,
        ontology_dir=ontology_dir,
        universe=UNIVERSE,
        run_label=run.producer,
        root=request.plan_root,
        on_progress=request.on_progress,
    )
    return await plan_run(context, contributions, scope)
