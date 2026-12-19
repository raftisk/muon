"""Write 1 batch to a live graph as 1 page of 1 producer."""

from muon.ingestion.batch import GraphBatch
from muon.ingestion.changes import RunScope, compute_changes
from muon.ingestion.runner import Runner, RunReport
from muon.ingestion.state import Contribution, Unit, build_desired_state


async def write_page(runner: Runner, unit: Unit, batch: GraphBatch) -> RunReport:
    await runner.ensure_constraints(batch.scope | {stub.class_iri for stub in batch.stub_nodes})
    scope = RunScope(unit.producer, frozenset({unit.page}))
    desired = build_desired_state([Contribution(unit, (batch,))], runner.materializer)
    changes = compute_changes(await runner.read_state(desired, scope), desired, scope)
    return await runner.write_changes(changes)
