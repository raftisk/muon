"""Plans the stored answers of a job. It calls no model.

A plan takes only current answers: the input exists, its text is the one the answer was
given for, and the call did not fail. Records the universe rejects are left out of the
planned batches, and its hand-written records are added. The stored answers do not change.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from muon.ingestion.batch import GraphBatch
from muon.ingestion.changes import RunScope
from muon.ingestion.llm_extraction.corrections import map_corrections
from muon.ingestion.llm_extraction.job import compute_input_hash
from muon.ingestion.llm_extraction.mapper import (
    RECORD_STATES,
    REPLACING_STATES,
    ExtractionState,
)
from muon.ingestion.llm_extraction.run import PreparedJob, check_item_keys
from muon.ingestion.llm_extraction.store import Artifact, read_artifacts, should_skip
from muon.ingestion.plan import PlanContext, PlanHeader, plan_run
from muon.ingestion.state import EXTRACTION_PREFIX, Contribution, Unit
from muon.plugins import CorrectedRecord


@dataclass(frozen=True)
class PlanRequest:
    """What to plan: the inputs, all when there are no `item_keys`, the `rejected` record ids
    with their reasons, and the `corrected` records written by hand."""

    item_keys: tuple[str, ...] = ()
    rejected: Mapping[str, str] = field(default_factory=dict)
    corrected: Sequence[CorrectedRecord] = ()


@dataclass(frozen=True)
class PlanOutcome:
    """The plan, or no `header` when no answer was left to plan, and what it left out.

    `unanswered` are the requested inputs with no current answer and `refused` those whose
    answer breaks the write policy. `orphaned` are the stored keys with no input.
    `rejected_ids` are the records left out, and `unmatched_ids` the rejected ids that no
    current answer has. `corrected_count` is the number of hand-written records it holds.
    """

    header: PlanHeader | None
    unanswered: tuple[str, ...]
    refused: tuple[str, ...]
    orphaned: tuple[str, ...]
    rejected_ids: tuple[str, ...]
    unmatched_ids: tuple[str, ...]
    corrected_count: int = 0


async def plan_job(
    prepared: PreparedJob, folder: Path, context: PlanContext, request: PlanRequest
) -> PlanOutcome:
    """Plan the current answers, 1 unit per answer in key order.

    An answer in 1 of `REPLACING_STATES` replaces what the job wrote for its key before,
    also when it holds no record or every record is rejected. Hand-written records are
    planned with the answer of their key. Raises `RunError` for a key the job does not have
    and `CorrectionError` for a hand-written record it cannot store.
    """
    job = prepared.job
    check_item_keys(job, (*request.item_keys, *(record.key for record in request.corrected)))
    input_hashes = {item.key: compute_input_hash(item) for item in job.load_items()}
    stored = read_artifacts(folder)
    current = {
        artifact.key: artifact
        for artifact in stored
        if artifact.key in input_hashes and should_skip(artifact, input_hashes[artifact.key])
    }
    requested = frozenset(request.item_keys or input_hashes)
    answers = [artifact for key, artifact in current.items() if key in requested]
    finished = [answer for answer in answers if answer.state in REPLACING_STATES]
    current_ids = {record_id for answer in current.values() for record_id in list_ids(answer)}
    planned_ids = {record_id for answer in finished for record_id in list_ids(answer)}
    outcome = PlanOutcome(
        header=None,
        unanswered=tuple(sorted(requested - current.keys())),
        refused=tuple(a.key for a in answers if a.state is ExtractionState.REJECTED),
        orphaned=tuple(a.key for a in stored if a.key not in input_hashes),
        rejected_ids=tuple(sorted(planned_ids & request.rejected.keys())),
        unmatched_ids=tuple(sorted(request.rejected.keys() - current_ids)),
    )
    if not finished:
        return outcome
    finished_keys = frozenset(answer.key for answer in finished)
    producer = f"{EXTRACTION_PREFIX}{job.name}"
    owned_classes = job.policy.owned_classes
    batches = {
        answer.key: drop_records(answer.batch, request.rejected.keys(), owned_classes)
        for answer in finished
        if answer.state in RECORD_STATES and answer.batch is not None
    }
    corrected = [record for record in request.corrected if record.key in finished_keys]
    corrections = map_corrections(prepared, corrected)
    contributions = []
    for answer in finished:
        parts = (batches.get(answer.key), corrections.get(answer.key))
        written = tuple(batch for batch in parts if batch is not None)
        if written:
            contributions.append(Contribution(Unit(producer, answer.key), written, job.policy))
    scope = RunScope(producer, finished_keys)
    header = await plan_run(context, contributions, scope)
    return replace(outcome, header=header, corrected_count=len(corrected))


def list_ids(artifact: Artifact) -> tuple[str, ...]:
    return tuple(record.node.id for record in artifact.records)


def drop_records(
    batch: GraphBatch, record_ids: Collection[str], owned_classes: frozenset[str]
) -> GraphBatch | None:
    """Return the batch without the owned records in `record_ids`, their edges and the stubs
    that no other edge touches, or `None` when no owned record is left."""
    dropped = {
        node.node_ref
        for node in batch.nodes
        if node.class_iri in owned_classes and node.id in record_ids
    }
    if not dropped:
        return batch
    edges = tuple(edge for edge in batch.edges if not {edge.start, edge.end} & dropped)
    touched = {end for edge in edges for end in (edge.start, edge.end)}
    owned = [
        node
        for node in batch.nodes
        if node.class_iri in owned_classes and node.node_ref not in dropped
    ]
    if not owned:
        return None
    stubs = [
        node
        for node in batch.nodes
        if node.class_iri not in owned_classes and node.node_ref in touched
    ]
    return batch.model_copy(update={"nodes": (*owned, *stubs), "edges": edges})
