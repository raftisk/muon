"""Plan and apply: the changes a run would make, as JSON files a person reads first, and the
write of exactly those.

Planning reads the graph and writes no data. A plan is 1 folder,
`<root>/<universe>/<run id>/`, with 1 file per unit under `contributions/`, `changes.jsonl`
with 1 line per change and `plan.json`, written last, so a folder without it is incomplete.

Map:
- Models: `StoredContribution` (1 unit file), `ChangeCounts`, `PlanTotals` and `PlanHeader`
  (`plan.json`).
- Planning: `plan_run` checks every batch against its policy and the Validator, drops a
  unit with a rejected batch from the run, computes the changes and writes the folder.
- Applying: `apply_plan` computes the changes again from the stored contributions and writes
  them only when they hash to the plan's. A stopped apply is finished by planning again.
"""

import hashlib
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, ValidationError, field_serializer

from muon.config import PROJECT_ROOT
from muon.files import dump_json, write_text_atomically
from muon.graph import GraphClient
from muon.ingestion.batch import GraphBatch, list_batch_classes, serialize_batch
from muon.ingestion.changes import ChangeSet, RunScope, compute_changes, hash_changes
from muon.ingestion.policy import WritePolicy, check_policy
from muon.ingestion.runner import Runner, RunReport, UniverseCensus
from muon.ingestion.state import (
    ID_PROPERTY,
    Contribution,
    Unit,
    build_desired_state,
)
from muon.ontology.materializer import LabelMaterializer
from muon.ontology.model import extract_local_name, list_ontology_paths
from muon.validation.report import ValidationReport, Violation
from muon.validation.shapes import SHAPES_DIR_NAME, SHAPES_SUFFIX

PLAN_ROOT = PROJECT_ROOT / "data" / "plans"
PLAN_FILE_NAME = "plan.json"
CHANGES_FILE_NAME = "changes.jsonl"
CONTRIBUTIONS_DIR_NAME = "contributions"
CONTRIBUTION_FILE_DIGITS = 5
RUN_ID_TIME_FORMAT = "%Y%m%d-%H%M%S"


class PlanError(Exception):
    """A plan folder cannot be written or read. The message names the path."""


class ApplyError(Exception):
    """A plan cannot be applied. Nothing was written."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"Apply stopped before writing: {reason}. Plan again.")


class PlanModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class StoredContribution(PlanModel):
    """A unit file."""

    producer: str
    page: str
    policy: WritePolicy | None
    batches: tuple[GraphBatch, ...]

    @field_serializer("batches")
    def serialize_stored_batches(self, batches: tuple[GraphBatch, ...]) -> list[object]:
        return [serialize_batch(batch) for batch in batches]


class Rejection(PlanModel):
    """A unit left as it is because 1 of its batches was rejected."""

    page: str
    violations: tuple[Violation, ...]


class ChangeCounts(PlanModel):
    added: int = 0
    changed: int = 0
    removed: int = 0


class PlanTotals(PlanModel):
    """Changes per class label (`nodes`), per relationship type (`relationships`) and of
    their properties, under the same names."""

    nodes: Mapping[str, ChangeCounts] = {}
    relationships: Mapping[str, ChangeCounts] = {}
    properties: Mapping[str, ChangeCounts] = {}


class LossCounts(PlanModel):
    """What 1 other producer loses with the nodes that go."""

    properties: int = 0
    relationships: int = 0


class PlanHeader(PlanModel):
    """`plan.json`. `replaced` lists the pages whose earlier writes the run replaces."""

    universe: str
    run_id: str
    run_label: str
    tbox_hash: str
    shapes_hash: str
    producer: str
    replaced: tuple[str, ...]
    units: int
    totals: PlanTotals
    losses: Mapping[str, LossCounts]
    rejected: tuple[Rejection, ...]
    differences: int
    changes_hash: str

    @property
    def scope(self) -> RunScope:
        return RunScope(self.producer, frozenset(self.replaced))


class ApplyReport(PlanModel):
    totals: PlanTotals
    counters: Mapping[str, int]
    census: Mapping[str, Mapping[str, int]]


class BatchValidator(Protocol):
    async def validate(self, batch: GraphBatch) -> ValidationReport: ...


@dataclass(frozen=True)
class PlanProgress:
    """One step of a stage. `total` is `None` for a stage that counts nothing."""

    stage: str
    done: int
    total: int | None


@dataclass(frozen=True)
class PlanContext:
    """What planning reads. The plan folder goes under `root`."""

    client: GraphClient
    runner: Runner
    validator: BatchValidator
    materializer: LabelMaterializer
    ontology_dir: Path
    universe: str
    run_label: str
    root: Path = PLAN_ROOT
    on_progress: Callable[[PlanProgress], None] = lambda progress: None


@dataclass(frozen=True)
class ApplyContext:
    """What applying the plan in `plan_dir` reads and writes."""

    runner: Runner
    materializer: LabelMaterializer
    ontology_dir: Path
    plan_dir: Path
    on_progress: Callable[[PlanProgress], None] = lambda progress: None


PREPARE_STAGE = "preparing"
VALIDATE_STAGE = "validating"
READ_STAGE = "reading graph"
WRITE_PLAN_STAGE = "writing plan"
LOAD_STAGE = "reading plan"
WRITE_STAGE = "writing graph"
CENSUS_STAGE = "counting"


def build_plan_dir(root: Path, header: PlanHeader) -> Path:
    return root / header.universe / header.run_id


def hash_ontology(ontology_dir: Path, universe: str) -> tuple[str, str]:
    """Return the hashes of the T-Box and of the shapes of `universe`."""
    shapes_path = ontology_dir / SHAPES_DIR_NAME / f"{universe}{SHAPES_SUFFIX}"
    return hash_files(list_ontology_paths(ontology_dir, universe)), hash_files([shapes_path])


def hash_files(paths: Iterable[Path]) -> str:
    """Return the SHA-256 over the names and contents of `paths`, in sorted order."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


async def check_contribution(
    context: PlanContext, contribution: Contribution
) -> tuple[Violation, ...]:
    """Return the violations of the 1st batch the policy or the Validator rejects."""
    for batch in contribution.batches:
        context.runner.check_universe(batch)
        if contribution.policy is not None:
            violations = check_policy(batch, contribution.policy)
            if violations:
                return order_violations(violations)
        validation = await context.validator.validate(batch)
        if not validation.is_valid:
            return order_violations(validation.violations)
    return ()


def order_violations(violations: Iterable[Violation]) -> tuple[Violation, ...]:
    # Shapes report in the order of random blank node labels, so the order is fixed here.
    return tuple(sorted(violations, key=lambda violation: violation.model_dump_json()))


async def check_contributions(
    context: PlanContext, contributions: Sequence[Contribution]
) -> tuple[list[Contribution], tuple[Rejection, ...]]:
    """Split the contributions into those that pass and the rejections."""
    accepted: list[Contribution] = []
    rejected: list[Rejection] = []
    total = len(contributions)
    context.on_progress(PlanProgress(VALIDATE_STAGE, 0, total))
    for position, contribution in enumerate(contributions, start=1):
        violations = await check_contribution(context, contribution)
        if violations:
            rejected.append(Rejection(page=contribution.unit.page, violations=violations))
        else:
            accepted.append(contribution)
        context.on_progress(PlanProgress(VALIDATE_STAGE, position, total))
    return accepted, tuple(rejected)


async def read_changes(
    runner: Runner, contributions: Sequence[Contribution], scope: RunScope
) -> ChangeSet:
    desired = build_desired_state(contributions, runner.materializer)
    return compute_changes(await runner.read_state(desired, scope), desired, scope)


async def plan_run(
    context: PlanContext, contributions: Sequence[Contribution], scope: RunScope
) -> PlanHeader:
    """Write the plan of 1 producer's run and return its header.

    A unit with a rejected batch is left out of the run, so its data stays.
    """
    accepted, rejected = await check_contributions(context, contributions)
    kept_pages = scope.replaced - {rejection.page for rejection in rejected}
    scope = RunScope(scope.producer, kept_pages)
    context.on_progress(PlanProgress(READ_STAGE, 0, None))
    changes = await read_changes(context.runner, accepted, scope)

    run_id = f"{datetime.now(UTC).strftime(RUN_ID_TIME_FORMAT)}-{context.run_label}"
    tbox_hash, shapes_hash = hash_ontology(context.ontology_dir, context.universe)
    header = PlanHeader(
        universe=context.universe,
        run_id=run_id,
        run_label=context.run_label,
        tbox_hash=tbox_hash,
        shapes_hash=shapes_hash,
        producer=scope.producer,
        replaced=tuple(sorted(scope.replaced)),
        units=len(accepted),
        totals=count_changes(changes, context.materializer),
        losses=count_losses(changes),
        rejected=rejected,
        differences=len(changes.differences),
        changes_hash=hash_changes(changes),
    )
    write_plan(build_plan_dir(context.root, header), header, accepted, changes, context.on_progress)
    return header


def write_plan(
    plan_dir: Path,
    header: PlanHeader,
    contributions: Sequence[Contribution],
    changes: ChangeSet,
    on_progress: Callable[[PlanProgress], None],
) -> None:
    try:
        plan_dir.mkdir(parents=True)
    except FileExistsError as error:
        raise PlanError(f"Cannot open a plan: {plan_dir} exists") from error
    (plan_dir / CONTRIBUTIONS_DIR_NAME).mkdir()
    total = len(contributions)
    on_progress(PlanProgress(WRITE_PLAN_STAGE, 0, total))
    for number, contribution in enumerate(contributions, start=1):
        stored = StoredContribution(
            producer=contribution.unit.producer,
            page=contribution.unit.page,
            policy=contribution.policy,
            batches=contribution.batches,
        )
        path = build_contribution_path(plan_dir, number)
        write_text_atomically(path, dump_json(stored.model_dump(mode="json")))
        on_progress(PlanProgress(WRITE_PLAN_STAGE, number, total))
    lines = "".join(f"{line}\n" for line in list_change_lines(changes))
    write_text_atomically(plan_dir / CHANGES_FILE_NAME, lines)
    write_text_atomically(plan_dir / PLAN_FILE_NAME, dump_json(header.model_dump(mode="json")))


def build_contribution_path(plan_dir: Path, number: int) -> Path:
    return plan_dir / CONTRIBUTIONS_DIR_NAME / f"{number:0{CONTRIBUTION_FILE_DIGITS}d}.json"


class ChangeLine(PlanModel):
    """A line of `changes.jsonl`. `kind` names the tuple of `ChangeSet` it came from."""

    kind: str
    change: BaseModel

    @field_serializer("change")
    def serialize_change(self, change: BaseModel) -> object:
        return change.model_dump(mode="json")


def list_change_lines(changes: ChangeSet) -> Iterable[str]:
    for kind in ChangeSet.model_fields:
        for change in getattr(changes, kind):
            yield ChangeLine(kind=kind, change=change).model_dump_json()


class Tally:
    """Counts changes per name under `added`, `changed` and `removed`."""

    def __init__(self) -> None:
        self.counts: dict[str, Counter[str]] = {}

    def add(self, name: str, kind: str, count: int = 1) -> None:
        if count:
            self.counts.setdefault(name, Counter())[kind] += count

    def add_properties(
        self, name: str, before: Mapping[str, object], after: Mapping[str, object]
    ) -> None:
        before_names = before.keys() - {ID_PROPERTY}
        after_names = after.keys() - {ID_PROPERTY}
        self.add(name, "added", len(after_names - before_names))
        self.add(name, "removed", len(before_names - after_names))
        changed = [key for key in before_names & after_names if before[key] != after[key]]
        self.add(name, "changed", len(changed))

    def build(self) -> Mapping[str, ChangeCounts]:
        return {name: ChangeCounts(**counts) for name, counts in sorted(self.counts.items())}


def count_changes(changes: ChangeSet, materializer: LabelMaterializer) -> PlanTotals:
    nodes, relationships, properties = Tally(), Tally(), Tally()

    def name_class(labels: Sequence[str]) -> str:
        return extract_local_name(materializer.find_class_iri(labels))

    for created in changes.node_creates:
        name = name_class(created.state.labels)
        nodes.add(name, "added")
        properties.add_properties(name, {}, created.state.properties)
    for updated in changes.node_updates:
        name = name_class(updated.after.labels)
        nodes.add(name, "changed")
        properties.add_properties(name, updated.before.properties, updated.after.properties)
    for deleted in changes.node_deletes:
        name = name_class(deleted.before.labels)
        nodes.add(name, "removed")
        properties.add_properties(name, deleted.before.properties, {})
    for edge_created in changes.edge_creates:
        relationships.add(edge_created.key.type, "added")
        properties.add_properties(edge_created.key.type, {}, edge_created.state.properties)
    for edge_updated in changes.edge_updates:
        relationships.add(edge_updated.key.type, "changed")
        properties.add_properties(
            edge_updated.key.type,
            edge_updated.before.properties,
            edge_updated.after.properties,
        )
    for edge_deleted in changes.edge_deletes:
        relationships.add(edge_deleted.key.type, "removed")
        properties.add_properties(edge_deleted.key.type, edge_deleted.before.properties, {})
    return PlanTotals(
        nodes=nodes.build(), relationships=relationships.build(), properties=properties.build()
    )


def count_losses(changes: ChangeSet) -> Mapping[str, LossCounts]:
    properties: Counter[str] = Counter()
    relationships: Counter[str] = Counter()
    for deleted in changes.node_deletes:
        for producer, loss in deleted.losses.items():
            properties[producer] += len(loss.properties)
            relationships[producer] += len(loss.relationships)
    return {
        producer: LossCounts(properties=properties[producer], relationships=relationships[producer])
        for producer in sorted({*properties, *relationships})
    }


def read_plan_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        raise PlanError(f"Cannot read plan file {path}: {error}") from error


def read_plan_header(plan_dir: Path) -> PlanHeader:
    path = plan_dir / PLAN_FILE_NAME
    try:
        return PlanHeader.model_validate_json(read_plan_file(path))
    except ValidationError as error:
        raise PlanError(f"Invalid plan file {path}: {error}") from error


def read_contribution(plan_dir: Path, number: int) -> Contribution:
    path = build_contribution_path(plan_dir, number)
    try:
        stored = StoredContribution.model_validate_json(read_plan_file(path))
    except ValidationError as error:
        raise PlanError(f"Invalid contribution file {path}: {error}") from error
    return Contribution(Unit(stored.producer, stored.page), stored.batches, stored.policy)


async def apply_plan(context: ApplyContext) -> ApplyReport:
    """Write the changes of the plan in 1 go.

    The changes are computed again from the stored contributions. Raises `ApplyError`
    before any write when the ontology or the graph changed them.
    """
    header = read_plan_header(context.plan_dir)
    hashes = hash_ontology(context.ontology_dir, header.universe)
    if hashes != (header.tbox_hash, header.shapes_hash):
        raise ApplyError("the T-Box or the shapes changed since the plan")
    contributions = []
    context.on_progress(PlanProgress(LOAD_STAGE, 0, header.units))
    for number in range(1, header.units + 1):
        contributions.append(read_contribution(context.plan_dir, number))
        context.on_progress(PlanProgress(LOAD_STAGE, number, header.units))
    context.on_progress(PlanProgress(READ_STAGE, 0, None))
    changes = await read_changes(context.runner, contributions, header.scope)
    if hash_changes(changes) != header.changes_hash:
        raise ApplyError("the graph changed, so the run would now make other changes")
    context.on_progress(PlanProgress(WRITE_STAGE, 0, None))
    if not changes.is_empty:
        batches = (batch for item in contributions for batch in item.batches)
        await context.runner.ensure_constraints(list_batch_classes(batches))
    report = await context.runner.write_changes(
        changes, lambda done, total: context.on_progress(PlanProgress(WRITE_STAGE, done, total))
    )
    context.on_progress(PlanProgress(CENSUS_STAGE, 0, None))
    census = await context.runner.count_universe()
    return ApplyReport(
        totals=header.totals,
        counters=build_counters(report),
        census=build_census(census),
    )


def build_counters(report: RunReport) -> Mapping[str, int]:
    return {
        "nodes_created": report.nodes_created,
        "nodes_deleted": report.nodes_deleted,
        "relationships_created": report.relationships_created,
        "relationships_deleted": report.relationships_deleted,
    }


def build_census(census: UniverseCensus) -> Mapping[str, Mapping[str, int]]:
    return {"nodes": census.labels, "relationships": census.relationship_types}
