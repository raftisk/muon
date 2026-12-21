"""The Markdown report of 1 run: what the model drafted and what code made of it.

Map: `summarize_run` sums the artifacts of a run, `render_run_report` writes the text and
`write_run_report` stores it under `runs/` in the job folder.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from muon.files import write_text_atomically
from muon.ingestion.batch import EdgeRecord, NodeRef, PropertyValue
from muon.ingestion.llm_extraction.draft import PROPOSALS_FIELD, STAYS_IN_TEXT_FIELD
from muon.ingestion.llm_extraction.job import MappedRecord
from muon.ingestion.llm_extraction.mapper import EXTRACTED_BY, ExtractionState
from muon.ingestion.llm_extraction.store import (
    Artifact,
    ArtifactUsage,
    Prices,
    add_usage,
    compute_cost,
)
from muon.ingestion.plan import RUN_ID_TIME_FORMAT
from muon.ontology.model import extract_local_name
from muon.validation.report import Violation

# Items with a problem come first.
STATE_ORDER = (
    ExtractionState.FAILED,
    ExtractionState.REJECTED,
    ExtractionState.GAP,
    ExtractionState.PARTIAL,
    ExtractionState.STAYS_IN_TEXT,
    ExtractionState.EXTRACTED,
)
RUNS_DIR_NAME = "runs"
REPORT_SUFFIX = ".md"
NO_PRICE_MESSAGE = "no price set"


@dataclass(frozen=True)
class RunSummary:
    """The items of 1 run. `cost` is `None` when no price is set."""

    states: Mapping[str, int]
    tokens: ArtifactUsage
    cost: float | None
    has_prices: bool


@dataclass(frozen=True)
class FolderCounts:
    """The inputs of the job by what the folder holds for them."""

    inputs: int
    answered: int
    failed: int
    unanswered: int


@dataclass(frozen=True)
class RunReportInput:
    """Everything the report of 1 run shows. `artifacts` are those the run finished."""

    source: str
    job: str
    model: str
    prompt_label: str
    started_at: datetime
    artifacts: Sequence[Artifact]
    summary: RunSummary
    folder: FolderCounts


def summarize_run(artifacts: Sequence[Artifact], prices: Prices | None) -> RunSummary:
    """Sum the states, tokens and cost of the artifacts."""
    counts = Counter(artifact.state for artifact in artifacts)
    cost = None
    if prices is not None:
        cost = sum(compute_cost(artifact.usage, prices, artifact.mode) for artifact in artifacts)
    return RunSummary(
        states={state.value: counts[state] for state in STATE_ORDER},
        tokens=add_usage([artifact.usage for artifact in artifacts]),
        cost=cost,
        has_prices=prices is not None,
    )


def render_run_report(report: RunReportInput) -> str:
    ordered = sorted(
        report.artifacts,
        key=lambda artifact: (STATE_ORDER.index(artifact.state), artifact.key),
    )
    sections = [
        render_header(report),
        *(render_item(artifact) for artifact in ordered),
        render_footer(report.folder),
    ]
    return "\n\n".join(sections) + "\n"


def write_run_report(folder: Path, report: RunReportInput) -> Path:
    name = report.started_at.strftime(RUN_ID_TIME_FORMAT)
    path = folder / RUNS_DIR_NAME / f"{name}{REPORT_SUFFIX}"
    write_text_atomically(path, render_run_report(report))
    return path


def render_header(report: RunReportInput) -> str:
    summary = report.summary
    tokens = summary.tokens
    modes = ", ".join(sorted({artifact.mode.value for artifact in report.artifacts}))
    cost = NO_PRICE_MESSAGE if summary.cost is None else f"{summary.cost:.4f}"
    states = "\n".join(f"| {state} | {count} |" for state, count in summary.states.items())
    return "\n\n".join(
        [
            f"# Extraction run {report.started_at.strftime(RUN_ID_TIME_FORMAT)}",
            f"Source {report.source}, job {report.job}, model {report.model}, "
            f"prompt {report.prompt_label}, mode {modes}.",
            f"| State | Items |\n|---|---|\n{states}",
            f"Tokens: {tokens.input_tokens} input ({tokens.cached_input_tokens} cached), "
            f"{tokens.output_tokens} output ({tokens.reasoning_tokens} reasoning). Cost: {cost}.",
        ]
    )


def render_item(artifact: Artifact) -> str:
    """Return the section of 1 item. A part with nothing to show is left out."""
    draft = artifact.draft or {}
    head = [f"Owner: {describe_node(artifact.owner)}."]
    if artifact.failure is not None:
        head.append(f"Failure: {join_lines(artifact.failure)}")
    parts = {
        "Records": [render_record(record) for record in artifact.records],
        "Dropped": [
            f'- {note.class_name}.{note.field} "{join_lines(note.value)}": {note.cause}'
            for note in artifact.notes
        ],
        "Proposals": [
            render_quoted(f"{entry['kind']} `{entry['name']}`", entry)
            for entry in draft.get(PROPOSALS_FIELD, ())
        ],
        "Stays in text": [
            render_quoted(entry["row"], entry) for entry in draft.get(STAYS_IN_TEXT_FIELD, ())
        ],
        "Violations": [render_violation(violation) for violation in artifact.violations],
    }
    return "\n\n".join(
        [
            f"## {artifact.state}: {artifact.key}",
            "\n".join(head),
            *(f"{title}:\n" + "\n".join(lines) for title, lines in parts.items() if lines),
        ]
    )


def render_record(record: MappedRecord) -> str:
    node = record.node
    values = describe_values(
        {
            extract_local_name(iri): value
            for iri, value in node.properties.items()
            if iri != EXTRACTED_BY
        }
    )
    head = f"- {describe_node(node.node_ref)}"
    return "\n".join(
        [
            f"{head}: {values}" if values else head,
            *(render_edge(edge) for edge in record.edges),
            f'  - Quote: "{join_lines(record.quote)}"',
        ]
    )


def render_edge(edge: EdgeRecord) -> str:
    line = f"  - {extract_local_name(edge.property_iri)} -> {describe_node(edge.end)}"
    values = describe_values(edge.properties)
    return f"{line} ({values})" if values else line


def render_quoted(subject: str, entry: Mapping[str, str]) -> str:
    reason = join_lines(entry["reason"]).removesuffix(".")
    return f'- {subject}: {reason}. Quote: "{join_lines(entry["quote"])}"'


def render_violation(violation: Violation) -> str:
    parts = [f"- {violation.rule_id}"]
    if violation.node is not None:
        parts.append(f"on {describe_node(violation.node)}")
    if violation.property_name is not None:
        parts.append(violation.property_name)
    return f"{' '.join(parts)}: {join_lines(violation.message)}"


def render_footer(counts: FolderCounts) -> str:
    return (
        f"## Folder\n\nInputs {counts.inputs}, answered {counts.answered}, "
        f"failed {counts.failed}, no answer {counts.unanswered}."
    )


def describe_node(node: NodeRef) -> str:
    return f"{extract_local_name(node.class_iri)} `{node.id}`"


def describe_values(values: Mapping[str, PropertyValue]) -> str:
    return ", ".join(f"{name} {value}" for name, value in values.items())


def join_lines(text: str) -> str:
    """Return the text on 1 line, so it stays inside its list entry."""
    return " ".join(text.split())
