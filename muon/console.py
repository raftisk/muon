"""Terminal output of `muon ask`, `muon eval` and `muon extract`. The only module that imports Rich.

Map: `STDOUT` and `STDERR` are the 2 consoles every command prints through. `StepDisplay`
and `EvalDisplay` show the steps live on a terminal and implement `StepTracker` of
`muon.agent.routing`. `build_results_table` and `build_eval_summary` render a run, and
`format_validator_report` renders the summary of `muon validate`. `build_answer_renderable`
renders the answer text of `muon ask`: Markdown on a terminal, raw text otherwise.
"""

import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from rich.box import ROUNDED
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.progress_bar import ProgressBar
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from muon.evaluation.questions import SelectedQuestion
from muon.evaluation.run import (
    GOLD_STEP,
    EvalRun,
    RunRecord,
    RunTotals,
    summarize,
    summarize_sets,
)
from muon.graph_summary import GraphSummary
from muon.ingestion.llm_extraction.mapper import ExtractionState
from muon.ingestion.plan import PlanProgress
from muon.ontology.model import extract_local_name
from muon.validation.report import SweepReport

SPINNER_NAME = "dots"
REFRESH_PER_SECOND = 10
DONE_MARK = Text("✓", style="green")
FAILED_MARK = Text("✗", style="red")
MISSING_CELL = "-"
ERROR_CELL = "error"
TOTAL_LABEL = "total"
GRAPH_LABEL = "graph (all)"
HEADER_STYLE = "bold"

DETAIL_LINES_SHOWN = 5
STAGE_BAR_WIDTH = 30
SECONDS_PER_MINUTE = 60

STDOUT = Console(soft_wrap=True, markup=False, highlight=False, emoji=False)
STDERR = Console(soft_wrap=True, markup=False, highlight=False, emoji=False, stderr=True)


@dataclass(frozen=True)
class StepLine:
    """One step of a run: running while `finished_at` is `None`.

    `total` is `None` for a step that counts nothing.
    """

    name: str
    started_at: float
    finished_at: float | None
    has_failed: bool
    done: int = 0
    total: int | None = None


def format_duration(seconds: float) -> str:
    """Return `42.0 s` under a minute, else `4 min 24 s`."""
    if seconds < SECONDS_PER_MINUTE:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(round(seconds), SECONDS_PER_MINUTE)
    return f"{minutes} min {rest} s"


def estimate_remaining(elapsed: float, done: int, total: int) -> float | None:
    """Return the time left at the average pace so far, `None` before the first item."""
    if done <= 0:
        return None
    return elapsed / done * (total - done)


def build_step_cells(
    line: StepLine, spinner: Spinner, now: float
) -> tuple[RenderableType, Text, Text]:
    """Return the mark (the spinner while running), the name and the elapsed time of `line`."""
    done_mark = FAILED_MARK if line.has_failed else DONE_MARK
    mark = spinner if line.finished_at is None else done_mark
    elapsed = (now if line.finished_at is None else line.finished_at) - line.started_at
    return mark, Text(line.name), Text(format_duration(elapsed))


def render_steps(lines: Sequence[StepLine], spinner: Spinner, now: float) -> Table:
    """Render 1 row per step: the mark (the spinner while running), the name and the time."""
    grid = Table.grid(padding=(0, 0, 0, 1))
    grid.add_column()
    grid.add_column()
    grid.add_column(justify="right")
    for line in lines:
        grid.add_row(*build_step_cells(line, spinner, now))
    return grid


def render_stages(lines: Sequence[StepLine], spinner: Spinner, now: float) -> Table:
    """Render `render_steps` plus a bar, a count and the time left for a counted stage."""
    grid = Table.grid(padding=(0, 0, 0, 1))
    grid.add_column()
    grid.add_column()
    grid.add_column(justify="right")
    grid.add_column()
    grid.add_column(justify="right")
    grid.add_column(justify="right")
    for line in lines:
        cells = build_step_cells(line, spinner, now)
        if line.total is None:
            grid.add_row(*cells)
            continue
        elapsed = (now if line.finished_at is None else line.finished_at) - line.started_at
        remaining = (
            None
            if line.finished_at is not None
            else estimate_remaining(elapsed, line.done, line.total)
        )
        bar = ProgressBar(total=line.total, completed=line.done, width=STAGE_BAR_WIDTH)
        eta = "" if remaining is None else f"eta {format_duration(remaining)}"
        grid.add_row(*cells, bar, Text(f"{line.done}/{line.total}"), Text(eta))
    return grid


def format_stage_line(line: StepLine) -> str:
    """Return the plain line printed when a stage closes off a terminal."""
    finished_at = line.started_at if line.finished_at is None else line.finished_at
    count = "" if line.total is None else f" {line.done}/{line.total}"
    failed = " failed" if line.has_failed else ""
    return f"{line.name}:{count}{failed} in {format_duration(finished_at - line.started_at)}"


class LiveDisplay:
    """The step lines of 1 run in a `Live` area that runs only on a terminal.

    Subclasses set `is_transient` and may override `render`. `Live` calls `render` when it is
    built, so a subclass sets the fields `render` reads before `super().__init__`.
    """

    is_transient = False

    def __init__(self, console: Console) -> None:
        self.entries: list[StepLine] = []
        self.spinner = Spinner(SPINNER_NAME)
        self.live: Live | None = None
        if console.is_terminal:
            self.live = Live(
                console=console,
                get_renderable=self.render,
                transient=self.is_transient,
                refresh_per_second=REFRESH_PER_SECOND,
            )

    def render(self) -> RenderableType:
        return render_steps(self.snapshot(), self.spinner, time.monotonic())

    def snapshot(self) -> tuple[StepLine, ...]:
        """Return a copy that stays valid while the refresh thread renders it."""
        return tuple(self.entries)

    def clear(self) -> None:
        self.entries.clear()

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        """Show `name` as running until the block ends. An exception marks it failed."""
        index = len(self.entries)
        started_at = time.monotonic()
        self.entries.append(StepLine(name, started_at, None, False))
        is_done = False
        try:
            yield
            is_done = True
        finally:
            self.entries[index] = StepLine(name, started_at, time.monotonic(), not is_done)

    def __enter__(self) -> Self:
        if self.live is not None:
            self.live.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self.live is not None:
            self.live.stop()


def build_answer_renderable(text: str, is_terminal: bool) -> RenderableType:
    """Return the answer as `Markdown` on a terminal, so its links are clickable, else as text."""
    return Markdown(text) if is_terminal else Text(text)


class StepDisplay(LiveDisplay):
    """The step list of `muon ask`, left on screen when the run ends."""


def build_results_table(records: Sequence[RunRecord], totals: RunTotals | None) -> Table:
    """One row per record, and a total row when `totals` is given."""
    table = Table(box=ROUNDED)
    table.add_column("id")
    table.add_column("family")
    for name in ("P", "R", "valid", "tools", "calls", "s", "in", "cached", "out", "reason"):
        table.add_column(name, justify="right")
    for record in records:
        score = record.score
        if score is None:
            missing = [MISSING_CELL] * 9
            table.add_row(record.question_id, record.family, *missing[:2], ERROR_CELL, *missing[2:])
            continue
        table.add_row(
            record.question_id,
            record.family,
            f"{score.precision:.2f}",
            f"{score.recall:.2f}",
            "yes" if score.is_citation_valid else "no",
            str(score.tool_calls),
            str(score.model_calls),
            f"{score.latency_seconds:.1f}",
            f"{score.input_tokens:,}",
            f"{score.cached_input_tokens:,}",
            f"{score.output_tokens:,}",
            f"{score.reasoning_tokens:,}",
        )
    if totals is not None:
        answered = totals.question_count - totals.error_count
        table.add_section()
        table.add_row(
            TOTAL_LABEL,
            "",
            f"{totals.mean_precision:.2f}",
            f"{totals.mean_recall:.2f}",
            f"{totals.valid_count}/{answered}",
            str(totals.tool_calls),
            str(totals.model_calls),
            f"{totals.latency_seconds:.1f}",
            f"{totals.input_tokens:,}",
            f"{totals.cached_input_tokens:,}",
            f"{totals.output_tokens:,}",
            f"{totals.reasoning_tokens:,}",
        )
    return table


def describe_set_totals(name: str, totals: RunTotals) -> str:
    return (
        f"{name}: {totals.question_count} questions, precision {totals.mean_precision:.2f}, "
        f"recall {totals.mean_recall:.2f}, errors {totals.error_count}"
    )


def build_eval_summary(run: EvalRun) -> Group:
    """The results table with totals, then the errors and the reason a run stopped early."""
    totals = summarize(run.records)
    parts: list[RenderableType] = [build_results_table(run.records, totals)]
    set_totals = summarize_sets(run)
    if len(set_totals) > 1:
        parts.extend(Text(describe_set_totals(name, item)) for name, item in set_totals.items())
    if totals.error_count:
        parts.append(Text(f"errors: {totals.error_count}"))
        parts.extend(
            Text(f"{record.question_id}: {record.error}")
            for record in run.records
            if record.score is None
        )
    if run.stop is not None:
        parts.append(Text(f"stopped: {run.stop}"))
    return Group(*parts)


class EvalDisplay(LiveDisplay):
    """The finished rows and the current question of `muon eval`. The area clears at the end."""

    is_transient = True

    def __init__(self, console: Console, questions: Sequence[SelectedQuestion]) -> None:
        self.questions = tuple(questions)
        self.records: list[RunRecord] = []
        super().__init__(console)

    def render(self) -> Group:
        lines = self.snapshot()
        parts: list[RenderableType] = [build_results_table(tuple(self.records), None)]
        question_lines = [line for line in lines if line.name != GOLD_STEP]
        position = len(self.records)
        if question_lines and position < len(self.questions):
            header = (
                f"{self.questions[position].question.id} ({position + 1}/{len(self.questions)})"
            )
            parts.append(Text(header, style=HEADER_STYLE))
        parts.append(render_steps(question_lines or lines, self.spinner, time.monotonic()))
        return Group(*parts)

    def handle_result(self, record: RunRecord) -> None:
        self.records.append(record)
        self.clear()


class StageDisplay(LiveDisplay):
    """The stages of `muon ingest` and `muon apply`, with a bar for a counted stage.

    Off a terminal each stage prints 1 plain line when it closes.
    """

    def __init__(self, console: Console) -> None:
        self.console = console
        super().__init__(console)

    def render(self) -> RenderableType:
        return render_stages(self.snapshot(), self.spinner, time.monotonic())

    def handle_progress(self, progress: PlanProgress) -> None:
        now = time.monotonic()
        if self.entries and self.entries[-1].name == progress.stage:
            started_at = self.entries[-1].started_at
        else:
            self.finish(has_failed=False)
            started_at = now
            self.entries.append(StepLine(progress.stage, started_at, None, False))
        self.entries[-1] = StepLine(
            progress.stage, started_at, None, False, progress.done, progress.total
        )

    def finish(self, has_failed: bool) -> None:
        """Close the open stage. It does nothing when no stage is open."""
        if not self.entries or self.entries[-1].finished_at is not None:
            return
        last = self.entries[-1]
        closed = StepLine(
            last.name, last.started_at, time.monotonic(), has_failed, last.done, last.total
        )
        self.entries[-1] = closed
        if self.live is None:
            self.console.print(format_stage_line(closed))

    def __exit__(self, *exc_info: object) -> None:
        self.finish(has_failed=exc_info[0] is not None)
        super().__exit__(*exc_info)


def build_summary_table(summary: GraphSummary) -> Table:
    """One row per universe, a total row and the row of the whole graph."""
    table = Table(title="muon graph", box=ROUNDED)
    table.add_column("universe")
    for name in ("nodes", "relationships", "node labels", "relationship types"):
        table.add_column(name, justify="right")
    for item in summary.universes:
        table.add_row(
            item.prefix,
            f"{item.node_count:,}",
            f"{item.relationship_count:,}",
            str(len(item.census.labels)),
            str(len(item.census.relationship_types)),
        )
    table.add_section()
    table.add_row(
        TOTAL_LABEL,
        f"{sum(item.node_count for item in summary.universes):,}",
        f"{sum(item.relationship_count for item in summary.universes):,}",
        "",
        "",
    )
    table.add_row(GRAPH_LABEL, f"{summary.node_count:,}", f"{summary.relationship_count:,}", "", "")
    return table


def build_name_count_table(title: str, counts: Mapping[str, Mapping[str, int]]) -> Table:
    """One row per name and one column per universe, from `counts[universe][name]`."""
    table = Table(title=title, box=ROUNDED)
    table.add_column("name")
    for prefix in counts:
        table.add_column(prefix, justify="right")
    for name in sorted({name for by_name in counts.values() for name in by_name}):
        table.add_row(name, *(f"{by_name.get(name, 0):,}" for by_name in counts.values()))
    return table


def build_summary_detail_tables(summary: GraphSummary) -> tuple[Table, Table]:
    """The node label table and the relationship type table of `muon summary --labels`."""
    labels = {item.prefix: item.census.labels for item in summary.universes}
    types = {item.prefix: item.census.relationship_types for item in summary.universes}
    return (
        build_name_count_table("nodes per label", labels),
        build_name_count_table("relationships per type", types),
    )


class ExtractDisplay(LiveDisplay):
    """The progress of `muon extract` on 1 line: inputs done of total and counts per state."""

    def __init__(self, console: Console) -> None:
        self.console = console
        self.total = 0
        self.states: tuple[str, ...] = ()
        super().__init__(console)

    def render(self) -> RenderableType:
        states = self.states
        counts = ", ".join(f"{state} {count}" for state, count in sorted(Counter(states).items()))
        return Text(f"{len(states)}/{self.total} inputs  {counts}".rstrip())

    def start(self, total: int) -> None:
        self.total = total
        self.states = ()

    def advance(self, key: str, state: ExtractionState) -> None:
        self.states = (*self.states, state.value)

    def prompt(self, question: str) -> str:
        """Ask `question` with the live area paused. End of input gives an empty answer."""
        if self.live is not None:
            self.live.stop()
        try:
            return self.console.input(question)
        except EOFError:
            return ""
        finally:
            if self.live is not None:
                self.live.start()


def format_validator_report(title: str, report: SweepReport, report_path: Path) -> Table:
    """One row per sweep check with its count and details; `report_path` is the caption.

    The label set and edge typing counts are findings. The other counts are nodes.
    """
    table = Table(title=title, caption=f"report: {report_path}", box=ROUNDED)
    table.add_column("check")
    table.add_column("count", justify="right")
    table.add_column("details")
    label_set_lines = [
        f"{'+'.join(finding.labels) or 'no ontology label'}: {finding.count} nodes "
        f"({', '.join(finding.sample_ids)})"
        for finding in report.label_sets
    ]
    edge_typing_lines = [
        f"{finding.relationship_type} {finding.end}: {finding.count} relationships "
        f"({', '.join(finding.sample_ids)})"
        for finding in report.edge_typing
    ]
    stub_lines = [f"{label} {len(ids)}" for label, ids in report.stubs.items()]
    orphan_lines = [
        f"{extract_local_name(node.class_iri)} {node.id}" for node in report.orphan_stubs
    ]
    missing_lines = [
        f"{extract_local_name(node.class_iri)} {node.id}" for node in report.missing_abox
    ]
    stub_total = sum(len(ids) for ids in report.stubs.values())
    rows = (
        ("label sets (L1)", len(report.label_sets), label_set_lines),
        ("edge typing (T1)", len(report.edge_typing), edge_typing_lines),
        ("missing A-Box nodes", len(report.missing_abox), missing_lines),
        ("stubs", stub_total, stub_lines),
        ("orphan stubs", len(report.orphan_stubs), orphan_lines),
    )
    for name, count, lines in rows:
        table.add_row(name, str(count), limit_lines(lines))
    return table


def limit_lines(lines: Sequence[str]) -> str:
    """Join the first `DETAIL_LINES_SHOWN` lines and count the rest."""
    shown = list(lines[:DETAIL_LINES_SHOWN])
    hidden = len(lines) - len(shown)
    if hidden > 0:
        shown.append(f"and {hidden} more")
    return "\n".join(shown)
