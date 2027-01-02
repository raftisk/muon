"""The Markdown reports of a job folder: 1 per run and the evaluation against the gold set.

Map: `summarize_run` sums the artifacts of a run, `render_run_report` writes the text and
`write_run_report` stores it under `runs/`. The lists
to review come first, then 1 section per item. `render_score_summary` gives the lines of a
`GoldScore`, and `write_evaluation` stores them with each owner's records in `evaluation.md`,
which holds no time, so equal inputs give equal files.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from muon.files import write_text_atomically
from muon.ingestion.batch import EdgeRecord, NodeRef, PropertyValue
from muon.ingestion.llm_extraction.draft import PROPOSALS_FIELD, UNMODELLED_FIELD
from muon.ingestion.llm_extraction.gold import (
    DraftedRecord,
    Fact,
    GoldBar,
    GoldRecord,
    GoldScore,
    OwnerScore,
    Ratio,
    RecordMatch,
)
from muon.ingestion.llm_extraction.job import MappedRecord
from muon.ingestion.llm_extraction.mapper import EXTRACTED_BY, KEPT_ONCE_CAUSE, ExtractionState
from muon.ingestion.llm_extraction.record_checks import find_overlaps, list_unknown_numbers
from muon.ingestion.llm_extraction.store import Artifact, ArtifactUsage, add_usage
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
NO_COST_MESSAGE = "not reported"
HOST_KEY = "provider"
EVALUATION_FILE_NAME = "evaluation.md"
NO_VALUE = "n/a"
NO_BAR_MESSAGE = "no bar set"
QUOTE_KEY = "quote"
NO_UNMODELLED_LINE = "- the gold set expects an unmodelled fact, the answer lists none"


@dataclass(frozen=True)
class RunSummary:
    """The items of 1 run.

    `cost` sums the reported costs, and is `None` when no answer has one. `without_cost` counts
    the answers with none. A call that gave no answer is not counted.
    """

    states: Mapping[str, int]
    tokens: ArtifactUsage
    cost: float | None
    without_cost: int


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

    universe: str
    job: str
    model: str
    reasoning: str
    prompt_label: str
    started_at: datetime
    artifacts: Sequence[Artifact]
    summary: RunSummary
    folder: FolderCounts
    score: GoldScore | None = None
    # The job's version edge and detail fields, which the record checks compare by.
    version_field: str | None = None
    detail_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvaluationInput:
    job: str
    model: str
    reasoning: str
    prompt_label: str
    score: GoldScore


def summarize_run(artifacts: Sequence[Artifact]) -> RunSummary:
    """Sum the states, tokens and cost of the artifacts."""
    counts = Counter(artifact.state for artifact in artifacts)
    costs = [artifact.cost for artifact in artifacts if artifact.cost is not None]
    return RunSummary(
        states={state.value: counts[state] for state in STATE_ORDER},
        tokens=add_usage([artifact.usage for artifact in artifacts]),
        cost=sum(costs) if costs else None,
        without_cost=sum(
            artifact.response is not None and artifact.cost is None for artifact in artifacts
        ),
    )


def format_cost(summary: RunSummary) -> str:
    if summary.cost is None:
        return NO_COST_MESSAGE
    cost = f"{summary.cost:.4f}"
    if not summary.without_cost:
        return cost
    return f"{cost} ({summary.without_cost} answers report no cost)"


def list_hosts(artifacts: Sequence[Artifact]) -> tuple[str, ...]:
    """Return the hosts that answered, for a provider that names them."""
    hosts = {(artifact.response or {}).get(HOST_KEY) for artifact in artifacts}
    return tuple(sorted(host for host in hosts if isinstance(host, str) and host))


def render_run_report(report: RunReportInput) -> str:
    ordered = sorted(
        report.artifacts,
        key=lambda artifact: (STATE_ORDER.index(artifact.state), artifact.key),
    )
    sections = [
        render_header(report),
        *render_review(sorted(report.artifacts, key=lambda artifact: artifact.key), report),
        *(render_item(artifact) for artifact in ordered),
        *([] if report.score is None else [render_gold_section(report.score)]),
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
    hosts = list_hosts(report.artifacts)
    states = "\n".join(f"| {state} | {count} |" for state, count in summary.states.items())
    return "\n\n".join(
        [
            f"# Extraction run {report.started_at.strftime(RUN_ID_TIME_FORMAT)}",
            f"Universe {report.universe}, entry {report.job}, model {report.model}, "
            f"reasoning {report.reasoning}, prompt {report.prompt_label}, mode {modes}.",
            *([f"Hosts: {', '.join(hosts)}."] if hosts else []),
            f"| State | Items |\n|---|---|\n{states}",
            f"Tokens: {tokens.input_tokens} input ({tokens.cached_input_tokens} cached), "
            f"{tokens.output_tokens} output ({tokens.reasoning_tokens} reasoning). "
            f"Cost: {format_cost(summary)}.",
        ]
    )


def render_review(artifacts: Sequence[Artifact], report: RunReportInput) -> list[str]:
    """Return the lists a person checks after a run. A list with no line is left out."""
    proposals = sorted(
        ((artifact, entry) for artifact in artifacts for entry in list_proposals(artifact)),
        key=lambda pair: (pair[1]["change"], pair[1]["name"]),
    )
    lists = {
        "Proposals": [
            render_for_owner(artifact, render_proposal(entry)) for artifact, entry in proposals
        ],
        "Unmodelled facts with no proposal": [
            render_for_owner(artifact, render_quoted(entry["missing"], entry[QUOTE_KEY]))
            for artifact in artifacts
            for entry in find_unproposed(artifact)
        ],
        "Empty answers": [
            f"- {describe_node(artifact.owner)}"
            for artifact in artifacts
            if artifact.state is ExtractionState.STAYS_IN_TEXT and not list_unmodelled(artifact)
        ],
        "Quotes not in the text": [
            f'- {describe_node(artifact.owner)}: "{quote}"'
            for artifact in artifacts
            for quote in find_unmatched_quotes(artifact)
        ],
        "Names with an unknown number": [
            render_for_owner(artifact, render_unknown_numbers(record, numbers))
            for artifact in artifacts
            for record in artifact.records
            if (numbers := list_unknown_numbers(record))
        ],
        # A model that repeats itself often lists targets the text does not name.
        "Lists with a repeated target": [
            render_for_owner(artifact, f"{note.class_name}.{note.field} `{note.value}`")
            for artifact in artifacts
            for note in artifact.notes
            if note.cause == KEPT_ONCE_CAUSE
        ],
        "Records that hold at the same time and differ only in details": [
            render_for_owner(artifact, f"`{first}` and `{second}`")
            for artifact in artifacts
            for first, second in find_overlaps(
                artifact.records, report.version_field, report.detail_fields
            )
        ],
    }
    return [f"## {title}\n\n" + "\n".join(lines) for title, lines in lists.items() if lines]


def render_unknown_numbers(record: MappedRecord, numbers: Sequence[str]) -> str:
    return f'`{record.node.id}` "{record.node.name}": {", ".join(numbers)}'


def render_for_owner(artifact: Artifact, line: str) -> str:
    return f"- {describe_node(artifact.owner)}: {line.removeprefix('- ')}"


def list_unmodelled(artifact: Artifact) -> Sequence[Mapping[str, str]]:
    entries: Sequence[Mapping[str, str]] = (artifact.draft or {}).get(UNMODELLED_FIELD, ())
    return entries


def list_proposals(artifact: Artifact) -> Sequence[Mapping[str, str]]:
    entries: Sequence[Mapping[str, str]] = (artifact.draft or {}).get(PROPOSALS_FIELD, ())
    return entries


def find_unproposed(artifact: Artifact) -> list[Mapping[str, str]]:
    """Return the unmodelled facts whose quote no proposal of the same answer has."""
    proposed = {join_lines(entry[QUOTE_KEY]) for entry in list_proposals(artifact)}
    return [
        entry for entry in list_unmodelled(artifact) if join_lines(entry[QUOTE_KEY]) not in proposed
    ]


def find_unmatched_quotes(artifact: Artifact) -> tuple[str, ...]:
    """Return the quotes of the draft that the user message does not hold.

    Runs of whitespace count as 1 space, and a quote is returned once.
    """
    if artifact.draft is None or not artifact.messages:
        return ()
    text = join_lines(str(artifact.messages[-1]["content"]))
    quotes = (
        join_lines(entry[QUOTE_KEY]) for entries in artifact.draft.values() for entry in entries
    )
    return tuple(dict.fromkeys(quote for quote in quotes if quote not in text))


def render_item(artifact: Artifact) -> str:
    """Return the section of 1 item. A part with nothing to show is left out."""
    head = [f"Owner: {describe_node(artifact.owner)}."]
    if artifact.failure is not None:
        head.append(f"Failure: {join_lines(artifact.failure)}")
    parts = {
        "Records": [render_record(record) for record in artifact.records],
        "Dropped": [
            f'- {note.class_name}.{note.field} "{join_lines(note.value)}": {note.cause}'
            for note in artifact.notes
        ],
        "Unmodelled": [
            render_quoted(entry["missing"], entry["quote"]) for entry in list_unmodelled(artifact)
        ],
        "Proposals": [render_proposal(entry) for entry in list_proposals(artifact)],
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


def render_proposal(entry: Mapping[str, str]) -> str:
    return render_quoted(f"{entry['change']} `{entry['name']}`: {entry['reason']}", entry["quote"])


def render_quoted(text: str, quote: str) -> str:
    return f'- {join_lines(text).removesuffix(".")}. Quote: "{join_lines(quote)}"'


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


def render_gold_section(score: GoldScore) -> str:
    return f"## Gold\n\n{render_summary_block(score)}"


def render_summary_block(score: GoldScore) -> str:
    lines = "\n".join(render_score_summary(score))
    return f"```text\n{lines}\n```"


def render_score_summary(score: GoldScore) -> list[str]:
    """Return the owner counts, the numbers and the bar result."""
    total = len(score.owners) + len(score.waiting) + len(score.without_input)
    head = f"gold: {len(score.owners)} of {total} owners scored"
    if score.waiting:
        head = f"{head}, {len(score.waiting)} with no answer yet"
    if score.without_input:
        head = f"{head}, {len(score.without_input)} with no input"
    scope_names = ", ".join(score.scope_fields) or "scope fields"
    numbers = [
        ("precision", score.precision, "written records are right"),
        ("recall", score.recall, "gold records are found"),
        ("coverage", score.coverage, "gold facts are found"),
        ("scope", score.scope, f"right records have the right {scope_names}"),
    ]
    if score.unmodelled.total:
        meaning = "owners that need an unmodelled fact list 1"
        numbers.append(("unmodelled", score.unmodelled, meaning))
    lines = [
        f"  {name} {format_ratio(ratio)} ({ratio.count} of {ratio.total} {meaning})"
        for name, ratio, meaning in numbers
    ]
    return [head, *lines, f"  {render_bar(score)}"]


def format_ratio(ratio: Ratio) -> str:
    return NO_VALUE if ratio.value is None else f"{ratio.value:.2f}"


def render_bar(score: GoldScore) -> str:
    bar = score.bar or GoldBar()
    judged = [
        ("precision", score.precision, bar.precision),
        ("recall", score.recall, bar.recall),
        ("scope", score.scope, bar.scope),
    ]
    verdicts = [
        f"{name} {judge_ratio(ratio, mark)} ({mark:.2f})"
        for name, ratio, mark in judged
        if mark is not None
    ]
    return f"bar: {', '.join(verdicts)}" if verdicts else NO_BAR_MESSAGE


def judge_ratio(ratio: Ratio, mark: float) -> str:
    if ratio.value is None:
        return NO_VALUE
    return "pass" if ratio.value >= mark else "fail"


def render_evaluation(report: EvaluationInput) -> str:
    """Return the score, the owners with errors, the others in 1 line each and the unscored."""
    score = report.score
    sections = [
        "# Gold evaluation",
        f"Job {report.job}, model {report.model}, reasoning {report.reasoning}, "
        f"prompt {report.prompt_label}.",
        render_summary_block(score),
        *(render_owner(owner) for owner in score.owners if owner.has_errors),
    ]
    clean = [render_clean_owner(owner) for owner in score.owners if not owner.has_errors]
    if clean:
        sections.append("## Owners without errors\n\n" + "\n".join(clean))
    unscored = [
        f"{title}: {', '.join(owner_ids)}."
        for title, owner_ids in (
            ("No answer yet", score.waiting),
            ("No input", score.without_input),
        )
        if owner_ids
    ]
    if unscored:
        sections.append("## Not scored\n\n" + "\n".join(unscored))
    return "\n\n".join(sections) + "\n"


def write_evaluation(folder: Path, report: EvaluationInput) -> Path:
    path = folder / EVALUATION_FILE_NAME
    write_text_atomically(path, render_evaluation(report))
    return path


def describe_states(owner: OwnerScore) -> str:
    return ", ".join(f"`{key}` {state}" for key, state in owner.states)


def render_owner(owner: OwnerScore) -> str:
    """Return the section of 1 owner. A part with nothing to show is left out."""
    parts = {
        "Right": [render_match(match) for match in owner.matches if match.is_right],
        "Wrong": [render_match(match) for match in owner.matches if not match.is_right],
        "Missing": [render_gold_record(record) for record in owner.missing],
        "Extra": [render_drafted_record(record) for record in owner.extra],
        "Unmodelled": [NO_UNMODELLED_LINE] if owner.is_unmodelled_found is False else [],
    }
    return "\n\n".join(
        [
            f"## {owner.id}",
            f"Inputs: {describe_states(owner)}.",
            *(f"{title}:\n" + "\n".join(lines) for title, lines in parts.items() if lines),
        ]
    )


def render_clean_owner(owner: OwnerScore) -> str:
    texts = [line for match in owner.matches for line in list_free_texts(match)]
    line = f"- {owner.id}: {describe_states(owner)}, right records {len(owner.matches)}"
    return "; ".join([line, *texts])


def render_match(match: RecordMatch) -> str:
    lines = [*list_differences(match), *list_free_texts(match)]
    return "\n".join([render_drafted_record(match.drafted), *(f"  - {line}" for line in lines)])


def render_drafted_record(record: DraftedRecord) -> str:
    facts = describe_facts((*record.facts, *record.scope_facts))
    return f"- {describe_node(record.node)}: {facts}"


def render_gold_record(record: GoldRecord) -> str:
    facts = [
        f"{describe_fact(gold.fact)} (optional)" if gold.is_optional else describe_fact(gold.fact)
        for gold in record.facts
    ]
    facts += [describe_fact(fact) for fact in record.scope_facts]
    return f"- {extract_local_name(record.class_iri)}: {', '.join(facts)}"


def list_differences(match: RecordMatch) -> list[str]:
    """Return 1 line per field where the draft and the gold record disagree."""
    expected = (*match.missing, *match.missing_scope)
    drafted = (*match.extra, *match.extra_scope)
    optional = {gold.fact.term_iri for gold in match.gold.facts if gold.is_optional}
    lines = []
    for term_iri in dict.fromkeys(fact.term_iri for fact in (*expected, *drafted)):
        wanted = describe_targets(fact for fact in expected if fact.term_iri == term_iri)
        written = describe_targets(fact for fact in drafted if fact.term_iri == term_iri)
        if wanted and written:
            alternative = " or nothing" if term_iri in optional else ""
            cause = f"expected {wanted}{alternative}, drafted {written}"
        else:
            cause = f"missing {wanted}" if wanted else f"extra {written}"
        lines.append(f"{extract_local_name(term_iri)}: {cause}")
    return lines


def list_free_texts(match: RecordMatch) -> list[str]:
    """Return both texts of every free text field the 2 records share."""
    written = {fact.term_iri: fact for fact in match.drafted.facts}
    return [
        f"{extract_local_name(gold.fact.term_iri)}: gold "
        f'"{describe_target(gold.fact)}", drafted "{describe_target(written[gold.fact.term_iri])}"'
        for gold in match.gold.facts
        if gold.is_free_text and gold.fact.term_iri in written
    ]


def describe_facts(facts: Iterable[Fact]) -> str:
    return ", ".join(describe_fact(fact) for fact in facts)


def describe_fact(fact: Fact) -> str:
    return f"{extract_local_name(fact.term_iri)} {describe_target(fact)}"


def describe_targets(facts: Iterable[Fact]) -> str:
    return " and ".join(describe_target(fact) for fact in facts)


def describe_target(fact: Fact) -> str:
    """Return the value of a property fact, or the node and edge values of an edge fact."""
    if fact.target is None:
        return join_lines(str(fact.value))
    values = describe_values(fact.properties)
    node = describe_node(fact.target)
    return f"{node} ({values})" if values else node


def describe_node(node: NodeRef) -> str:
    return f"{extract_local_name(node.class_iri)} `{node.id}`"


def describe_values(values: Mapping[str, PropertyValue]) -> str:
    return ", ".join(f"{name} {value}" for name, value in values.items())


def join_lines(text: str) -> str:
    """Return the text on 1 line, so it stays inside its list entry."""
    return " ".join(text.split())
