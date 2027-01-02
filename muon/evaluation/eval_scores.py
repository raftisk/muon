"""Gold resolution and scoring of 1 answer, with no model call.

Map: `resolve_gold` runs the gold query of a question through the same guardrails as the
agent's own queries and returns the nodes of its graph slice. `compare_nodes` sets the
nodes an answer cites against the gold nodes. `score_answer` turns that comparison and the
`AskStats` of the answer into the numbers of `QuestionScore`. A node counts as cited when a
handle names it or when it sits in the rows of an evidence item the answer prints in full.
A cited node that is not gold counts as its owner, when it has one: `owners.py` finds it.
"""

from collections.abc import Iterable, Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from muon.agent.events import AskResult
from muon.agent.routing import UniverseScope
from muon.evaluation.questions import EvalError, EvalQuestion
from muon.graph import GraphClient
from muon.retrieval.cypher import CallDescription, run_checked_query
from muon.retrieval.evidence import EvidenceBundle, EvidenceStatus, NodeKey

GOLD_EVIDENCE_ID = "gold"


class ScoredModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ScoredNode(ScoredModel):
    """A graph node by key, with its name when an evidence slice holds it."""

    key: NodeKey
    name: str | None


class NodeComparison(ScoredModel):
    """The nodes an answer counts as citing and the gold nodes, with the nodes only 1 side
    holds."""

    cited: tuple[ScoredNode, ...]
    gold: tuple[ScoredNode, ...]
    missed: tuple[ScoredNode, ...]
    extra: tuple[ScoredNode, ...]


class QuestionScore(ScoredModel):
    """The metrics of 1 answer. Tokens and counters come from its `AskStats`."""

    precision: float
    recall: float
    is_citation_valid: bool
    tool_calls: int
    cypher_calls: int
    latency_seconds: float
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    model_calls: int


def sort_nodes(nodes: Iterable[ScoredNode]) -> tuple[ScoredNode, ...]:
    return tuple(sorted(nodes, key=lambda node: (node.key.label, node.key.id)))


async def resolve_gold(
    question: EvalQuestion, scope: UniverseScope, client: GraphClient
) -> tuple[ScoredNode, ...]:
    """Run the gold query of `question` and return the nodes of its result, sorted by key.

    Raises `EvalError` when the query is rejected or fails, returns no rows, or returns
    rows without a node. A question with `has_empty_gold` returns `()` for no rows and raises
    when the query returns any.
    """
    call = CallDescription(
        GOLD_EVIDENCE_ID, question.gold_query, f"gold nodes of {question.id}", is_final=False
    )
    evidence = await run_checked_query(call, scope, client)
    prefix = f"Gold query of {question.id}"
    if evidence.status in (EvidenceStatus.REJECTED, EvidenceStatus.FAILED):
        raise EvalError(f"{prefix} is {evidence.status}: {evidence.message}")
    if evidence.status is EvidenceStatus.EMPTY and question.has_empty_gold:
        return ()
    if evidence.status is EvidenceStatus.EMPTY:
        raise EvalError(f"{prefix} returned no rows")
    if question.has_empty_gold:
        raise EvalError(f"{prefix} returned rows, but the question sets has_empty_gold")
    if not evidence.graph_slice.nodes:
        raise EvalError(f"{prefix} returned rows with no node; return the nodes themselves")
    return sort_nodes(
        ScoredNode(key=node.key, name=node.name) for node in evidence.graph_slice.nodes
    )


def find_name(key: NodeKey, bundle: EvidenceBundle) -> str | None:
    for item in bundle.items:
        node = item.graph_slice.find_node(key)
        if node is not None:
            return node.name
    return None


def collect_cited(result: AskResult) -> dict[NodeKey, ScoredNode]:
    """Return the cited nodes by key: the handle nodes plus the nodes of the cited tables."""
    cited_handles, bundle = result.answer.cited, result.bundle
    cited: dict[NodeKey, ScoredNode] = {}
    for key in cited_handles.node_keys:
        cited[key] = ScoredNode(key=key, name=find_name(key, bundle))
    for evidence_id in cited_handles.table_ids:
        item = bundle.get(evidence_id)
        if item is None:
            continue
        for node in item.graph_slice.nodes:
            cited[node.key] = ScoredNode(key=node.key, name=node.name)
    return cited


def list_unmatched(result: AskResult, gold: Sequence[ScoredNode]) -> tuple[NodeKey, ...]:
    """Return the keys that `result` cites and the gold set lacks."""
    gold_keys = {node.key for node in gold}
    return tuple(key for key in collect_cited(result) if key not in gold_keys)


def compare_nodes(
    result: AskResult,
    gold: Sequence[ScoredNode],
    owners: Mapping[NodeKey, tuple[ScoredNode, ...]] | None = None,
) -> NodeComparison:
    """Compare the nodes `result` cites with the gold nodes, by key.

    A cited node that is not gold counts as its `owners`, and as itself when it has none.
    Each node counts once.
    """
    gold_nodes = {node.key: node for node in gold}
    cited: dict[NodeKey, ScoredNode] = {}
    for key, node in collect_cited(result).items():
        counted = (node,) if key in gold_nodes else (owners or {}).get(key, (node,))
        cited.update({each.key: each for each in counted})
    return NodeComparison(
        cited=sort_nodes(cited.values()),
        gold=sort_nodes(gold_nodes.values()),
        missed=sort_nodes(node for key, node in gold_nodes.items() if key not in cited),
        extra=sort_nodes(node for key, node in cited.items() if key not in gold_nodes),
    )


def compute_precision(comparison: NodeComparison) -> float:
    """Return the share of counted nodes that are gold.

    Citing nothing scores 1 against an empty gold set and 0 against a non-empty one.
    """
    if not comparison.cited:
        return 0.0 if comparison.gold else 1.0
    return (len(comparison.cited) - len(comparison.extra)) / len(comparison.cited)


def compute_recall(comparison: NodeComparison) -> float:
    """Return the share of gold nodes that are cited; an empty gold set scores 1."""
    if not comparison.gold:
        return 1.0
    return (len(comparison.gold) - len(comparison.missed)) / len(comparison.gold)


def score_answer(result: AskResult, comparison: NodeComparison) -> QuestionScore:
    """Score `result`: precision and recall from `comparison`, the rest from its stats.

    The citation is valid when the answer has no warning.
    """
    stats = result.stats
    return QuestionScore(
        precision=compute_precision(comparison),
        recall=compute_recall(comparison),
        is_citation_valid=not result.answer.warnings,
        tool_calls=stats.tool_calls,
        cypher_calls=stats.cypher_calls,
        latency_seconds=stats.total_latency_seconds,
        input_tokens=sum(step.input_tokens for step in stats.steps),
        cached_input_tokens=sum(step.cached_input_tokens for step in stats.steps),
        output_tokens=sum(step.output_tokens for step in stats.steps),
        reasoning_tokens=sum(step.reasoning_tokens for step in stats.steps),
        model_calls=sum(step.model_calls for step in stats.steps),
    )
