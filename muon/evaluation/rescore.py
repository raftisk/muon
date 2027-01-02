"""Scores the stored answers of an eval run again with the scoring of today.

It calls no model and writes nothing: the run folder stays the record. The gold nodes are
those the run stored. A question is not scored again when the graph no longer holds a node
whose owner the score needs.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from muon.agent.routing import UniverseScope
from muon.evaluation.eval_scores import (
    QuestionScore,
    compare_nodes,
    list_unmatched,
    score_answer,
)
from muon.evaluation.owners import find_owners
from muon.evaluation.questions import EvalError
from muon.evaluation.run import ANSWERS_DIR_NAME, JSON_SUFFIX, RunRecord
from muon.graph import GraphClient
from muon.retrieval.evidence import NodeKey


@dataclass(frozen=True)
class RescoredQuestion:
    """The stored score and the new one, or no `new` when nodes are `missing`."""

    question_id: str
    set_name: str
    old: QuestionScore
    new: QuestionScore | None
    missing: tuple[NodeKey, ...]


async def rescore_run(
    folder: Path, scope: UniverseScope, client: GraphClient
) -> tuple[RescoredQuestion, ...]:
    """Score every answered question of the run in `folder` again, in question id order."""
    paths = sorted((folder / ANSWERS_DIR_NAME).glob(f"*{JSON_SUFFIX}"))
    if not paths:
        raise EvalError(f"{folder} holds no stored answer")
    rescored = []
    for path in paths:
        record = RunRecord.model_validate_json(path.read_text(encoding="utf-8"))
        result, stored, old = record.result, record.comparison, record.score
        if result is None or stored is None or old is None:
            continue
        lookup = await find_owners(list_unmatched(result, stored.gold), scope, client)
        new = None
        if not lookup.missing:
            new = score_answer(result, compare_nodes(result, stored.gold, lookup.owners))
        missing = tuple(sorted(lookup.missing, key=lambda key: (key.label, key.id)))
        rescored.append(RescoredQuestion(record.question_id, record.set_name, old, new, missing))
    return tuple(rescored)


def render_rescore(questions: Sequence[RescoredQuestion]) -> str:
    """The means per set over the questions scored again, then 1 line per changed question
    and 1 per question that could not be scored again."""
    lines = []
    for set_name in dict.fromkeys(question.set_name for question in questions):
        in_set = [question for question in questions if question.set_name == set_name]
        pairs = [(question.old, question.new) for question in in_set if question.new is not None]
        lines.append(f"{set_name}: {len(pairs)} of {len(in_set)} questions scored again")
        if pairs:
            old_means = format_means([old for old, _ in pairs])
            new_means = format_means([new for _, new in pairs])
            lines.append(f"  precision, recall: {old_means} -> {new_means}")
    for question in questions:
        if question.new is None:
            ids = ", ".join(key.id for key in question.missing)
            lines.append(f"{question.question_id}: not scored again, not in the graph: {ids}")
        elif format_means([question.old]) != format_means([question.new]):
            lines.append(
                f"{question.question_id}: {format_means([question.old])} -> "
                f"{format_means([question.new])}"
            )
    return "\n".join(lines)


def format_means(scores: Sequence[QuestionScore]) -> str:
    precision = sum(score.precision for score in scores) / len(scores)
    recall = sum(score.recall for score in scores) / len(scores)
    return f"{precision:.3f}, {recall:.3f}"
