from collections.abc import Sequence
from pathlib import Path

import pytest

from muon.evaluation.eval_scores import ScoredNode, compare_nodes, score_answer
from muon.evaluation.owners import READ_END_OWNERS
from muon.evaluation.questions import EvalError, EvalQuestion
from muon.evaluation.rescore import render_rescore, rescore_run
from muon.evaluation.run import EvalRun, RunRecord, write_run
from muon.retrieval.evidence import NodeKey
from tests.unit.evaluation.fakes import (
    build_ask_result,
    build_chunk_key,
    build_owner_row,
    build_run_meta,
    build_run_record,
    build_widget_key,
)
from tests.unit.retrieval.fakes import QueryGraphClient
from tests.unit.retrieval.scope import build_toy_scope

GOLD = [ScoredNode(key=build_widget_key("a"), name="a")]


def build_question(question_id: str) -> EvalQuestion:
    return EvalQuestion(
        id=question_id, family="S1", question="Q?", reference="A.", gold_query="RETURN 1"
    )


def build_record(question_id: str, cited_keys: Sequence[NodeKey]) -> RunRecord:
    """A stored record whose score counts every cited node as itself."""
    result = build_ask_result(cited_keys=cited_keys)
    comparison = compare_nodes(result, GOLD)
    return build_run_record(build_question(question_id)).model_copy(
        update={
            "result": result,
            "comparison": comparison,
            "score": score_answer(result, comparison),
        }
    )


async def test_a_stored_run_is_scored_again_and_not_changed(tmp_path: Path) -> None:
    records = (
        build_record("Q01", [build_chunk_key("c1")]),
        build_record("Q02", [build_chunk_key("gone")]),
        build_record("Q03", [build_widget_key("a")]),
        build_run_record(build_question("Q04"), error="boom"),
    )
    folder = write_run(EvalRun(meta=build_run_meta(), records=records, stop=None), tmp_path / "out")
    before = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    client = QueryGraphClient(
        {
            READ_END_OWNERS: lambda parameters: [
                build_owner_row(node_id, "a") for node_id in parameters["ids"] if node_id == "c1"
            ]
        }
    )

    rescored = await rescore_run(folder, await build_toy_scope(tmp_path), client)

    scores = [
        None if question.new is None else (question.new.precision, question.new.recall)
        for question in rescored
    ]
    assert scores == [(1.0, 1.0), None, (1.0, 1.0)]
    assert rescored[1].missing == (build_chunk_key("gone"),)
    assert render_rescore(rescored).splitlines() == [
        "general: 2 of 3 questions scored again",
        "  precision, recall: 0.500, 0.500 -> 1.000, 1.000",
        "Q01: 0.000, 0.000 -> 1.000, 1.000",
        "Q02: not scored again, not in the graph: gone",
    ]
    assert {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()} == before


async def test_a_folder_with_no_answer_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(EvalError, match="no stored answer"):
        await rescore_run(tmp_path, await build_toy_scope(tmp_path), QueryGraphClient({}))
