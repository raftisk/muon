import json
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from muon.agent.ask import AskRequest
from muon.agent.events import AnswerFinished, AskEvent, AskResult
from muon.agent.routing import AgentRuntime
from muon.config import AgentSettings, ModelChoice, Settings, load_agent_settings
from muon.evaluation.eval_scores import compare_nodes, score_answer
from muon.evaluation.owners import READ_END_OWNERS
from muon.evaluation.questions import EvalError, EvalSet, load_eval_sets, select_questions
from muon.evaluation.run import (
    GOLD_STEP,
    EvalRequest,
    EvalRun,
    RunRecord,
    RunStatus,
    run_eval,
    summarize,
    summarize_sets,
    write_run,
)
from muon.graph import GraphConnectionError, GraphQueryError
from muon.llm.client import ModelCallError
from muon.plugins import UniverseRegistry, discover_universes
from tests.fixtures.toy_ontology import TOY_UNIVERSE, copy_toy_ontology
from tests.fixtures.toy_plugin import write_toy_plugin
from tests.unit.agent.test_ask import RecordingTracker
from tests.unit.chat_fakes import ScriptedChatModel
from tests.unit.evaluation.fakes import (
    EVAL_SET_NAME,
    EVALS_FILE_NAME,
    GENERATE_TOKENS,
    RETRIEVE_TOKENS,
    WIDGET_QUERY,
    build_ask_result,
    build_chunk_key,
    build_eval_client,
    build_evidence,
    build_owner_row,
    build_question_toml,
    build_widget_node,
)
from tests.unit.retrieval.fakes import QueryGraphClient
from tests.unit.retrieval.scope import build_toy_settings

STARTED_AT = datetime(2026, 11, 16, 14, 30, 5, tzinfo=UTC)
RUN_ID = "20261116-143005"
SECOND_QUERY = "MATCH (w:ToyWidget:muontoy) RETURN w LIMIT 1"
GOLD_QUERIES = {"Q01": WIDGET_QUERY, "Q02": SECOND_QUERY, "Q03": WIDGET_QUERY}
SECOND_SET_NAME = "name-resolution"
SECOND_SET_FILE_NAME = "second.toml"


@dataclass
class Setup:
    registry: UniverseRegistry
    settings: Settings
    eval_sets: tuple[EvalSet, ...]
    client: QueryGraphClient
    runtime: AgentRuntime
    notes_path: Path


@dataclass
class FakeAsk:
    """Stands in for `ask`: answers by question text, or raises the error set for it."""

    outcomes: dict[str, AskResult | Exception]
    asked: list[str] = field(default_factory=list)

    async def __call__(
        self,
        request: AskRequest,
        registry: UniverseRegistry,
        settings: Settings,
        runtime: AgentRuntime,
    ) -> AsyncIterator[AskEvent]:
        self.asked.append(request.question)
        outcome = self.outcomes[request.question]
        if isinstance(outcome, Exception):
            raise outcome
        yield AnswerFinished(result=outcome)


def build_setup(tmp_path: Path, has_second_set: bool = False) -> Setup:
    ontology_dir = copy_toy_ontology(tmp_path / "ontology")
    universes_dir = tmp_path / "universes"
    universes_dir.mkdir()
    evals = {EVAL_SET_NAME: EVALS_FILE_NAME}
    if has_second_set:
        evals[SECOND_SET_NAME] = SECOND_SET_FILE_NAME
    folder = write_toy_plugin(universes_dir, evals=evals)
    if has_second_set:
        (folder / SECOND_SET_FILE_NAME).write_text(build_question_toml("N01"), encoding="utf-8")
    text = "".join(
        build_question_toml(question_id, gold_query=query)
        for question_id, query in GOLD_QUERIES.items()
    )
    (folder / EVALS_FILE_NAME).write_text(text, encoding="utf-8")
    registry = discover_universes(universes_dir, ontology_dir)
    rows = [{"w": build_widget_node("a")}, {"w": build_widget_node("b")}]
    client = build_eval_client(
        {WIDGET_QUERY: lambda parameters: rows, SECOND_QUERY: lambda parameters: rows[:1]}
    )
    agent_settings = AgentSettings(
        _env_file=None,
        default_model="model-x",
    )
    plugin = registry.get(TOY_UNIVERSE)
    model = ScriptedChatModel(replies=[], drafts=[])
    return Setup(
        registry=registry,
        settings=build_toy_settings(tmp_path, ontology_dir),
        eval_sets=load_eval_sets(plugin, []),
        client=client,
        runtime=AgentRuntime(
            client=client,
            resolve_model=model,
            retrieve_model=model,
            generate_model=model,
            agent_settings=agent_settings,
        ),
        notes_path=plugin.notes_path,
    )


def build_request(
    setup: Setup, ids: list[str] | None = None, records: list[RunRecord] | None = None
) -> EvalRequest:
    return EvalRequest(
        prefix=TOY_UNIVERSE,
        questions=select_questions(setup.eval_sets, ids or []),
        set_hashes={eval_set.name: eval_set.source_hash for eval_set in setup.eval_sets},
        settings=setup.settings,
        started_at=STARTED_AT,
        on_result=None if records is None else records.append,
    )


def build_good_result() -> AskResult:
    return build_ask_result(cited_widget_ids=["a"], items=[build_evidence("e1", ["a"])])


def build_outcomes(**overrides: AskResult | Exception) -> dict[str, AskResult | Exception]:
    outcomes: dict[str, AskResult | Exception] = {
        "Question Q01?": build_good_result(),
        "Question Q02?": build_good_result(),
        "Question Q03?": build_good_result(),
        "Question N01?": build_good_result(),
    }
    return {**outcomes, **{f"Question {key}?": value for key, value in overrides.items()}}


async def run_with(setup: Setup, outcomes: dict[str, AskResult | Exception]) -> EvalRun:
    return await run_eval(build_request(setup), setup.registry, setup.runtime, FakeAsk(outcomes))


async def test_questions_run_in_file_order_with_scores(tmp_path: Path) -> None:
    setup = build_setup(tmp_path)
    fake = FakeAsk(build_outcomes())

    run = await run_eval(build_request(setup), setup.registry, setup.runtime, fake)

    assert fake.asked == ["Question Q01?", "Question Q02?", "Question Q03?"]
    assert [record.question_id for record in run.records] == ["Q01", "Q02", "Q03"]
    first = run.records[0]
    assert first.status is RunStatus.OK
    assert first.score is not None
    assert (first.score.precision, first.score.recall) == (1.0, 0.5)
    assert run.records[1].score is not None
    assert run.records[1].score.recall == 1.0
    assert run.stop is None


async def test_a_gold_failure_stops_before_any_question_is_asked(tmp_path: Path) -> None:
    setup = build_setup(tmp_path)
    setup.client.answers[SECOND_QUERY] = lambda parameters: []
    fake = FakeAsk(build_outcomes())

    with pytest.raises(EvalError, match="Gold query of Q02 returned no rows"):
        await run_eval(build_request(setup), setup.registry, setup.runtime, fake)

    assert fake.asked == []


async def test_gold_queries_resolve_inside_their_step_before_the_first_ask(
    tmp_path: Path,
) -> None:
    setup = build_setup(tmp_path)
    tracker = RecordingTracker()

    class OrderedAsk(FakeAsk):
        async def __call__(self, *args: Any) -> AsyncIterator[AskEvent]:
            tracker.events.append(("ask", "call"))
            async for event in super().__call__(*args):
                yield event

    fake = OrderedAsk(build_outcomes())
    request = replace(build_request(setup), progress=tracker)

    await run_eval(request, setup.registry, setup.runtime, fake)

    assert tracker.events[:3] == [(GOLD_STEP, "start"), (GOLD_STEP, "end"), ("ask", "call")]


async def test_a_model_error_is_recorded_and_the_run_goes_on(tmp_path: Path) -> None:
    setup = build_setup(tmp_path)
    error = ModelCallError("retrieve", "model-x", "rate limited")

    run = await run_with(setup, build_outcomes(Q02=error))

    statuses = [record.status for record in run.records]
    assert statuses == [RunStatus.OK, RunStatus.ERROR, RunStatus.OK]
    failed = run.records[1]
    assert failed.error is not None
    assert "rate limited" in failed.error
    assert (failed.result, failed.score, failed.comparison) == (None, None, None)
    totals = summarize(run.records)
    assert totals.error_count == 1
    assert totals.model_calls == 4
    assert totals.input_tokens == 2 * (RETRIEVE_TOKENS[0] + GENERATE_TOKENS[0])


async def test_a_lost_connection_keeps_the_finished_questions(tmp_path: Path) -> None:
    setup = build_setup(tmp_path)

    run = await run_with(setup, build_outcomes(Q02=GraphConnectionError("Neo4j is down")))

    assert [record.question_id for record in run.records] == ["Q01"]
    assert run.stop == "Q02: Neo4j is down"


async def test_a_cited_chunk_scores_as_the_entity_it_describes(tmp_path: Path) -> None:
    setup = build_setup(tmp_path)
    setup.client.answers[READ_END_OWNERS] = lambda parameters: [build_owner_row("c1", "b")]
    result = build_ask_result(cited_widget_ids=["a"], cited_keys=[build_chunk_key("c1")])

    run = await run_with(setup, build_outcomes(Q01=result))

    score = run.records[0].score
    assert score is not None
    assert (score.precision, score.recall) == (1.0, 1.0)


async def test_a_failed_owner_read_keeps_the_finished_questions(tmp_path: Path) -> None:
    def fail(parameters: Mapping[str, Any]) -> list[dict[str, Any]]:
        raise GraphQueryError("no such label")

    setup = build_setup(tmp_path)
    setup.client.answers[READ_END_OWNERS] = fail
    result = build_ask_result(cited_keys=[build_chunk_key("c1")])

    run = await run_with(setup, build_outcomes(Q02=result))

    assert [record.question_id for record in run.records] == ["Q01"]
    assert run.stop == "Q02: no such label"


async def test_on_result_fires_once_per_question(tmp_path: Path) -> None:
    setup = build_setup(tmp_path)
    seen: list[RunRecord] = []

    run = await run_eval(
        build_request(setup, records=seen),
        setup.registry,
        setup.runtime,
        FakeAsk(build_outcomes()),
    )

    assert seen == list(run.records)


async def test_a_subset_resolves_and_asks_only_its_questions(tmp_path: Path) -> None:
    setup = build_setup(tmp_path)
    fake = FakeAsk(build_outcomes())

    run = await run_eval(build_request(setup, ["Q02"]), setup.registry, setup.runtime, fake)

    assert fake.asked == ["Question Q02?"]
    assert [record.question_id for record in run.records] == ["Q02"]
    assert setup.client.list_queries().count(SECOND_QUERY) == 1
    assert setup.client.list_queries().count(WIDGET_QUERY) == 0


async def test_meta_records_the_model_and_level_of_the_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(AgentSettings.model_config, "env_file", None)
    monkeypatch.setenv("MUON_AGENT_GENERATE_MODEL", "writer")
    setup = build_setup(tmp_path)
    chosen = load_agent_settings(ModelChoice(model="flag", reasoning="low"))
    setup = replace(setup, runtime=replace(setup.runtime, agent_settings=chosen))

    meta = (await run_with(setup, build_outcomes())).meta

    assert {meta.resolve_model, meta.retrieve_model, meta.generate_model} == {"flag"}
    assert {meta.resolve_reasoning, meta.retrieve_reasoning, meta.generate_reasoning} == {"low"}


async def test_meta_holds_the_run_identity_limits_hashes_and_census(tmp_path: Path) -> None:
    setup = build_setup(tmp_path)

    run = await run_with(setup, build_outcomes())

    meta = run.meta
    assert meta.run_id == RUN_ID
    assert (meta.universe, meta.retrieve_model, meta.generate_model) == (
        TOY_UNIVERSE,
        "model-x",
        "model-x",
    )
    assert meta.resolve_model == "model-x"
    assert (meta.resolve_reasoning, meta.retrieve_reasoning, meta.generate_reasoning) == (
        "none",
        "none",
        "none",
    )
    assert (meta.max_tool_calls, meta.max_cypher_calls) == (10, 2)
    assert set(meta.hashes) == {
        f"questions:{EVAL_SET_NAME}",
        "resolve_prompt",
        "retrieve_prompt",
        "generate_prompt",
        "notes",
    }
    assert meta.hashes[f"questions:{EVAL_SET_NAME}"] == setup.eval_sets[0].source_hash
    assert meta.census.node_counts == {"ToyColor": 2, "ToyGadget": 1, "ToyWidget": 3}
    assert meta.census.relationship_counts == {"HAS_COLOR": 3, "PAIRS_WITH": 4}


async def test_write_run_creates_the_folder_files(tmp_path: Path) -> None:
    setup = build_setup(tmp_path)
    run = await run_with(setup, build_outcomes(Q02=ModelCallError("retrieve", "m", "boom")))

    folder = write_run(run, tmp_path / "out")

    assert folder == tmp_path / "out" / RUN_ID
    answers = sorted(path.name for path in (folder / "answers").iterdir())
    assert answers == ["Q01.json", "Q02.json", "Q03.json"]
    document = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert set(document) == {"meta", "totals", "set_totals", "stop", "questions"}
    first = document["questions"][0]
    assert first["score"]["precision"] == 1.0
    assert first["set_name"] == EVAL_SET_NAME
    assert document["set_totals"][EVAL_SET_NAME]["question_count"] == 3
    assert "comparison" not in first
    assert document["questions"][1]["error"]
    assert document["totals"]["error_count"] == 1
    assert {
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "model_calls",
    } <= set(document["totals"])
    assert document["meta"]["retrieve_model"] == "model-x"
    assert document["meta"]["generate_reasoning"] == "none"


async def test_stored_answers_re_score_to_the_stored_scores(tmp_path: Path) -> None:
    setup = build_setup(tmp_path)
    run = await run_with(setup, build_outcomes())
    folder = write_run(run, tmp_path / "out")

    for record in run.records:
        stored = RunRecord.model_validate_json(
            (folder / "answers" / f"{record.question_id}.json").read_text(encoding="utf-8")
        )
        assert stored.result is not None
        assert stored.comparison is not None
        comparison = compare_nodes(stored.result, stored.comparison.gold)
        assert comparison == stored.comparison
        assert score_answer(stored.result, comparison) == stored.score


async def test_review_sheet_has_a_section_per_question(tmp_path: Path) -> None:
    setup = build_setup(tmp_path)
    run = await run_with(setup, build_outcomes(Q02=ModelCallError("retrieve", "m", "boom")))

    sheet = (write_run(run, tmp_path / "out") / "review.md").read_text(encoding="utf-8")

    assert "Resolve: model-x, reasoning none" in sheet
    assert "Retrieve: model-x, reasoning none" in sheet
    assert "Generate: model-x, reasoning none" in sheet
    assert sheet.count("Verdict: [ ] correct  [ ] partial  [ ] wrong") == 3
    assert f"## Q01 ({EVAL_SET_NAME}, S1)" in sheet
    assert "Reference: Answer Q01." in sheet
    assert "Answer: Answer text." in sheet
    assert f"```cypher\n{WIDGET_QUERY}\n```" in sheet
    assert "Missed gold nodes: b (ToyWidget b)" in sheet
    assert "Extra cited nodes: none" in sheet
    assert "Error: " in sheet
    assert "boom" in sheet


async def test_two_sets_run_in_one_run_with_a_hash_and_totals_per_set(tmp_path: Path) -> None:
    setup = build_setup(tmp_path, has_second_set=True)

    run = await run_with(setup, build_outcomes())

    assert [(record.set_name, record.question_id) for record in run.records] == [
        (EVAL_SET_NAME, "Q01"),
        (EVAL_SET_NAME, "Q02"),
        (EVAL_SET_NAME, "Q03"),
        (SECOND_SET_NAME, "N01"),
    ]
    assert {
        f"questions:{EVAL_SET_NAME}",
        f"questions:{SECOND_SET_NAME}",
    } <= set(run.meta.hashes)
    totals = summarize_sets(run)
    assert list(totals) == [EVAL_SET_NAME, SECOND_SET_NAME]
    assert (totals[EVAL_SET_NAME].question_count, totals[SECOND_SET_NAME].question_count) == (3, 1)
    assert summarize(run.records).question_count == 4
