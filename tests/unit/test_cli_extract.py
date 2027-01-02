import shutil
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Self, get_args

import pytest
from pydantic import SecretStr

from muon import cli
from muon.config import (
    DEFAULT_UNIVERSES_DIR,
    ExtractionSettings,
    LLMSettings,
    Neo4jSettings,
    ReasoningLevel,
    Settings,
    UniverseSettings,
)
from muon.graph.errors import GraphConnectionError
from muon.ingestion.bulbapedia.species.run import ParseRunError
from muon.ingestion.llm_extraction.planning import PlanOutcome, PlanRequest
from muon.ingestion.llm_extraction.run import PreparedJob
from muon.ingestion.plan import PlanContext, PlanHeader, PlanTotals
from tests.unit.ingestion.llm_extraction.feebas_job import ITEM_KEY, JOB_NAME, FeebasJob
from tests.unit.ingestion.llm_extraction.gold_fakes import FEEBAS_GOLD
from tests.unit.ingestion.llm_extraction.run_fakes import (
    KEYS,
    FakeProvider,
    build_client,
    build_items,
    prepare_feebas,
)

COMMAND = ["extract", "pkmn", JOB_NAME]
CONNECTION_VARIABLES = ("MUON_LLM_BASE_URL", "MUON_LLM_API_KEY")
RUN_LABEL = f"extract-{JOB_NAME}"
NOTHING_PLANNED = PlanOutcome(None, (), (), (), (), ())
ENTRY = """
[[extraction]]
name = "{name}"
source = "{source}"
pages = "species"
sections = ["Evolution"]
link = "hasEffect"

[extraction.classes]
Evolution = ["condition"]
"""


@pytest.fixture
def universes_dir(tmp_path: Path) -> Path:
    """A copy of the plugin with no gold set, so a test writes its own."""
    root = tmp_path / "universes"
    shutil.copytree(
        DEFAULT_UNIVERSES_DIR / "pkmn", root / "pkmn", ignore=shutil.ignore_patterns("gold")
    )
    with (root / "pkmn" / "universe.toml").open("a", encoding="utf-8") as manifest:
        manifest.write(ENTRY.format(name=JOB_NAME, source="bulbapedia"))
        manifest.write(ENTRY.format(name="lost", source="nowhere"))
    return root


@pytest.fixture(autouse=True)
def settings(monkeypatch: pytest.MonkeyPatch, universes_dir: Path) -> None:
    loaded = Settings(
        neo4j=Neo4jSettings(
            uri="neo4j://x", username="neo4j", password=SecretStr("secret"), _env_file=None
        ),
        universes=UniverseSettings(universes_dir=universes_dir),
    )
    monkeypatch.setattr(cli, "get_settings", lambda: loaded)
    for name in CONNECTION_VARIABLES:
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("MUON_EXTRACTION_MODEL", "test-model")
    monkeypatch.setattr(cli, "LLMSettings", partial(LLMSettings, _env_file=None))
    monkeypatch.setitem(ExtractionSettings.model_config, "env_file", None)


class OfflineGraphClient:
    def __init__(self, settings: object) -> None:
        self.settings = settings

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None


def build_header() -> PlanHeader:
    return PlanHeader(
        universe="pkmn",
        run_id="run-1",
        run_label=RUN_LABEL,
        tbox_hash="t",
        shapes_hash="s",
        producer=RUN_LABEL,
        replaced=(ITEM_KEY,),
        units=1,
        totals=PlanTotals(),
        losses={},
        rejected=(),
        differences=0,
        changes_hash="c",
    )


class PlanRecorder:
    """Stands in for `plan_job`: records each request and gives `outcome`, or raises `error`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, PlanRequest]] = []
        self.folders: list[Path] = []
        self.outcome = NOTHING_PLANNED
        self.error: Exception | None = None

    async def plan(
        self, prepared: PreparedJob, folder: Path, context: PlanContext, request: PlanRequest
    ) -> PlanOutcome:
        self.calls.append((prepared.job.name, context.run_label, request))
        self.folders.append(folder)
        if self.error is not None:
            raise self.error
        return self.outcome


@pytest.fixture(autouse=True)
def planner(monkeypatch: pytest.MonkeyPatch) -> PlanRecorder:
    """No test reads a graph: planning is recorded."""
    recorder = PlanRecorder()
    monkeypatch.setattr(cli, "Neo4jGraphClient", OfflineGraphClient)
    monkeypatch.setattr(cli, "plan_job", recorder.plan)
    return recorder


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeProvider:
    fake = FakeProvider()
    monkeypatch.setattr(cli, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(cli, "TEXT_READERS", {"bulbapedia": lambda data_dir, page_type: ()})
    monkeypatch.setattr(cli, "build_job", lambda *args: FeebasJob())
    monkeypatch.setattr(cli, "create_client", lambda _: build_client(fake))
    return fake


def build_folder(root: Path) -> Path:
    label = prepare_feebas().prompt_label
    return root / "pkmn" / JOB_NAME / label / "test-model"


@pytest.mark.parametrize(
    ("command", "known"),
    [
        (["extract", "pkmn", "nope"], JOB_NAME),
        (["extract", "pkmn", "lost"], "known: bulbapedia"),
        (["extract", "nope", JOB_NAME], "known: pkmn"),
    ],
)
def test_an_unknown_name_lists_the_known_ones(
    provider: FakeProvider, capsys: pytest.CaptureFixture[str], command: list[str], known: str
) -> None:
    assert cli.main(command) == cli.EXIT_FAILURE

    assert known in " ".join(capsys.readouterr().err.split())
    assert provider.chat_keys == []


def test_a_missing_parse_output_is_reported(
    provider: FakeProvider, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(data_dir: Path, page_type: str) -> tuple[()]:
        raise ParseRunError(f"no parse output for {page_type}")

    monkeypatch.setattr(cli, "TEXT_READERS", {"bulbapedia": fail})

    assert cli.main(COMMAND) == cli.EXIT_FAILURE
    assert "no parse output for species" in capsys.readouterr().err


def test_plan_takes_no_run_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main([*COMMAND, "--plan", "--batch"])

    assert cli.EXTRACT_PLAN_CONFLICT_MESSAGE in capsys.readouterr().err


def test_a_direct_run_prints_the_counts_and_the_folder(
    provider: FakeProvider, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(COMMAND) == cli.EXIT_SUCCESS

    output = capsys.readouterr().out
    assert "inputs partial: 1" in output
    assert "cost: not reported" in output
    assert f"artifact folder: {build_folder(tmp_path)}" in output
    assert f"run report: {build_folder(tmp_path) / 'runs'}" in output
    assert len(provider.chat_keys) == 1
    assert cli.main(COMMAND) == cli.EXIT_SUCCESS
    assert cli.NO_ITEMS_MESSAGE in capsys.readouterr().out


def test_a_level_is_printed_and_reuses_no_answer_of_another(
    provider: FakeProvider, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(COMMAND) == cli.EXIT_SUCCESS
    assert capsys.readouterr().out.startswith("model: test-model, reasoning: provider default\n")

    assert cli.main([*COMMAND, "--reasoning", "high"]) == cli.EXIT_SUCCESS

    output = capsys.readouterr().out
    assert output.startswith("model: test-model, reasoning: high\n")
    assert f"artifact folder: {build_folder(tmp_path)}@high" in output
    assert len(provider.chat_keys) == 2


def test_a_pending_batch_under_another_prompt_is_warned_about(
    provider: FakeProvider, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = tmp_path / "pkmn" / JOB_NAME / "00000000" / "test-model" / "pending-batch.json"
    other.parent.mkdir(parents=True)
    other.write_text("{}", encoding="utf-8")

    assert cli.main(COMMAND) == cli.EXIT_SUCCESS

    assert f"warning: pending batch in {other}" in capsys.readouterr().err.replace("\n", "")


def test_an_unknown_input_key_fails(
    provider: FakeProvider, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main([*COMMAND, "--item", "nope"]) == cli.EXIT_FAILURE

    assert "nope" in capsys.readouterr().err
    assert provider.chat_keys == []


def test_a_run_calls_and_then_plans(
    provider: FakeProvider, planner: PlanRecorder, capsys: pytest.CaptureFixture[str]
) -> None:
    planner.outcome = replace(NOTHING_PLANNED, header=build_header())

    assert cli.main(COMMAND) == cli.EXIT_SUCCESS

    output = capsys.readouterr().out
    assert len(provider.chat_keys) == 1
    assert planner.calls == [(JOB_NAME, RUN_LABEL, PlanRequest())]
    assert output.index("run report: ") < output.index("run-1")


def test_a_second_run_calls_nothing_and_still_plans(
    provider: FakeProvider, planner: PlanRecorder
) -> None:
    assert cli.main(COMMAND) == cli.EXIT_SUCCESS
    assert cli.main(COMMAND) == cli.EXIT_SUCCESS

    assert len(provider.chat_keys) == 1
    assert len(planner.calls) == 2


def test_a_batch_run_submits_with_no_question_and_plans(
    provider: FakeProvider, planner: PlanRecorder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main([*COMMAND, "--batch"]) == cli.EXIT_SUCCESS

    assert provider.submit_count == 1
    assert len(planner.calls) == 1
    assert "1 inputs, about" in capsys.readouterr().err


def test_the_requested_items_are_called_and_planned(
    provider: FakeProvider, planner: PlanRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = FeebasJob()
    job.items = build_items()
    monkeypatch.setattr(cli, "build_job", lambda *args: job)

    assert cli.main([*COMMAND, "--item", KEYS[1]]) == cli.EXIT_SUCCESS

    assert provider.chat_keys == [KEYS[1]]
    ((_, _, request),) = planner.calls
    assert request.item_keys == (KEYS[1],)


def test_yes_is_no_option(provider: FakeProvider, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main([*COMMAND, "--yes"])

    assert "unrecognized arguments: --yes" in capsys.readouterr().err
    assert provider.chat_keys == []


def test_a_failed_plan_keeps_the_results_of_the_calls_visible(
    provider: FakeProvider,
    planner: PlanRecorder,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    planner.error = GraphConnectionError("Neo4j is down")

    assert cli.main(COMMAND) == cli.EXIT_FAILURE

    captured = capsys.readouterr()
    assert "inputs partial: 1" in captured.out
    assert f"run report: {build_folder(tmp_path) / 'runs'}" in captured.out
    assert "Neo4j is down" in captured.err
    assert cli.EXTRACT_RESUME_MESSAGE in captured.err


def test_a_failed_plan_with_no_calls_names_only_the_cause(
    provider: FakeProvider, planner: PlanRecorder, capsys: pytest.CaptureFixture[str]
) -> None:
    planner.error = GraphConnectionError("Neo4j is down")

    assert cli.main([*COMMAND, "--plan"]) == cli.EXIT_FAILURE

    error_text = capsys.readouterr().err
    assert "Neo4j is down" in error_text
    assert cli.EXTRACT_RESUME_MESSAGE not in error_text


def write_rejected(universes_dir: Path, text: str) -> None:
    path = universes_dir / "pkmn" / "rejected" / f"{JOB_NAME}.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_plan_hands_the_job_to_the_planner_with_no_call(
    provider: FakeProvider,
    planner: PlanRecorder,
    universes_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    planner.outcome = PlanOutcome(
        header=build_header(),
        unanswered=("b", "c"),
        refused=("d",),
        orphaned=("gone",),
        rejected_ids=("x:1",),
        unmatched_ids=("y:2",),
    )
    write_rejected(universes_dir, '[[record]]\nid = "x:1"\nreason = "wrong"\n')

    assert cli.main([*COMMAND, "--plan", "--item", ITEM_KEY]) == cli.EXIT_SUCCESS

    captured = capsys.readouterr()
    request = PlanRequest(item_keys=(ITEM_KEY,), rejected={"x:1": "wrong"})
    assert planner.calls == [(JOB_NAME, RUN_LABEL, request)]
    for line in (
        "run-1",
        "unanswered inputs: 2",
        "refused answers: 1",
        "rejected records: 1",
        "stored answer with no input: gone",
    ):
        assert line in captured.out
    assert "warning: rejected record y:2 is in no current answer" in captured.err
    assert provider.chat_keys == []


def test_a_rejected_record_with_no_reason_stops_the_run_before_any_call(
    provider: FakeProvider, universes_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_rejected(universes_dir, '[[record]]\nid = "x:1"\n')

    assert cli.main(COMMAND) == cli.EXIT_FAILURE

    assert "reason" in capsys.readouterr().err
    assert provider.chat_keys == []


def write_job_gold(universes_dir: Path, text: str = FEEBAS_GOLD) -> None:
    path = universes_dir / "pkmn" / "gold" / f"{JOB_NAME}.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_a_run_prints_the_gold_score(
    provider: FakeProvider,
    universes_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_job_gold(universes_dir, FEEBAS_GOLD + '\n[[owner]]\nid = "nobody"\n')

    assert cli.main(COMMAND) == cli.EXIT_SUCCESS

    captured = capsys.readouterr()
    assert "gold: 1 of 2 owners scored, 1 with no input" in captured.out
    assert f"evaluation: {build_folder(tmp_path) / 'evaluation.md'}" in captured.out
    assert "warning: gold owner nobody has no input in this job" in captured.err


def test_a_run_with_no_gold_set_says_so(
    provider: FakeProvider, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(COMMAND) == cli.EXIT_SUCCESS

    assert cli.NO_GOLD_MESSAGE in capsys.readouterr().out


def test_a_broken_gold_file_stops_the_run_before_any_call(
    provider: FakeProvider, universes_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_job_gold(universes_dir, FEEBAS_GOLD.replace("condition =", "weather ="))

    assert cli.main(COMMAND) == cli.EXIT_FAILURE

    assert "field 'weather'" in capsys.readouterr().err
    assert provider.chat_keys == []


@pytest.mark.parametrize("variable", [*CONNECTION_VARIABLES, "MUON_EXTRACTION_MODEL"])
def test_a_missing_variable_is_named_before_any_call(
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    variable: str,
) -> None:
    monkeypatch.delenv(variable)

    assert cli.main(COMMAND) == cli.EXIT_FAILURE

    assert f"missing or invalid settings: {variable}" in capsys.readouterr().err
    assert provider.chat_keys == []


def test_a_missing_model_names_the_variable_and_the_flag(
    provider: FakeProvider, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("MUON_EXTRACTION_MODEL")

    assert cli.main(COMMAND) == cli.EXIT_FAILURE
    assert "MUON_EXTRACTION_MODEL (or pass --model)" in " ".join(capsys.readouterr().err.split())

    assert cli.main([*COMMAND, "--model", "vendor/m"]) == cli.EXIT_SUCCESS
    assert [body["model"] for body in provider.chat_bodies] == ["vendor/m"]


def test_an_unknown_level_is_refused_with_the_known_ones(
    provider: FakeProvider, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        cli.main([*COMMAND, "--reasoning", "fast"])

    error = capsys.readouterr().err
    assert all(level in error for level in get_args(ReasoningLevel))
    assert provider.chat_keys == []


def test_plan_takes_the_folder_of_the_flags(
    provider: FakeProvider,
    tmp_path: Path,
    planner: PlanRecorder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    flags = ["--plan", "--model", "vendor/m", "--reasoning", "high"]

    assert cli.main([*COMMAND, *flags]) == cli.EXIT_SUCCESS

    assert planner.folders == [build_folder(tmp_path).with_name("vendor-m@high")]
    assert "model: vendor/m, reasoning: high" in capsys.readouterr().out


def test_plan_needs_no_connection_variable(
    provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in CONNECTION_VARIABLES:
        monkeypatch.delenv(name)

    assert cli.main([*COMMAND, "--plan"]) == cli.EXIT_SUCCESS


def test_plan_ignores_a_broken_gold_file(provider: FakeProvider, universes_dir: Path) -> None:
    write_job_gold(universes_dir, "not toml [")

    assert cli.main([*COMMAND, "--plan"]) == cli.EXIT_SUCCESS


def test_a_gold_edit_keeps_the_folder_and_a_failed_bar_succeeds(
    provider: FakeProvider,
    universes_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_job_gold(universes_dir)
    assert cli.main(COMMAND) == cli.EXIT_SUCCESS
    write_job_gold(
        universes_dir,
        FEEBAS_GOLD.replace('"trade"', '"level"').replace(
            "[[owner]]\n", "[bar]\nrecall = 1.0\n\n[[owner]]\n", 1
        ),
    )
    capsys.readouterr()

    assert cli.main(COMMAND) == cli.EXIT_SUCCESS

    output = capsys.readouterr().out
    assert "bar: recall fail (1.00)" in output
    assert f"artifact folder: {build_folder(tmp_path)}" in output
    assert len(provider.chat_keys) == 1
