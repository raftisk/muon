from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

import pytest
from pydantic import SecretStr

from muon import cli
from muon.config import Neo4jSettings, Settings
from muon.ingestion.llm_extraction.run import PreparedJob
from muon.ingestion.plan import PlanContext, PlanHeader, PlanTotals
from tests.unit.ingestion.llm_extraction.feebas_job import ITEM_KEY, JOB_NAME, FeebasJob
from tests.unit.ingestion.llm_extraction.run_fakes import (
    FakeProvider,
    build_client,
    build_settings,
    prepare_feebas,
)

COMMAND = ["extract", "bulbapedia", JOB_NAME]


@pytest.fixture(autouse=True)
def settings(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded = Settings(
        neo4j=Neo4jSettings(
            uri="neo4j://x", username="neo4j", password=SecretStr("secret"), _env_file=None
        )
    )
    monkeypatch.setattr(cli, "get_settings", lambda: loaded)
    monkeypatch.setattr(cli, "LLMSettings", build_settings)


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeProvider:
    fake = FakeProvider()
    monkeypatch.setattr(cli, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(cli, "EXTRACT_SOURCES", {"bulbapedia": {JOB_NAME: FeebasJob}})
    monkeypatch.setattr(cli, "create_client", lambda _: build_client(fake))
    return fake


def build_folder(root: Path) -> Path:
    label = prepare_feebas().prompt_label
    return root / "pkmn" / JOB_NAME / label / "test-model"


def test_an_unknown_job_lists_the_registered_ones(
    provider: FakeProvider, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["extract", "bulbapedia", "nope"]) == cli.EXIT_FAILURE

    assert f"bulbapedia {JOB_NAME}" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--batch", "--yes"])
def test_plan_takes_no_run_flag(flag: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main([*COMMAND, "--plan", flag])

    assert cli.EXTRACT_PLAN_CONFLICT_MESSAGE in capsys.readouterr().err


def test_a_direct_run_prints_the_counts_and_the_folder(
    provider: FakeProvider, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(COMMAND) == cli.EXIT_SUCCESS

    output = capsys.readouterr().out
    assert "inputs partial: 1" in output
    assert "cost: no price set" in output
    assert f"artifact folder: {build_folder(tmp_path)}" in output
    assert f"run report: {build_folder(tmp_path) / 'runs'}" in output
    assert len(provider.chat_keys) == 1
    assert cli.main(COMMAND) == cli.EXIT_SUCCESS
    assert cli.NO_ITEMS_MESSAGE in capsys.readouterr().out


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


def test_a_batch_run_with_yes_asks_nothing(
    provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_on_question(*args: object) -> str:
        raise AssertionError("asked")

    monkeypatch.setattr(cli, "ask_confirmation", fail_on_question)

    assert cli.main([*COMMAND, "--batch", "--yes"]) == cli.EXIT_SUCCESS
    assert provider.submit_count == 1


@pytest.mark.parametrize(("answer", "submits"), [("y", 1), ("", 0)])
def test_a_batch_run_submits_only_on_yes(
    provider: FakeProvider, monkeypatch: pytest.MonkeyPatch, answer: str, submits: int
) -> None:
    monkeypatch.setattr(cli.ExtractDisplay, "prompt", lambda self, question: answer)

    assert cli.main([*COMMAND, "--batch"]) == cli.EXIT_SUCCESS
    assert provider.submit_count == submits


class OfflineGraphClient:
    def __init__(self, settings: object) -> None:
        self.settings = settings

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None


def test_plan_hands_the_job_to_the_planner_with_no_call(
    provider: FakeProvider, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    planned: list[Any] = []

    async def record_plan(
        prepared: PreparedJob, folder: Path, context: PlanContext, keys: Sequence[str]
    ) -> tuple[PlanHeader, tuple[str, ...]]:
        planned.append((prepared.job.name, context.run_label, list(keys)))
        header = PlanHeader(
            universe="pkmn",
            run_id="run-1",
            run_label=context.run_label,
            tbox_hash="t",
            shapes_hash="s",
            producer=f"extract-{JOB_NAME}",
            replaced=(ITEM_KEY,),
            units=1,
            totals=PlanTotals(),
            losses={},
            rejected=(),
            differences=0,
            changes_hash="c",
        )
        return header, ("gone",)

    monkeypatch.setattr(cli, "Neo4jGraphClient", OfflineGraphClient)
    monkeypatch.setattr(cli, "plan_job", record_plan)

    assert cli.main([*COMMAND, "--plan", "--item", ITEM_KEY]) == cli.EXIT_SUCCESS

    output = capsys.readouterr().out
    assert planned == [(JOB_NAME, f"extract-{JOB_NAME}", [ITEM_KEY])]
    assert "run-1" in output
    assert "no artifact: gone" in output
    assert provider.chat_keys == []
