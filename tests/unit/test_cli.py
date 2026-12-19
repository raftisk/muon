import argparse
import os
import re
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from types import TracebackType
from typing import Any

import httpx
import pytest

from muon import cli
from muon.config import Neo4jSettings, OntologySettings, Settings
from muon.graph import GraphConnectionError, WriteSummary
from muon.graph_summary import GraphSummary, UniverseSummary
from muon.ingestion.batch import NodeRef
from muon.ingestion.bulbapedia.abilities.batches import SupCodeError
from muon.ingestion.bulbapedia.abilities.crosscheck import (
    CrossCheckError,
    HolderDifference,
    HolderSide,
)
from muon.ingestion.bulbapedia.abilities.run import (
    AbilityParseReport,
    AbilityParseRequest,
    AbilityParseRun,
)
from muon.ingestion.bulbapedia.abilities.run import ParseRunError as AbilityParseRunError
from muon.ingestion.bulbapedia.api import BulbapediaAPIError
from muon.ingestion.bulbapedia.export import ExportError
from muon.ingestion.bulbapedia.fetch import (
    ExportConflictError,
    FetchError,
    FetchReport,
    FetchRequest,
)
from muon.ingestion.bulbapedia.ingest import IngestRequest, MissingSeedError
from muon.ingestion.bulbapedia.items.run import (
    ItemParseReport,
    ItemParseRequest,
    ItemParseRun,
)
from muon.ingestion.bulbapedia.items.run import ParseRunError as ItemParseRunError
from muon.ingestion.bulbapedia.locations.run import (
    LocationParseReport,
    LocationParseRequest,
    LocationParseRun,
)
from muon.ingestion.bulbapedia.moves.batches import GameCodeError, MachineFieldError
from muon.ingestion.bulbapedia.moves.page import TableError
from muon.ingestion.bulbapedia.moves.run import (
    MachineConflictError,
    MoveParseReport,
    MoveParseRequest,
    MoveParseRun,
)
from muon.ingestion.bulbapedia.moves.run import ParseRunError as MoveParseRunError
from muon.ingestion.bulbapedia.pages import PageStoreError
from muon.ingestion.bulbapedia.runs import DEFAULT_OUTPUT_ROOT, BatchCounts, PageResult, PageStatus
from muon.ingestion.bulbapedia.species.encounters import build_encounter_report
from muon.ingestion.bulbapedia.species.extract import ResidueKind
from muon.ingestion.bulbapedia.species.forms import OverrideError
from muon.ingestion.bulbapedia.species.run import (
    CANDIDATE_FILE_NAME,
    ParseReport,
    ParseRequest,
    ParseRun,
    ParseRunError,
    ResidueItem,
)
from muon.ingestion.plan import (
    ApplyReport,
    ChangeCounts,
    LossCounts,
    PlanError,
    PlanHeader,
    PlanProgress,
    PlanTotals,
    Rejection,
)
from muon.ingestion.pokeapi.snapshot import SnapshotError, SnapshotFetchReport
from muon.ingestion.runner import RunReport, UniverseCensus
from muon.ingestion.seed import ABoxError
from muon.ontology.model import OntologyError
from muon.plugins import UniversePlugin
from muon.retrieval.context import CacheStatus, SchemaCacheError, SchemaContext
from muon.retrieval.schema import (
    GraphSchema,
    NodeLabelSchema,
    SchemaIntrospectionError,
)
from muon.validation import Violation
from muon.validation.report import EdgeTypingFinding, LabelSetFinding, SweepReport

PREFIX = "muontoy"
SECRET = "secret-check"
WRONG_PASSWORD = "wrong-password"
NON_ASCII_PASSWORD = "pässwörd-ß"
CONNECTION_MESSAGE = "Failed to connect to Neo4j at uri='neo4j://x' database='neo4j'"
REPORT = RunReport(
    constraints_ensured=2,
    nodes_created=6,
    nodes_deleted=0,
    relationships_created=5,
    relationships_deleted=0,
    labels_added=24,
    labels_removed=0,
    properties_set=30,
)

PURGE_SUMMARY = WriteSummary(
    nodes_created=0,
    nodes_deleted=3,
    relationships_created=0,
    relationships_deleted=2,
    labels_added=0,
    labels_removed=0,
    properties_set=0,
)
EMPTY_PURGE_SUMMARY = WriteSummary(
    nodes_created=0,
    nodes_deleted=0,
    relationships_created=0,
    relationships_deleted=0,
    labels_added=0,
    labels_removed=0,
    properties_set=0,
)


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    loaded = Settings(
        neo4j=Neo4jSettings(uri="neo4j://x", username="neo4j", password=SECRET, _env_file=None)
    )
    monkeypatch.setattr(cli, "get_settings", lambda: loaded)
    return loaded


def fake_run_seed(outcome: RunReport | Exception):
    async def run(settings: Settings, prefix: str) -> RunReport:
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return run


@pytest.mark.usefixtures("settings")
def test_seed_prints_report(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "run_seed", fake_run_seed(REPORT))

    exit_code = cli.main(["seed", PREFIX])

    output = capsys.readouterr().out
    assert exit_code == cli.EXIT_SUCCESS
    assert f"seed {PREFIX}: done" in output
    for field in fields(RunReport):
        assert f"{field.name.replace('_', ' ')}: {getattr(REPORT, field.name)}" in output


@pytest.mark.usefixtures("settings")
@pytest.mark.parametrize(
    "error",
    [
        ABoxError("individuals/muontoy.ttl", ["muontoy:x: expected 1 rdf:type, found 0"]),
        OntologyError("Missing universe T-Box universes/muontoy.ttl"),
        GraphConnectionError(CONNECTION_MESSAGE),
    ],
)
def test_seed_failure_prints_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    monkeypatch.setattr(cli, "run_seed", fake_run_seed(error))

    exit_code = cli.main(["seed", PREFIX])

    captured = capsys.readouterr()
    assert exit_code == cli.EXIT_FAILURE
    assert f"seed {PREFIX} failed: {error}" in captured.err
    assert SECRET not in captured.err
    assert captured.out == ""


def test_apply_parses_the_plan_folder() -> None:
    arguments = cli.build_parser().parse_args(["apply", "data/plans/muontoy/run"])

    assert arguments.plan_dir == Path("data/plans/muontoy/run")
    assert cli.describe_target(arguments) == "data/plans/muontoy/run"


@pytest.mark.usefixtures("settings")
def test_apply_of_a_folder_without_a_plan_prints_the_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def fail_on_client(*_: object) -> None:
        raise AssertionError("apply reached the graph without a plan")

    monkeypatch.setattr(cli, "Neo4jGraphClient", fail_on_client)

    exit_code = cli.main(["apply", str(tmp_path)])

    captured = capsys.readouterr()
    assert exit_code == cli.EXIT_FAILURE
    assert f"apply {tmp_path} failed:" in captured.err
    assert "plan.json" in captured.err
    assert captured.out == ""


def test_invalid_settings_print_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in list(os.environ):
        if name.startswith("NEO4J_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(cli, "get_settings", lambda: Neo4jSettings(_env_file=None))

    exit_code = cli.main(["seed", PREFIX])

    assert exit_code == cli.EXIT_FAILURE
    assert "invalid settings" in capsys.readouterr().err


def test_missing_command_exits_with_usage_error() -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main([])

    assert exit_info.value.code == 2


class RecordingPurge:
    """Stands in for `cli.run_purge` and records the prefixes it ran for."""

    def __init__(self, outcome: WriteSummary | Exception) -> None:
        self.outcome = outcome
        self.calls: list[str] = []

    async def __call__(self, settings: Settings, prefix: str) -> WriteSummary:
        self.calls.append(prefix)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def fake_prompt(reply: str | BaseException) -> Callable[[], str]:
    def prompt() -> str:
        if isinstance(reply, BaseException):
            raise reply
        return reply

    return prompt


def arrange_purge(
    monkeypatch: pytest.MonkeyPatch, reply: str | BaseException, outcome: WriteSummary | Exception
) -> RecordingPurge:
    purge = RecordingPurge(outcome)
    monkeypatch.setattr(cli, "prompt_password", fake_prompt(reply))
    monkeypatch.setattr(cli, "run_purge", purge)
    return purge


@pytest.mark.usefixtures("settings")
@pytest.mark.parametrize(
    ("summary", "nodes_deleted", "relationships_deleted"),
    [(PURGE_SUMMARY, 3, 2), (EMPTY_PURGE_SUMMARY, 0, 0)],
)
def test_purge_prints_report(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    summary: WriteSummary,
    nodes_deleted: int,
    relationships_deleted: int,
) -> None:
    purge = arrange_purge(monkeypatch, SECRET, summary)

    exit_code = cli.main(["purge", PREFIX])

    captured = capsys.readouterr()
    assert exit_code == cli.EXIT_SUCCESS
    assert purge.calls == [PREFIX]
    assert captured.out.splitlines() == [
        f"purge {PREFIX}: done",
        f"nodes deleted: {nodes_deleted}",
        f"relationships deleted: {relationships_deleted}",
    ]
    assert SECRET not in captured.out + captured.err


@pytest.mark.usefixtures("settings")
@pytest.mark.parametrize("typed", [WRONG_PASSWORD, "", NON_ASCII_PASSWORD])
def test_purge_wrong_password_deletes_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], typed: str
) -> None:
    purge = arrange_purge(monkeypatch, typed, PURGE_SUMMARY)

    exit_code = cli.main(["purge", PREFIX])

    captured = capsys.readouterr()
    assert exit_code == cli.EXIT_FAILURE
    assert purge.calls == []
    assert f"purge {PREFIX} failed:" in captured.err
    assert captured.out == ""
    assert SECRET not in captured.err
    if typed:
        assert typed not in captured.err


@pytest.mark.usefixtures("settings")
@pytest.mark.parametrize("interruption", [EOFError(), KeyboardInterrupt()])
def test_purge_aborted_prompt_deletes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    interruption: BaseException,
) -> None:
    purge = arrange_purge(monkeypatch, interruption, PURGE_SUMMARY)

    exit_code = cli.main(["purge", PREFIX])

    captured = capsys.readouterr()
    assert exit_code == cli.EXIT_FAILURE
    assert purge.calls == []
    assert f"purge {PREFIX} aborted" in captured.err
    assert captured.out == ""


@pytest.mark.usefixtures("settings")
@pytest.mark.parametrize(
    "error",
    [
        OntologyError("Missing universe T-Box universes/muontoy.ttl"),
        OntologyError("Invalid universe prefix 'Bad Prefix': expected ^[a-z][a-z0-9]*$"),
        GraphConnectionError(CONNECTION_MESSAGE),
    ],
)
def test_purge_failure_prints_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    arrange_purge(monkeypatch, SECRET, error)

    exit_code = cli.main(["purge", PREFIX])

    captured = capsys.readouterr()
    assert exit_code == cli.EXIT_FAILURE
    assert f"purge {PREFIX} failed: {error}" in captured.err
    assert SECRET not in captured.err
    assert captured.out == ""


def test_purge_invalid_settings_print_error_before_prompting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in list(os.environ):
        if name.startswith("NEO4J_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(cli, "get_settings", lambda: Neo4jSettings(_env_file=None))
    purge = arrange_purge(monkeypatch, AssertionError("the prompt must not open"), PURGE_SUMMARY)

    exit_code = cli.main(["purge", PREFIX])

    captured = capsys.readouterr()
    assert exit_code == cli.EXIT_FAILURE
    assert purge.calls == []
    assert f"purge {PREFIX} failed: invalid settings" in captured.err


async def test_run_purge_with_missing_tbox_opens_no_client(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path
) -> None:
    def fail_on_client(*args: object, **kwargs: object) -> None:
        raise AssertionError("no client may open before the T-Box loads")

    monkeypatch.setattr(cli, "Neo4jGraphClient", fail_on_client)
    empty_dir_settings = settings.model_copy(
        update={"ontology": OntologySettings(ontology_dir=tmp_path, _env_file=None)}
    )

    with pytest.raises(OntologyError):
        await cli.run_purge(empty_dir_settings, PREFIX)


FETCH_REPORT = FetchReport(
    page_type="species",
    listed=3,
    fetched=1,
    skipped=2,
    added=("Mew (Pokémon)",),
    changed=(),
    removed=("Bulbasaur (Pokémon)",),
    redirects=(("Mew", "Mew (Pokémon)"),),
    requests=4,
    elapsed_seconds=2.25,
)
EXPORT_FILE = "Bulbapedia-export.xml"
EXPORT_REPORT = FetchReport(
    page_type="move",
    listed=2,
    fetched=2,
    skipped=0,
    added=("Shadow Ball (move)",),
    changed=("Tackle (move)",),
    removed=("Cut (move)",),
    redirects=(),
    requests=0,
    elapsed_seconds=0.5,
    ignored=46,
)


class RecordingFetch:
    """Stands in for `cli.run_fetch` and records the requests it ran."""

    def __init__(self, outcome: FetchReport | Exception) -> None:
        self.outcome = outcome
        self.requests: list[FetchRequest] = []

    def __call__(self, request: FetchRequest) -> FetchReport:
        self.requests.append(request)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def arrange_fetch(
    monkeypatch: pytest.MonkeyPatch, outcome: FetchReport | Exception
) -> RecordingFetch:
    fetch = RecordingFetch(outcome)
    monkeypatch.setattr(cli, "run_fetch", fetch)
    return fetch


def test_fetch_parses_its_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    fetch = arrange_fetch(monkeypatch, FETCH_REPORT)

    cli.main(["fetch", "bulbapedia", "ability", "--title", "A (Ability)", "--title", "B (Ability)"])
    cli.main(["fetch", "bulbapedia", "species", "--update"])

    assert fetch.requests == [
        FetchRequest(page_type="ability", titles=("A (Ability)", "B (Ability)")),
        FetchRequest(page_type="species", is_update=True),
    ]


def test_fetch_parses_the_export_file(monkeypatch: pytest.MonkeyPatch) -> None:
    fetch = arrange_fetch(monkeypatch, EXPORT_REPORT)

    cli.main(["fetch", "bulbapedia", "move", "--from-export", EXPORT_FILE])

    assert fetch.requests == [FetchRequest(page_type="move", export_paths=(Path(EXPORT_FILE),))]


def test_fetch_collects_every_export_file(monkeypatch: pytest.MonkeyPatch) -> None:
    fetch = arrange_fetch(monkeypatch, EXPORT_REPORT)

    cli.main(
        ["fetch", "bulbapedia", "location", "--from-export", "a.xml", "--from-export", "b.xml"]
    )

    assert fetch.requests == [
        FetchRequest(page_type="location", export_paths=(Path("a.xml"), Path("b.xml")))
    ]


def test_fetch_reports_conflicting_exports(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def conflict(request: FetchRequest) -> FetchReport:
        raise ExportConflictError("Mount Coronet", 10, 11)

    monkeypatch.setattr(cli, "run_fetch", conflict)

    exit_code = cli.main(["fetch", "bulbapedia", "location", "--from-export", "a.xml"])

    assert exit_code == cli.EXIT_FAILURE
    error = capsys.readouterr().err
    assert "Mount Coronet" in error
    assert "10" in error
    assert "11" in error


@pytest.mark.parametrize("extra", [["--update"], ["--title", "Tackle (move)"]])
def test_fetch_rejects_export_with_update_or_title(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    fetch = arrange_fetch(monkeypatch, EXPORT_REPORT)

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["fetch", "bulbapedia", "move", "--from-export", EXPORT_FILE, *extra])

    assert exit_info.value.code == 2
    assert cli.EXPORT_CONFLICT_MESSAGE in capsys.readouterr().err
    assert fetch.requests == []


def test_export_run_needs_no_neo4j_setting_and_no_http_client(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    for name in list(os.environ):
        if name.startswith("NEO4J_"):
            monkeypatch.delenv(name)

    def fail_on_settings() -> Settings:
        raise AssertionError("an export run must not read the Neo4j settings")

    def fail_on_http_client() -> None:
        raise AssertionError("an export run must not build an HTTP client")

    imports: list[FetchRequest] = []

    def record_import(request: FetchRequest, store: object) -> FetchReport:
        imports.append(request)
        return EXPORT_REPORT

    monkeypatch.setattr(cli, "get_settings", fail_on_settings)
    monkeypatch.setattr(cli, "build_http_client", fail_on_http_client)
    monkeypatch.setattr(cli, "import_pages", record_import)
    path = tmp_path / EXPORT_FILE

    exit_code = cli.main(["fetch", "bulbapedia", "move", "--from-export", str(path)])

    assert exit_code == cli.EXIT_SUCCESS
    assert imports == [FetchRequest(page_type="move", export_paths=(path,))]
    assert "fetch bulbapedia move: done" in capsys.readouterr().out


def test_export_run_prints_ignored_and_titles(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    arrange_fetch(monkeypatch, EXPORT_REPORT)

    cli.main(["fetch", "bulbapedia", "move", "--from-export", EXPORT_FILE])

    lines = capsys.readouterr().out.splitlines()
    assert "ignored: 46" in lines
    assert lines[-3:] == [
        "added: Shadow Ball (move)",
        "changed: Tackle (move)",
        "removed: Cut (move)",
    ]


def test_fetch_runs_without_neo4j_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in list(os.environ):
        if name.startswith("NEO4J_"):
            monkeypatch.delenv(name)

    def fail_on_settings() -> Settings:
        raise AssertionError("fetch must not read the Neo4j settings")

    monkeypatch.setattr(cli, "get_settings", fail_on_settings)
    arrange_fetch(monkeypatch, FETCH_REPORT)

    exit_code = cli.main(["fetch", "bulbapedia", "species"])

    assert exit_code == cli.EXIT_SUCCESS
    assert "fetch bulbapedia species: done" in capsys.readouterr().out


def test_fetch_prints_counts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    arrange_fetch(monkeypatch, FETCH_REPORT)

    cli.main(["fetch", "bulbapedia", "species"])

    assert capsys.readouterr().out.splitlines() == [
        "fetch bulbapedia species: done",
        "listed: 3",
        "fetched: 1",
        "skipped: 2",
        "added: 1",
        "changed: 0",
        "removed: 1",
        "redirects: 1",
        "requests: 4",
        "elapsed seconds: 2.2",
    ]


def test_fetch_update_lists_the_titles(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    arrange_fetch(monkeypatch, FETCH_REPORT)

    cli.main(["fetch", "bulbapedia", "species", "--update"])

    assert capsys.readouterr().out.splitlines()[-3:] == [
        "added: Mew (Pokémon)",
        "removed: Bulbasaur (Pokémon)",
        "redirect: Mew -> Mew (Pokémon)",
    ]


@pytest.mark.parametrize(
    ("argv", "invalid"),
    [
        (["fetch", "bulbapedia", "moves"], "'moves'"),
        (["fetch", "serebii", "species"], "'serebii'"),
    ],
)
def test_fetch_rejects_unknown_choices(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    invalid: str,
) -> None:
    fetch = arrange_fetch(monkeypatch, FETCH_REPORT)

    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)

    error = capsys.readouterr().err
    assert exit_info.value.code == 2
    assert f"invalid choice: {invalid}" in error
    assert fetch.requests == []


class RecordingPokeapiFetch:
    """Stands in for `cli.run_fetch_pokeapi` and records each `is_update` it ran with."""

    def __init__(self, outcome: SnapshotFetchReport | Exception) -> None:
        self.outcome = outcome
        self.updates: list[bool] = []

    def __call__(self, is_update: bool) -> SnapshotFetchReport:
        self.updates.append(is_update)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


SNAPSHOT_REPORT = SnapshotFetchReport(commit="8a92bfa", files_downloaded=8, requests=9)


def arrange_pokeapi_fetch(
    monkeypatch: pytest.MonkeyPatch, outcome: SnapshotFetchReport | Exception
) -> RecordingPokeapiFetch:
    fetch = RecordingPokeapiFetch(outcome)
    monkeypatch.setattr(cli, "run_fetch_pokeapi", fetch)
    return fetch


def test_fetch_pokeapi_runs_with_and_without_update(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch = arrange_pokeapi_fetch(monkeypatch, SNAPSHOT_REPORT)

    assert cli.main(["fetch", "pokeapi"]) == cli.EXIT_SUCCESS
    assert cli.main(["fetch", "pokeapi", "--update"]) == cli.EXIT_SUCCESS

    assert fetch.updates == [False, True]
    output = capsys.readouterr().out
    assert "commit: 8a92bfa" in output
    assert "files downloaded: 8" in output
    assert "requests: 9" in output


@pytest.mark.parametrize(
    "extra", [["move"], ["--title", "Tackle (move)"], ["--from-export", "export.xml"]]
)
def test_fetch_pokeapi_rejects_bulbapedia_options(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    fetch = arrange_pokeapi_fetch(monkeypatch, SNAPSHOT_REPORT)

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["fetch", "pokeapi", *extra])

    assert exit_info.value.code == 2
    assert cli.POKEAPI_OPTIONS_MESSAGE in capsys.readouterr().err
    assert fetch.updates == []


def test_fetch_bulbapedia_needs_a_page_type(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch = arrange_fetch(monkeypatch, FETCH_REPORT)

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["fetch", "bulbapedia"])

    assert exit_info.value.code == 2
    assert cli.MISSING_PAGE_TYPE_MESSAGE in capsys.readouterr().err
    assert fetch.requests == []


@pytest.mark.parametrize(
    "error",
    [SnapshotError("moves.csv does not match its pin"), httpx.ConnectError("no route")],
)
def test_fetch_pokeapi_failure_prints_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    arrange_pokeapi_fetch(monkeypatch, error)

    assert cli.main(["fetch", "pokeapi"]) == cli.EXIT_FAILURE

    assert f"fetch pokeapi failed: {error}" in capsys.readouterr().err


def build_move_report(pages_failed: int = 0) -> MoveParseReport:
    return MoveParseReport(
        pages=(),
        pages_parsed=848,
        pages_skipped=110,
        pages_failed=pages_failed,
        skipped_per_reason={},
        notes=(),
        batch_counts=BatchCounts(owner_nodes={"Move": 848, "Machine": 2173}, stubs={}, edges={}),
        chunk_counts=BatchCounts(owner_nodes={"TextChunk": 9176}, stubs={}, edges={}),
        chunks_per_aspect={},
        dropped_templates=(),
        removed_tables_total=0,
        removed_tables_per_page={},
        math_formulas_total=0,
        math_formulas_per_page={},
        moves_per_flag={},
        cross_check=(),
        moves_without_pokeapi_row=(),
        unmatched_pokeapi_moves=(),
        skipped_pokeapi_machines=0,
        snapshot_commit="8a92bfa",
        snapshot_files={},
    )


class RecordingMoveParse:
    """Stands in for `cli.run_move_parse` and records the requests it ran."""

    def __init__(self, outcome: MoveParseReport | Exception) -> None:
        self.outcome = outcome
        self.requests: list[MoveParseRequest] = []

    def __call__(self, request: MoveParseRequest) -> MoveParseRun:
        self.requests.append(request)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return MoveParseRun(outputs=(), report=self.outcome)


def test_parse_move_reaches_the_move_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parse = RecordingMoveParse(build_move_report())
    monkeypatch.setattr(cli, "run_move_parse", parse)

    exit_code = cli.main(["parse", "bulbapedia", "move", "--title", "Shadow Ball (move)"])

    assert exit_code == cli.EXIT_SUCCESS
    assert parse.requests == [MoveParseRequest(titles=("Shadow Ball (move)",))]
    output = capsys.readouterr().out
    assert "pages parsed: 848" in output
    assert "owner nodes Machine: 2173" in output


def test_parse_move_exits_1_when_a_page_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "run_move_parse", RecordingMoveParse(build_move_report(1)))

    assert cli.main(["parse", "bulbapedia", "move"]) == cli.EXIT_FAILURE


@pytest.mark.parametrize(
    "error",
    [
        TableError("FLAG_OVERRIDES names dig, which is no in-scope move"),
        MachineFieldError("tm4 names 'X-Y', which is not part of Generation IV"),
        MachineConflictError("tm30-gold-silver from A and B"),
        SnapshotError("no PokeAPI snapshot"),
        MoveParseRunError("Titles that are not pinned move pages: ['X']"),
    ],
)
def test_parse_move_failure_prints_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    monkeypatch.setattr(cli, "run_move_parse", RecordingMoveParse(error))

    assert cli.main(["parse", "bulbapedia", "move"]) == cli.EXIT_FAILURE

    assert f"parse bulbapedia move failed: {error}" in capsys.readouterr().err


def build_ability_report(pages_failed: int = 0) -> AbilityParseReport:
    return AbilityParseReport(
        pages=(),
        pages_parsed=314,
        pages_skipped=0,
        pages_failed=pages_failed,
        skipped_per_reason={},
        notes=(),
        batch_counts=BatchCounts(owner_nodes={"Ability": 314}, stubs={}, edges={}),
        chunk_counts=BatchCounts(owner_nodes={"TextChunk": 2548}, stubs={}, edges={}),
        chunks_per_aspect={"effect": 1499, "flavor": 833, "trivia": 216},
        dropped_templates=(),
        removed_tables_total=0,
        removed_tables_per_page={},
        math_formulas_total=0,
        math_formulas_per_page={},
        abilities_per_category={},
        species_output_missing=False,
        holder_differences=(
            HolderDifference(
                ability_id="minds-eye", species_id="ursaluna", side=HolderSide.TABLE_ONLY
            ),
        ),
        unowned_species_stubs=(),
        abilities_without_pokeapi_row=("as-one", "cacophony"),
        snapshot_commit="8a92bfa",
        snapshot_files={},
    )


class RecordingAbilityParse:
    """Stands in for `cli.run_ability_parse` and records the requests it ran."""

    def __init__(self, outcome: AbilityParseReport | Exception) -> None:
        self.outcome = outcome
        self.requests: list[AbilityParseRequest] = []

    def __call__(self, request: AbilityParseRequest) -> AbilityParseRun:
        self.requests.append(request)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return AbilityParseRun(outputs=(), report=self.outcome)


def test_parse_ability_reaches_the_ability_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parse = RecordingAbilityParse(build_ability_report())
    monkeypatch.setattr(cli, "run_ability_parse", parse)

    exit_code = cli.main(["parse", "bulbapedia", "ability", "--title", "Natural Cure (Ability)"])

    assert exit_code == cli.EXIT_SUCCESS
    assert parse.requests == [AbilityParseRequest(titles=("Natural Cure (Ability)",))]
    output = capsys.readouterr().out
    assert "pages parsed: 314" in output
    assert "chunks: 2548" in output
    assert "cross-check table_only: 1" in output
    assert "unowned species stubs: 0" in output


def test_parse_ability_exits_1_when_a_page_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "run_ability_parse", RecordingAbilityParse(build_ability_report(1)))

    assert cli.main(["parse", "bulbapedia", "ability"]) == cli.EXIT_FAILURE


@pytest.mark.parametrize(
    "error",
    [
        SupCodeError("LA names 'Legends: Arceus', which is no A-Box VersionGroup"),
        CrossCheckError("cannot read species output 1.json"),
        SnapshotError("ability_prose.csv is missing from the snapshot"),
        AbilityParseRunError("Titles that are not pinned ability pages: ['X']"),
    ],
)
def test_parse_ability_failure_prints_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    monkeypatch.setattr(cli, "run_ability_parse", RecordingAbilityParse(error))

    assert cli.main(["parse", "bulbapedia", "ability"]) == cli.EXIT_FAILURE

    assert f"parse bulbapedia ability failed: {error}" in capsys.readouterr().err


def test_fetch_lists_the_valid_page_types(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["fetch", "bulbapedia", "moves"])

    error = capsys.readouterr().err
    assert all(page_type in error for page_type in ("ability", "item", "species"))


@pytest.mark.parametrize(
    "error",
    [
        BulbapediaAPIError("GET api.php for titles=X failed with HTTP 403"),
        FetchError("Category:Pokémon lists no page ending in ' (Pokémon)'"),
        PageStoreError("Cannot read manifest data/bulbapedia/manifest.json"),
        ExportError("Cannot read export missing.xml: No such file or directory"),
    ],
)
def test_fetch_failure_prints_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    arrange_fetch(monkeypatch, error)

    exit_code = cli.main(["fetch", "bulbapedia", "species"])

    captured = capsys.readouterr()
    assert exit_code == cli.EXIT_FAILURE
    assert f"fetch bulbapedia species failed: {error}" in captured.err
    assert captured.out == ""


def build_counts(owners: int, stubs: int, edges: int) -> BatchCounts:
    return BatchCounts(
        owner_nodes={"PokemonSpecies": owners}, stubs={"Type": stubs}, edges={"hasType": edges}
    )


def build_parse_report(failed_titles: tuple[str, ...] = ()) -> ParseReport:
    pages = (
        PageResult(
            title="Diglett (Pokémon)",
            page_id=2482,
            revision_id=4630045,
            status=PageStatus.PARSED,
            reason=None,
        ),
        PageResult(
            title="Browt (Pokémon)",
            page_id=352932,
            revision_id=4538484,
            status=PageStatus.SKIPPED,
            reason="no Pokémon Infobox",
        ),
        *(
            PageResult(
                title=title,
                page_id=1,
                revision_id=2,
                status=PageStatus.FAILED,
                reason="no A-Box node for type1",
            )
            for title in failed_titles
        ),
    )
    residue = (
        ResidueItem(
            id="2482:evolution:1",
            page_title="Diglett (Pokémon)",
            revision_id=4630045,
            kind=ResidueKind.EVOLUTION,
            section_path="Game data > Evolution data",
            form_ids=(),
            wikitext="x",
            text="x",
        ),
    )
    return ParseReport(
        pages=pages,
        pages_parsed=1,
        pages_skipped=1,
        pages_failed=len(failed_titles),
        species_counts=build_counts(2, 5, 17),
        evolution_counts=build_counts(1, 2, 3),
        chunk_counts=build_counts(4, 6, 8),
        chunks_per_aspect={"biology": 3, "trivia": 1},
        dropped_templates=(),
        removed_tables_total=0,
        removed_tables_per_page={},
        math_formulas_total=0,
        math_formulas_per_page={},
        pages_without_chunks=(),
        form_candidates=(),
        overrides_applied=(),
        notes=(),
        unowned_evolution_pairs=(),
        pages_without_learnset=(),
        evolutions_total=1,
        evolutions_structured=1,
        evolution_rule_share=1.0,
        mega_forms_with_stone=0,
        mega_form_changes=0,
        abox_stub_misses=0,
        evolution_species_stub_misses=0,
        residue=residue,
        encounters=build_encounter_report([], []),
    )


class RecordingParse:
    """Stands in for `cli.run_parse` and records the requests it ran."""

    def __init__(self, outcome: ParseReport | Exception) -> None:
        self.outcome = outcome
        self.requests: list[ParseRequest] = []

    def __call__(self, request: ParseRequest) -> ParseRun:
        self.requests.append(request)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return ParseRun(outputs=(), report=self.outcome)


def arrange_parse(
    monkeypatch: pytest.MonkeyPatch, outcome: ParseReport | Exception
) -> RecordingParse:
    parse = RecordingParse(outcome)
    monkeypatch.setattr(cli, "run_parse", parse)
    return parse


def test_parse_parses_its_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    parse = arrange_parse(monkeypatch, build_parse_report())

    cli.main(["parse", "bulbapedia", "species"])
    cli.main(["parse", "bulbapedia", "species", "--title", "A (Pokémon)", "--title", "B (Pokémon)"])

    assert parse.requests == [
        ParseRequest(),
        ParseRequest(titles=("A (Pokémon)", "B (Pokémon)")),
    ]


def test_parse_runs_without_neo4j_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in list(os.environ):
        if name.startswith("NEO4J_"):
            monkeypatch.delenv(name)

    def fail_on_settings() -> Settings:
        raise AssertionError("parse must not read the Neo4j settings")

    monkeypatch.setattr(cli, "get_settings", fail_on_settings)
    arrange_parse(monkeypatch, build_parse_report())

    exit_code = cli.main(["parse", "bulbapedia", "species"])

    assert exit_code == cli.EXIT_SUCCESS
    assert "parse bulbapedia species: done" in capsys.readouterr().out


def test_parse_prints_counts_and_residue_per_kind(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    arrange_parse(monkeypatch, build_parse_report())

    cli.main(["parse", "bulbapedia", "species"])

    lines = capsys.readouterr().out.splitlines()
    assert lines[:-1] == [
        "parse bulbapedia species: done",
        "pages parsed: 1",
        "pages skipped: 1",
        "pages failed: 0",
        "species owner nodes: 2",
        "species stubs: 5",
        "species edges: 17",
        "evolution owner nodes: 1",
        "evolution stubs: 2",
        "evolution edges: 3",
        "chunk owner nodes: 4",
        "chunk stubs: 6",
        "chunk edges: 8",
        "residue evolution: 1",
        "encounter facts: 0",
        "encounter owner nodes: 0",
        "encounter location stubs: 0",
        "encounter candidates: 0",
        "encounter locations: 0",
        "encounter not_a_location: 0",
        "encounter unknown_location: 0 titles, 0 links",
        f"location candidate file: {DEFAULT_OUTPUT_ROOT / CANDIDATE_FILE_NAME}",
    ]
    assert lines[-1].startswith("elapsed seconds: ")


def test_parse_exits_1_when_a_page_failed_and_names_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    arrange_parse(monkeypatch, build_parse_report(failed_titles=("Gamma (Pokémon)",)))

    exit_code = cli.main(["parse", "bulbapedia", "species"])

    assert exit_code == cli.EXIT_FAILURE
    assert "failed: Gamma (Pokémon): no A-Box node for type1" in capsys.readouterr().out


@pytest.mark.parametrize(
    "error",
    [
        ParseRunError("Titles that are not pinned: ['Ghost']"),
        OverrideError("FORM_OVERRIDES names pages that are not pinned: ['Ghost']"),
        OntologyError("Missing universe T-Box"),
        ABoxError("pkmn.ttl", ["bad"]),
        PageStoreError("No page file"),
    ],
)
def test_parse_reports_run_errors_with_exit_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    arrange_parse(monkeypatch, error)

    exit_code = cli.main(["parse", "bulbapedia", "species"])

    captured = capsys.readouterr()
    assert exit_code == cli.EXIT_FAILURE
    assert captured.err.startswith("parse bulbapedia species failed:")
    assert captured.out == ""


@pytest.mark.parametrize(
    ("argv", "invalid"),
    [
        (["parse", "bulbapedia", "trainer"], "'trainer'"),
        (["parse", "serebii", "species"], "'serebii'"),
    ],
)
def test_parse_rejects_unknown_choices(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    invalid: str,
) -> None:
    parse = arrange_parse(monkeypatch, build_parse_report())

    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)

    assert exit_info.value.code == 2
    assert f"invalid choice: {invalid}" in capsys.readouterr().err
    assert parse.requests == []


def test_describe_target_names_the_prefix_or_the_source_and_page_type() -> None:
    seed = argparse.Namespace(command="seed", prefix=PREFIX)
    ingest = argparse.Namespace(command="ingest", source="bulbapedia", page_type="species")

    assert cli.describe_target(seed) == PREFIX
    assert cli.describe_target(ingest) == "bulbapedia species"


class FakeClient:
    """A stand-in for `Neo4jGraphClient` that records its settings and closes cleanly."""

    def __init__(self, neo4j: Neo4jSettings) -> None:
        self.neo4j = neo4j
        self.is_closed = False

    async def __aenter__(self) -> "FakeClient":
        return self

    async def __aexit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.is_closed = True


SCHEMA_PREFIX = "pkmn"
SCHEMA_TEXT = "# Graph schema: Toy (pkmn)\n\n## Notes\n\nSchema notes.\n"
SCHEMA_CACHE_PATH = Path("data/schema/pkmn.json")


def build_schema_context(cache_status: CacheStatus = CacheStatus.HIT) -> SchemaContext:
    graph_schema = GraphSchema(
        universe=SCHEMA_PREFIX,
        node_labels=(
            NodeLabelSchema(label="Widget", count=2, ancestor_labels=("Entity",), properties=()),
        ),
        relationship_types=(),
        patterns=(),
    )
    return SchemaContext(
        graph_schema=graph_schema,
        notes="Schema notes.\n",
        text=SCHEMA_TEXT,
        cache_status=cache_status,
        cache_path=SCHEMA_CACHE_PATH,
    )


class RecordingSchemaRun:
    """Stands in for `cli.run_schema` and records the plugin and refresh flag it ran with."""

    def __init__(self, outcome: SchemaContext | Exception) -> None:
        self.outcome = outcome
        self.calls: list[tuple[UniversePlugin, bool]] = []

    async def __call__(
        self, settings: Settings, plugin: UniversePlugin, should_refresh: bool
    ) -> SchemaContext:
        self.calls.append((plugin, should_refresh))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def test_schema_parser_accepts_its_options() -> None:
    arguments = cli.build_parser().parse_args(["schema", SCHEMA_PREFIX, "--refresh", "--json"])

    assert (arguments.prefix, arguments.refresh, arguments.is_json) == (SCHEMA_PREFIX, True, True)


@pytest.mark.usefixtures("settings")
def test_schema_prints_the_text_and_a_status_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = RecordingSchemaRun(build_schema_context())
    monkeypatch.setattr(cli, "run_schema", run)

    exit_code = cli.main(["schema", SCHEMA_PREFIX])

    captured = capsys.readouterr()
    assert exit_code == cli.EXIT_SUCCESS
    assert captured.out == SCHEMA_TEXT
    assert re.fullmatch(r"schema pkmn: cache used in \d+\.\d\d s\n", captured.err)
    assert [(plugin.prefix, refresh) for plugin, refresh in run.calls] == [(SCHEMA_PREFIX, False)]


@pytest.mark.usefixtures("settings")
def test_schema_json_prints_the_schema_without_the_notes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    context = build_schema_context()
    run = RecordingSchemaRun(context)
    monkeypatch.setattr(cli, "run_schema", run)

    exit_code = cli.main(["schema", SCHEMA_PREFIX, "--json", "--refresh"])

    output = capsys.readouterr().out
    assert exit_code == cli.EXIT_SUCCESS
    assert GraphSchema.model_validate_json(output) == context.graph_schema
    assert "Schema notes" not in output
    assert run.calls[0][1] is True


@pytest.mark.usefixtures("settings")
def test_schema_of_an_unknown_prefix_fails_before_any_connection(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail_if_built(*arguments: object) -> None:
        raise AssertionError("the graph client was built")

    monkeypatch.setattr(cli, "Neo4jGraphClient", fail_if_built)

    exit_code = cli.main(["schema", PREFIX])

    captured = capsys.readouterr()
    assert exit_code == cli.EXIT_FAILURE
    assert f"schema {PREFIX} failed: Unknown universe '{PREFIX}'; known: pkmn" in captured.err
    assert captured.out == ""


@pytest.mark.usefixtures("settings")
@pytest.mark.parametrize(
    "error",
    [
        OntologyError("Missing universe T-Box universes/pkmn.ttl"),
        GraphConnectionError(CONNECTION_MESSAGE),
        SchemaIntrospectionError("Universe 'pkmn' has no nodes; run `muon seed pkmn` first"),
        SchemaCacheError("Failed to write schema cache data/schema/pkmn.json: disk full"),
    ],
)
def test_schema_failure_prints_the_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    monkeypatch.setattr(cli, "run_schema", RecordingSchemaRun(error))

    exit_code = cli.main(["schema", SCHEMA_PREFIX])

    captured = capsys.readouterr()
    assert exit_code == cli.EXIT_FAILURE
    assert f"schema {SCHEMA_PREFIX} failed: {error}" in captured.err
    assert SECRET not in captured.err
    assert captured.out == ""


@pytest.mark.parametrize(
    ("cache_status", "expected"),
    [
        (CacheStatus.HIT, "schema pkmn: cache used in 0.04 s"),
        (CacheStatus.MISSING, "schema pkmn: rebuilt (missing) in 0.04 s"),
        (CacheStatus.STALE, "schema pkmn: rebuilt (stale) in 0.04 s"),
        (CacheStatus.REFRESHED, "schema pkmn: rebuilt (refresh) in 0.04 s"),
        (
            CacheStatus.INVALID,
            f"schema pkmn: rebuilt (invalid: {SCHEMA_CACHE_PATH}) in 0.04 s",
        ),
    ],
)
def test_schema_status_line_names_how_the_schema_was_obtained(
    cache_status: CacheStatus, expected: str
) -> None:
    context = build_schema_context(cache_status)

    assert cli.format_schema_status(SCHEMA_PREFIX, context, 0.04) == expected


def arrange_validate(monkeypatch: pytest.MonkeyPatch, outcome: SweepReport | Exception) -> None:
    async def run(settings: Settings, prefix: str) -> SweepReport:
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(cli, "run_validate", run)
    monkeypatch.setattr(
        cli, "write_sweep_report", lambda report, prefix: Path(f"{prefix}-sweep-report.json")
    )


@pytest.mark.usefixtures("settings")
def test_validate_exits_0_for_a_clean_sweep(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    arrange_validate(monkeypatch, SweepReport(stubs={"Widget": ("a",)}))

    exit_code = cli.main(["validate", PREFIX])

    output = capsys.readouterr().out
    assert exit_code == cli.EXIT_SUCCESS
    assert f"validate {PREFIX}: clean" in output
    assert "Widget 1" in output
    assert f"report: {PREFIX}-sweep-report.json" in output


@pytest.mark.usefixtures("settings")
def test_validate_exits_1_and_lists_findings_for_a_failing_sweep(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = SweepReport(
        label_sets=(LabelSetFinding(labels=("A", "B"), count=2, sample_ids=("x", "y")),),
        edge_typing=(
            EdgeTypingFinding(relationship_type="HAS_A", end="end", count=1, sample_ids=("z",)),
        ),
    )
    arrange_validate(monkeypatch, report)

    exit_code = cli.main(["validate", PREFIX])

    output = capsys.readouterr().out
    assert exit_code == cli.EXIT_FAILURE
    assert f"validate {PREFIX}: failing" in output
    assert "A+B: 2 nodes (x, y)" in output
    assert "HAS_A end: 1 relationships (z)" in output


@pytest.mark.usefixtures("settings")
def test_validate_failure_prints_the_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    error = GraphConnectionError(CONNECTION_MESSAGE)
    arrange_validate(monkeypatch, error)

    exit_code = cli.main(["validate", PREFIX])

    assert exit_code == cli.EXIT_FAILURE
    assert f"validate {PREFIX} failed: {error}" in capsys.readouterr().err


def build_item_report(pages_failed: int = 0) -> ItemParseReport:
    return ItemParseReport(
        pages=(),
        pages_parsed=1436,
        pages_skipped=767,
        pages_failed=pages_failed,
        skipped_per_reason={
            "no_item_infobox": 182,
            "no_main_series_bag_row": 247,
            "machine_page": 338,
        },
        items_per_class={"Berry": 96, "HeldItem": 310, "Item": 1030},
        items_per_category={},
        notes=(),
        absent_fling_power=867,
        flavor_edges=181,
        batch_counts=BatchCounts(owner_nodes={"Item": 1030}, stubs={}, edges={}),
        chunk_counts=BatchCounts(owner_nodes={"TextChunk": 8249}, stubs={}, edges={}),
        chunks_per_aspect={"effect": 3930, "flavor": 3707, "trivia": 612},
        mentions=4429,
        dropped_templates=(),
        removed_tables_total=0,
        math_formulas_total=0,
        unknown_codes=(),
        missing_stub_sources=("move",),
        unowned_stub_ids=("moon-stone",),
    )


class RecordingItemParse:
    """Stands in for `cli.run_item_parse` and records the requests it ran."""

    def __init__(self, outcome: ItemParseReport | Exception) -> None:
        self.outcome = outcome
        self.requests: list[ItemParseRequest] = []

    def __call__(self, request: ItemParseRequest) -> ItemParseRun:
        self.requests.append(request)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return ItemParseRun(outputs=(), report=self.outcome)


def test_parse_item_reaches_the_item_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parse = RecordingItemParse(build_item_report())
    monkeypatch.setattr(cli, "run_item_parse", parse)

    exit_code = cli.main(["parse", "bulbapedia", "item", "--title", "Black Sludge"])

    assert exit_code == cli.EXIT_SUCCESS
    assert parse.requests == [ItemParseRequest(titles=("Black Sludge",))]
    output = capsys.readouterr().out
    assert "pages parsed: 1436" in output
    assert "skipped machine_page: 338" in output
    assert "chunks: 8249" in output
    assert "stub source missing: move" in output
    assert "unowned item stubs: 1" in output
    assert "unowned: moon-stone" in output


def test_parse_item_exits_1_when_a_page_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "run_item_parse", RecordingItemParse(build_item_report(1)))

    assert cli.main(["parse", "bulbapedia", "item"]) == cli.EXIT_FAILURE


@pytest.mark.parametrize(
    "error",
    [
        GameCodeError("SV names 'Scarlet-Violet', which is no A-Box VersionGroup"),
        ItemParseRunError("Titles that are not pinned item pages: ['X']"),
    ],
)
def test_parse_item_failure_prints_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    monkeypatch.setattr(cli, "run_item_parse", RecordingItemParse(error))

    assert cli.main(["parse", "bulbapedia", "item"]) == cli.EXIT_FAILURE

    assert f"parse bulbapedia item failed: {error}" in capsys.readouterr().err


def build_location_report() -> LocationParseReport:
    return LocationParseReport(
        pages=(),
        pages_parsed=1233,
        pages_skipped=1099,
        pages_failed=0,
        skipped_per_reason={"redirect": 20, "no_location_infobox": 973, "not_core_series": 106},
        locations_per_class={"route": 260, "settlement": 151},
        notes=(),
        areas=613,
        batch_counts=BatchCounts(
            owner_nodes={"Route": 260}, stubs={"Route": 5}, edges={"locatedIn": 9}
        ),
        duplicate_ids=(),
        unowned_stub_titles=("Cave of Origin",),
        candidate_count=2920,
        chunk_counts=BatchCounts(owner_nodes={"TextChunk": 9}, stubs={}, edges={"describes": 9}),
        chunks_per_aspect={"geography": 7, "trivia": 2},
        mentions=4,
        unresolved_mentions=1,
        dropped_templates=(),
        removed_tables_total=0,
        math_formulas_total=0,
        long_chunks=(),
        find_counts=BatchCounts(owner_nodes={"ItemFind": 3}, stubs={}, edges={"hasFind": 3}),
        finds_per_method={"none": 2, "rock-smash": 1},
        hidden_finds=1,
        find_skips={"machine_find": 4, "skipped_heading": 0},
        duplicate_finds=2,
        item_stub_names=("Moon Stone",),
        is_item_source_missing=True,
        pokeapi_unmatched=("canalave-city", "sinnoh-route-218"),
        is_pokeapi_source_missing=False,
        encounter_counts=BatchCounts(
            owner_nodes={"Encounter": 7}, stubs={}, edges={"atLocation": 7}
        ),
        encounters_per_kind={"wild/none": 5, "wild/surf": 2},
        encounter_skips={"trade": 3, "form_row": 1},
        unmapped_encounter_values={"Rippling": 4},
        merged_encounters=2,
        duplicate_encounters=1,
        unresolved_species=("Any",),
        coverage_pairs=6,
    )


def test_parse_location_reaches_the_location_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    requests: list[LocationParseRequest] = []

    def parse(request: LocationParseRequest) -> LocationParseRun:
        requests.append(request)
        return LocationParseRun(outputs=(), report=build_location_report(), candidates=())

    monkeypatch.setattr(cli, "run_location_parse", parse)

    exit_code = cli.main(["parse", "bulbapedia", "location", "--title", "Mount Coronet"])

    assert exit_code == cli.EXIT_SUCCESS
    assert requests == [LocationParseRequest(titles=("Mount Coronet",))]
    output = capsys.readouterr().out
    assert "parse bulbapedia location: done" in output
    assert "pages parsed: 1233" in output
    assert "skipped not_core_series: 106" in output
    assert "areas: 613" in output
    assert "chunks: 9" in output
    assert "item finds: 3" in output
    assert "finds rock-smash: 1" in output
    assert "find skips machine_find: 4" in output
    assert "item source missing: item" in output
    assert "pokeapi locations with no owner: 2" in output
    assert "encounters: 7" in output
    assert "encounters wild/surf: 2" in output
    assert "encounter skips trade: 3" in output
    assert "merged encounters: 2" in output
    assert "coverage pairs: 6" in output
    assert "mentions: 4 (1 unresolved)" in output
    assert "candidates: 2920" in output
    assert "unowned location stubs: 1" in output


def build_plan_header(rejected: tuple[Rejection, ...] = ()) -> PlanHeader:
    return PlanHeader(
        universe="pkmn",
        run_id="20260101-000000-bulbapedia-species",
        run_label="bulbapedia-species",
        tbox_hash="t",
        shapes_hash="s",
        producer="bulbapedia-species",
        replaced=("101", "102"),
        units=2,
        totals=PlanTotals(relationships={"CAN_LEARN": ChangeCounts(removed=4)}),
        losses={"extract-residue": LossCounts(properties=1, relationships=2)},
        rejected=rejected,
        differences=0,
        changes_hash="c",
    )


def arrange_ingest(
    monkeypatch: pytest.MonkeyPatch, outcome: PlanHeader | Exception, pages_failed: int = 0
) -> list[IngestRequest]:
    """Replace the parse, the pins, the client and the planner of a species ingest."""
    report = build_parse_report(failed_titles=("Broken",) * pages_failed)
    run = ParseRun(outputs=(), report=report)
    requests: list[IngestRequest] = []

    async def fake_plan(client: Any, run: ParseRun, request: IngestRequest) -> PlanHeader:
        requests.append(request)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(cli, "run_parse", lambda request: run)
    monkeypatch.setattr(cli, "read_pins", lambda page_type: ())
    monkeypatch.setattr(cli, "Neo4jGraphClient", FakeClient)
    monkeypatch.setattr(cli, "plan_species", fake_plan)
    return requests


INGEST_ARGV = ["ingest", "bulbapedia", "species"]


@pytest.mark.parametrize("page_type", ["species", "move", "ability", "item", "location"])
def test_ingest_parses_every_page_type_and_takes_no_plan_flag(page_type: str) -> None:
    parser = cli.build_parser()

    arguments = parser.parse_args(["ingest", "bulbapedia", page_type])

    assert cli.build_ingest_pipeline(arguments.page_type)
    with pytest.raises(SystemExit):
        parser.parse_args(["ingest", "bulbapedia", page_type, "--plan"])


@pytest.mark.usefixtures("settings")
def test_ingest_prints_the_plan_and_what_others_lose(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    requests = arrange_ingest(monkeypatch, build_plan_header())

    exit_code = cli.main([*INGEST_ARGV, "--title", "Alpha"])

    output = capsys.readouterr().out
    assert exit_code == cli.EXIT_SUCCESS
    assert [request.titles for request in requests] == [("Alpha",)]
    assert "bulbapedia-species" in output
    assert "pages replaced: 2" in output
    assert "written by extract-residue: 1 properties, 2 relationships" in output
    assert "relationships CAN_LEARN: 0 added, 0 changed, 4 removed" in output


@pytest.mark.usefixtures("settings")
def test_ingest_with_a_rejected_page_exits_1_and_lists_its_violations(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    violation = Violation(rule_id="S1", message="no number")
    arrange_ingest(
        monkeypatch, build_plan_header((Rejection(page="101", violations=(violation,)),))
    )

    exit_code = cli.main(INGEST_ARGV)

    assert exit_code == cli.EXIT_FAILURE
    assert "rejected: page 101: S1: no number" in capsys.readouterr().out


@pytest.mark.usefixtures("settings")
def test_ingest_exits_1_when_a_page_failed_to_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    arrange_ingest(monkeypatch, build_plan_header(), pages_failed=1)

    assert cli.main(INGEST_ARGV) == cli.EXIT_FAILURE


@pytest.mark.usefixtures("settings")
@pytest.mark.parametrize(
    "error", [MissingSeedError([NodeRef(class_iri="x#Type", id="fire")]), PlanError("exists")]
)
def test_ingest_reports_run_errors_with_exit_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    arrange_ingest(monkeypatch, error)

    exit_code = cli.main(INGEST_ARGV)

    assert exit_code == cli.EXIT_FAILURE
    assert "ingest bulbapedia species failed:" in capsys.readouterr().err


@pytest.mark.usefixtures("settings")
def test_apply_prints_the_report(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = ApplyReport(
        totals=PlanTotals(nodes={"Move": ChangeCounts(added=3)}),
        counters={"nodes_created": 3},
        census={"nodes": {"Move": 3}, "relationships": {}},
    )

    async def run(
        settings: Settings, plan_dir: Path, on_progress: Callable[[PlanProgress], None]
    ) -> ApplyReport:
        return report

    monkeypatch.setattr(cli, "run_apply", run)

    exit_code = cli.main(["apply", "plan-folder"])

    output = capsys.readouterr().out
    assert exit_code == cli.EXIT_SUCCESS
    assert "apply plan-folder: done" in output
    assert "nodes Move: 3 added, 0 changed, 0 removed" in output
    assert "nodes created: 3" in output
    assert "census nodes Move: 3" in output


@pytest.mark.usefixtures("settings")
@pytest.mark.parametrize("has_labels", [False, True])
def test_summary_prints_the_tables(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], has_labels: bool
) -> None:
    summary = GraphSummary(
        (UniverseSummary("pkmn", 3, UniverseCensus({"Move": 3}, {"HAS_TYPE": 2})),),
        node_count=4,
        relationship_count=2,
    )

    async def run(settings: Settings) -> GraphSummary:
        return summary

    monkeypatch.setattr(cli, "run_summary", run)

    exit_code = cli.main(["summary", *(["--labels"] if has_labels else [])])

    output = capsys.readouterr().out
    assert exit_code == cli.EXIT_SUCCESS
    assert "pkmn" in output
    assert "graph (all)" in output
    assert ("nodes per label" in output) is has_labels
