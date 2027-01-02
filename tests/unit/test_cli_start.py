import argparse
from functools import partial
from typing import Any

import pytest

from muon import cli
from muon.config import (
    AgentSettings,
    LLMSettings,
    Neo4jSettings,
    OntologySettings,
    Settings,
    UniverseSettings,
)
from muon.plugins import UniverseRegistry

MODEL_ENV = {
    "MUON_LLM_BASE_URL": "https://a.test/v1",
    "MUON_LLM_API_KEY": "secret",
    "MUON_AGENT_DEFAULT_MODEL": "model",
}


NEO4J_URI = "neo4j://x"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "secret"


def build_settings() -> Settings:
    return Settings.model_construct(
        neo4j=Neo4jSettings(
            uri=NEO4J_URI, username=NEO4J_USERNAME, password=NEO4J_PASSWORD, _env_file=None
        ),
        universes=UniverseSettings(),
        ontology=OntologySettings(),
    )


def record_server(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(cli.uvicorn, "run", lambda app, **options: calls.append(options))
    monkeypatch.setattr(cli, "discover_universes", lambda *args: UniverseRegistry({}))
    monkeypatch.setattr(cli, "select_universe", lambda registry, requested: None)
    return calls


def test_start_parser_takes_host_and_port() -> None:
    arguments = cli.build_parser().parse_args(["start", "--host", "0.0.0.0", "--port", "9000"])

    assert (arguments.host, arguments.port) == ("0.0.0.0", 9000)


@pytest.mark.parametrize("flag", ["--model", "--reasoning"])
def test_start_takes_no_model_flag(flag: str) -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["start", flag, "low"])


def test_start_runs_uvicorn_on_the_given_port(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = record_server(monkeypatch)
    for name, value in MODEL_ENV.items():
        monkeypatch.setenv(name, value)
    arguments = argparse.Namespace(command="start", host=None, port=9000)

    exit_code = cli.execute_start(build_settings(), arguments)

    assert exit_code == cli.EXIT_SUCCESS
    assert calls[0]["port"] == 9000
    assert calls[0]["host"] == "127.0.0.1"


@pytest.mark.parametrize("variable", list(MODEL_ENV))
def test_start_without_a_variable_fails_before_the_port_opens(
    variable: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = record_server(monkeypatch)
    for name, value in MODEL_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(variable)
    monkeypatch.setattr(cli, "LLMSettings", partial(LLMSettings, _env_file=None))
    monkeypatch.setitem(AgentSettings.model_config, "env_file", None)
    arguments = argparse.Namespace(command="start", host=None, port=None)

    exit_code = cli.execute_start(build_settings(), arguments)

    assert exit_code == cli.EXIT_FAILURE
    assert f"missing or invalid settings: {variable}" in capsys.readouterr().err
    assert calls == []
