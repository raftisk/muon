import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from muon.config import (
    DEFAULT_EXTRACTION_CONCURRENCY,
    DEFAULT_MAX_RETRIES,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_SCHEMA_CACHE_DIR,
    DEFAULT_UNIVERSES_DIR,
    PROJECT_ROOT,
    AgentSettings,
    AgentStep,
    ApiSettings,
    EmbeddingSettings,
    ExtractionSettings,
    LLMSettings,
    ModelChoice,
    Neo4jSettings,
    OntologySettings,
    Settings,
    UniverseSettings,
    get_settings,
    load_agent_settings,
    load_extraction_settings,
)

ENV_PREFIXES = ("NEO4J_", "MUON_")
PASSWORD = "file-secret"
LLM_KEY = "llm-secret"


@pytest.fixture(autouse=True)
def clear_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith(ENV_PREFIXES):
            monkeypatch.delenv(name)


@pytest.fixture
def env_file(tmp_path: Path) -> Path:
    path = tmp_path / ".env"
    path.write_text(
        "NEO4J_URI=neo4j://file-host:7687\n"
        "NEO4J_USERNAME=file-user\n"
        f"NEO4J_PASSWORD={PASSWORD}\n"
        "NEO4J_DATABASE=filedb\n"
    )
    return path


@pytest.fixture
def fresh_settings_cache() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_loads_values_from_env_file(env_file: Path) -> None:
    settings = Neo4jSettings(_env_file=env_file)

    assert settings.uri == "neo4j://file-host:7687"
    assert settings.username == "file-user"
    assert settings.password.get_secret_value() == PASSWORD
    assert settings.database == "filedb"


def test_password_hidden_in_repr(env_file: Path) -> None:
    settings = Neo4jSettings(_env_file=env_file)

    assert PASSWORD not in repr(settings)


def test_env_var_overrides_env_file(env_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_URI", "neo4j://env-host:7687")

    settings = Neo4jSettings(_env_file=env_file)

    assert settings.uri == "neo4j://env-host:7687"


def test_missing_required_variable_names_it(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("NEO4J_URI=neo4j://file-host:7687\nNEO4J_USERNAME=file-user\n")

    with pytest.raises(ValidationError, match="password"):
        Neo4jSettings(_env_file=path)


@pytest.mark.usefixtures("fresh_settings_cache")
def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_URI", "neo4j://env-host:7687")
    monkeypatch.setenv("NEO4J_USERNAME", "env-user")
    monkeypatch.setenv("NEO4J_PASSWORD", "env-secret")

    assert get_settings() is get_settings()


def test_ontology_dir_defaults_to_repo_ontology(tmp_path: Path) -> None:
    settings = OntologySettings(_env_file=tmp_path / ".env")

    assert settings.ontology_dir == PROJECT_ROOT / "ontology"


def test_ontology_dir_env_var_overrides_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUON_ONTOLOGY_DIR", str(tmp_path))

    settings = OntologySettings(_env_file=tmp_path / ".env")

    assert settings.ontology_dir == tmp_path


@pytest.fixture
def provider_env_file(tmp_path: Path) -> Path:
    path = tmp_path / ".env"
    path.write_text(
        "MUON_LLM_BASE_URL=https://chat.test/v1\n"
        f"MUON_LLM_API_KEY={LLM_KEY}\n"
        "MUON_EXTRACTION_MODEL=extraction-model\n"
        "MUON_EMBEDDING_MODEL=embed-model\n"
    )
    return path


def test_llm_settings_load_from_env_file(provider_env_file: Path) -> None:
    settings = LLMSettings(_env_file=provider_env_file)

    assert settings.base_url == "https://chat.test/v1"
    assert settings.api_key.get_secret_value() == LLM_KEY


def test_each_use_names_its_own_model(provider_env_file: Path) -> None:
    assert ExtractionSettings(_env_file=provider_env_file).model == "extraction-model"
    assert EmbeddingSettings(_env_file=provider_env_file).model == "embed-model"


def test_llm_settings_default_to_sdk_timeout_and_retries(provider_env_file: Path) -> None:
    settings = LLMSettings(_env_file=provider_env_file)

    assert settings.timeout == DEFAULT_REQUEST_TIMEOUT_SECONDS
    assert settings.max_retries == DEFAULT_MAX_RETRIES


def test_llm_api_key_hidden_in_repr(provider_env_file: Path) -> None:
    assert LLM_KEY not in repr(LLMSettings(_env_file=provider_env_file))


def test_missing_extraction_model_names_it(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="model"):
        ExtractionSettings(_env_file=tmp_path / ".env")


@pytest.mark.parametrize(
    ("values", "model_label", "reasoning_label"),
    [
        ({}, "extraction-model", "provider default"),
        ({"reasoning": "high"}, "extraction-model@high", "high"),
        ({"reasoning": "none"}, "extraction-model@none", "none"),
    ],
)
def test_extraction_labels_hold_a_set_level(
    provider_env_file: Path, values: dict[str, str], model_label: str, reasoning_label: str
) -> None:
    settings = ExtractionSettings(_env_file=provider_env_file, **values)

    assert settings.model_label == model_label
    assert settings.reasoning_label == reasoning_label


def test_extraction_reasoning_reads_from_env_and_rejects_an_unknown_level(
    provider_env_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUON_EXTRACTION_REASONING", "low")
    assert ExtractionSettings(_env_file=provider_env_file).reasoning == "low"
    monkeypatch.setenv("MUON_EXTRACTION_REASONING", "fast")

    with pytest.raises(ValidationError, match="reasoning"):
        ExtractionSettings(_env_file=provider_env_file)


def test_extraction_concurrency_has_a_default_and_reads_from_env(
    provider_env_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert (
        ExtractionSettings(_env_file=provider_env_file).concurrency
        == DEFAULT_EXTRACTION_CONCURRENCY
    )
    monkeypatch.setenv("MUON_EXTRACTION_CONCURRENCY", "8")

    assert ExtractionSettings(_env_file=provider_env_file).concurrency == 8


def test_extraction_concurrency_rejects_zero(
    provider_env_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUON_EXTRACTION_CONCURRENCY", "0")

    with pytest.raises(ValidationError, match="concurrency"):
        ExtractionSettings(_env_file=provider_env_file)


def test_embedding_dimensions_unset_is_none(provider_env_file: Path) -> None:
    settings = EmbeddingSettings(_env_file=provider_env_file)

    assert settings.dimensions is None


def test_embedding_dimensions_read_from_env(
    provider_env_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUON_EMBEDDING_DIMENSIONS", "1024")

    settings = EmbeddingSettings(_env_file=provider_env_file)

    assert settings.dimensions == 1024


def test_embedding_dimensions_reject_zero(
    provider_env_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUON_EMBEDDING_DIMENSIONS", "0")

    with pytest.raises(ValidationError, match="dimensions"):
        EmbeddingSettings(_env_file=provider_env_file)


def test_settings_aggregate_holds_no_provider_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_URI", "neo4j://env-host:7687")
    monkeypatch.setenv("NEO4J_USERNAME", "env-user")
    monkeypatch.setenv("NEO4J_PASSWORD", "env-secret")

    settings = Settings()

    assert set(Settings.model_fields) == {"neo4j", "ontology", "universes"}
    assert settings.neo4j.uri == "neo4j://env-host:7687"


def test_universe_settings_default_to_repo_folders(tmp_path: Path) -> None:
    settings = UniverseSettings(_env_file=tmp_path / ".env")

    assert settings.universes_dir == DEFAULT_UNIVERSES_DIR == PROJECT_ROOT / "muon" / "universes"
    assert settings.schema_cache_dir == DEFAULT_SCHEMA_CACHE_DIR == PROJECT_ROOT / "data" / "schema"


def test_universe_env_vars_override_the_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUON_UNIVERSES_DIR", str(tmp_path / "plugins"))
    monkeypatch.setenv("MUON_SCHEMA_CACHE_DIR", str(tmp_path / "cache"))

    settings = UniverseSettings(_env_file=tmp_path / ".env")

    assert settings.universes_dir == tmp_path / "plugins"
    assert settings.schema_cache_dir == tmp_path / "cache"


def test_settings_build_with_only_neo4j_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_URI", "neo4j://env-host:7687")
    monkeypatch.setenv("NEO4J_USERNAME", "env-user")
    monkeypatch.setenv("NEO4J_PASSWORD", "env-secret")

    settings = Settings()

    assert settings.universes.universes_dir == DEFAULT_UNIVERSES_DIR


def build_agent_settings(**overrides: object) -> AgentSettings:
    return AgentSettings(
        _env_file=None,
        default_model="m",
        **overrides,
    )


def test_agent_settings_default_limits() -> None:
    settings = build_agent_settings()

    assert settings.max_tool_calls == 10
    assert settings.max_cypher_calls == 2


def test_agent_env_vars_override_the_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MUON_AGENT_DEFAULT_MODEL", "m")
    monkeypatch.setenv("MUON_AGENT_MAX_CYPHER_CALLS", "4")

    assert AgentSettings(_env_file=None).max_cypher_calls == 4


def test_agent_settings_reject_zero_tool_calls() -> None:
    with pytest.raises(ValidationError):
        build_agent_settings(max_tool_calls=0)


def test_settings_build_without_agent_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_URI", "neo4j://env-host:7687")
    monkeypatch.setenv("NEO4J_USERNAME", "env-user")
    monkeypatch.setenv("NEO4J_PASSWORD", "env-secret")

    assert "agent" not in Settings.model_fields
    Settings()


def test_agent_step_models_fall_back_to_the_model() -> None:
    settings = build_agent_settings()

    assert [settings.model_for(step) for step in AgentStep] == ["m", "m", "m"]


def test_agent_step_models_override_the_model() -> None:
    settings = build_agent_settings(resolve_model="s", retrieve_model="r", generate_model="g")

    assert [settings.model_for(step) for step in AgentStep] == ["s", "r", "g"]


def test_agent_step_values_name_the_steps_in_pipeline_order() -> None:
    assert [step.value for step in AgentStep] == ["resolve", "retrieve", "generate"]


def test_one_step_model_leaves_the_others_on_the_model() -> None:
    settings = build_agent_settings(resolve_model="s")

    assert settings.model_for(AgentStep.RESOLVE) == "s"
    assert settings.model_for(AgentStep.RETRIEVE) == "m"


def test_resolve_settings_read_from_the_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MUON_AGENT_DEFAULT_MODEL", "m")
    monkeypatch.setenv("MUON_AGENT_RESOLVE_MODEL", "small")
    monkeypatch.setenv("MUON_AGENT_RESOLVE_REASONING", "low")

    settings = AgentSettings(_env_file=None)

    assert settings.model_for(AgentStep.RESOLVE) == "small"
    assert settings.reasoning_for(AgentStep.RESOLVE) == "low"


def test_agent_reasoning_levels_default_to_the_none_level() -> None:
    settings = build_agent_settings()

    assert [settings.reasoning_for(step) for step in AgentStep] == ["none", "none", "none"]


def test_agent_reasoning_level_reads_from_the_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MUON_AGENT_DEFAULT_MODEL", "m")
    monkeypatch.setenv("MUON_AGENT_GENERATE_REASONING", "medium")

    assert AgentSettings(_env_file=None).generate_reasoning == "medium"


def test_agent_settings_reject_an_unknown_reasoning_level() -> None:
    with pytest.raises(ValidationError, match="retrieve_reasoning"):
        build_agent_settings(retrieve_reasoning="fast")


def test_a_choice_wins_over_the_env_and_the_env_over_the_file(
    provider_env_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(ExtractionSettings.model_config, "env_file", provider_env_file)
    assert load_extraction_settings(ModelChoice()).model == "extraction-model"
    monkeypatch.setenv("MUON_EXTRACTION_MODEL", "env-model")
    monkeypatch.setenv("MUON_EXTRACTION_REASONING", "low")
    assert load_extraction_settings(ModelChoice()).model_label == "env-model@low"

    assert load_extraction_settings(ModelChoice(model="flag")).model_label == "flag@low"
    assert load_extraction_settings(ModelChoice(reasoning="high")).model_label == "env-model@high"


def test_a_chosen_model_needs_no_model_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    for settings in (ExtractionSettings, AgentSettings):
        monkeypatch.setitem(settings.model_config, "env_file", None)
    choice = ModelChoice(model="flag")

    assert load_extraction_settings(choice).model == "flag"
    agent = load_agent_settings(choice)
    assert [agent.model_for(step) for step in AgentStep] == ["flag"] * 3
    assert [agent.reasoning_for(step) for step in AgentStep] == ["none"] * 3


def test_api_settings_default_to_localhost_and_the_toki_origin() -> None:
    settings = ApiSettings(_env_file=None)

    assert settings.host == "127.0.0.1"
    assert settings.port == 8000
    assert settings.cors_origins == ["http://localhost:5173"]


def test_api_cors_origins_split_on_commas() -> None:
    settings = ApiSettings(_env_file=None, cors_origins="http://a.test, https://b.test:3000")

    assert settings.cors_origins == ["http://a.test", "https://b.test:3000"]


@pytest.mark.parametrize("origin", ["localhost:5173", "http://x/path"])
def test_api_cors_origins_reject_a_bad_origin(origin: str) -> None:
    with pytest.raises(ValidationError):
        ApiSettings(_env_file=None, cors_origins=origin)
