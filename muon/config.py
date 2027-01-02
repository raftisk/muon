"""Application settings.

Values load from environment variables first and the repo-root `.env` second, so an
exported variable always overrides the file. Each layer owns one settings group.
"""

import functools
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_ONTOLOGY_DIR = PROJECT_ROOT / "ontology"
DEFAULT_UNIVERSES_DIR = PROJECT_ROOT / "muon" / "universes"
DEFAULT_SCHEMA_CACHE_DIR = PROJECT_ROOT / "data" / "schema"

DEFAULT_DATABASE = "neo4j"
DEFAULT_CONNECTION_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_CONNECTION_POOL_SIZE = 100

# Equal to the openai SDK defaults, so unset values behave like a plain client.
DEFAULT_REQUEST_TIMEOUT_SECONDS = 600.0
DEFAULT_MAX_RETRIES = 2

DEFAULT_EXTRACTION_CONCURRENCY = 4

DEFAULT_MAX_TOOL_CALLS = 10
DEFAULT_MAX_CYPHER_CALLS = 2

DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8000
DEFAULT_CORS_ORIGIN = "http://localhost:5173"
ALLOWED_ORIGIN_SCHEMES = ("http", "https")
MAX_PORT = 65535

# The values mirror `openai.types.shared.ReasoningEffort`.
ReasoningLevel = Literal["none", "low", "medium", "high", "xhigh", "max"]
DEFAULT_REASONING: ReasoningLevel = "none"
LEVEL_SEPARATOR = "@"
PROVIDER_DEFAULT_LABEL = "provider default"


class Neo4jSettings(BaseSettings):
    """Connection settings for the Neo4j instance, read from `NEO4J_*` variables."""

    model_config = SettingsConfigDict(env_prefix="NEO4J_", env_file=ENV_FILE, extra="ignore")

    uri: str
    username: str
    password: SecretStr
    database: str = DEFAULT_DATABASE
    connection_timeout: float = DEFAULT_CONNECTION_TIMEOUT_SECONDS  # seconds
    max_connection_pool_size: int = DEFAULT_MAX_CONNECTION_POOL_SIZE


class OntologySettings(BaseSettings):
    """Location of the ontology files, read from `MUON_*` variables."""

    model_config = SettingsConfigDict(env_prefix="MUON_", env_file=ENV_FILE, extra="ignore")

    ontology_dir: Path = DEFAULT_ONTOLOGY_DIR


class UniverseSettings(BaseSettings):
    """Locations of the universe plugins and the schema cache, read from `MUON_*` variables."""

    model_config = SettingsConfigDict(env_prefix="MUON_", env_file=ENV_FILE, extra="ignore")

    universes_dir: Path = DEFAULT_UNIVERSES_DIR
    schema_cache_dir: Path = DEFAULT_SCHEMA_CACHE_DIR


class LLMSettings(BaseSettings):
    """Connection of every model call, read from `MUON_LLM_*` variables.

    It names 1 OpenAI-compatible endpoint. The model comes from the settings of each use.
    """

    model_config = SettingsConfigDict(env_prefix="MUON_LLM_", env_file=ENV_FILE, extra="ignore")

    base_url: str
    api_key: SecretStr
    timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS  # seconds
    max_retries: int = DEFAULT_MAX_RETRIES


class ExtractionSettings(BaseSettings):
    """Model of `muon extract`, read from `MUON_EXTRACTION_*` variables.

    `reasoning` is `None` when unset. No level is sent then, so the provider default applies.
    `concurrency` caps the direct calls of a run at one time.
    """

    model_config = SettingsConfigDict(
        env_prefix="MUON_EXTRACTION_", env_file=ENV_FILE, extra="ignore"
    )

    model: str
    reasoning: ReasoningLevel | None = None
    concurrency: int = Field(default=DEFAULT_EXTRACTION_CONCURRENCY, ge=1)

    @property
    def model_label(self) -> str:
        """The model, with its level when one is set. It tells the answers of 2 levels apart."""
        return f"{self.model}{self.level_suffix}"

    @property
    def level_suffix(self) -> str:
        return "" if self.reasoning is None else f"{LEVEL_SEPARATOR}{self.reasoning}"

    @property
    def reasoning_label(self) -> str:
        return self.reasoning or PROVIDER_DEFAULT_LABEL


class EmbeddingSettings(BaseSettings):
    """Embedding model, read from `MUON_EMBEDDING_*` variables.

    `dimensions` is `None` when unset, so callers omit the parameter for models that
    reject it.
    """

    model_config = SettingsConfigDict(
        env_prefix="MUON_EMBEDDING_", env_file=ENV_FILE, extra="ignore"
    )

    model: str
    dimensions: int | None = Field(default=None, gt=0)


class AgentStep(StrEnum):
    """The model steps of `ask()`, in pipeline order."""

    RESOLVE = "resolve"
    RETRIEVE = "retrieve"
    GENERATE = "generate"


class AgentSettings(BaseSettings):
    """Agent models and loop limits, read from `MUON_AGENT_*` variables.

    `max_tool_calls` caps all tool calls of 1 question, `max_cypher_calls` caps the
    `run_cypher` calls.

    The 3 steps are `AgentStep.RESOLVE`, `RETRIEVE` and `GENERATE`. `resolve_model`,
    `retrieve_model` and `generate_model` override `default_model` for their step, and an
    unset one falls back to `default_model`. Each reasoning level defaults to `"none"`, so
    the provider default never applies. Read them through `model_for` and `reasoning_for`.
    """

    model_config = SettingsConfigDict(env_prefix="MUON_AGENT_", env_file=ENV_FILE, extra="ignore")

    max_tool_calls: int = Field(default=DEFAULT_MAX_TOOL_CALLS, gt=0)
    max_cypher_calls: int = Field(default=DEFAULT_MAX_CYPHER_CALLS, gt=0)
    default_model: str
    resolve_model: str | None = None
    retrieve_model: str | None = None
    generate_model: str | None = None
    resolve_reasoning: ReasoningLevel = DEFAULT_REASONING
    retrieve_reasoning: ReasoningLevel = DEFAULT_REASONING
    generate_reasoning: ReasoningLevel = DEFAULT_REASONING

    def model_for(self, step: AgentStep) -> str:
        """Return the model of `step`, or `default_model` when the step sets none."""
        match step:
            case AgentStep.RESOLVE:
                return self.resolve_model or self.default_model
            case AgentStep.RETRIEVE:
                return self.retrieve_model or self.default_model
            case AgentStep.GENERATE:
                return self.generate_model or self.default_model

    def reasoning_for(self, step: AgentStep) -> ReasoningLevel:
        match step:
            case AgentStep.RESOLVE:
                return self.resolve_reasoning
            case AgentStep.RETRIEVE:
                return self.retrieve_reasoning
            case AgentStep.GENERATE:
                return self.generate_reasoning


@dataclass(frozen=True)
class ModelChoice:
    """The model and level given on a command line. `None` leaves a value to the variables."""

    model: str | None = None
    reasoning: ReasoningLevel | None = None


def load_extraction_settings(choice: ModelChoice) -> ExtractionSettings:
    """Load the extraction settings. A value of `choice` wins over its variable."""
    chosen: dict[str, Any] = {"model": choice.model, "reasoning": choice.reasoning}
    return ExtractionSettings(**drop_unset(chosen))


def load_agent_settings(choice: ModelChoice) -> AgentSettings:
    """Load the agent settings. A value of `choice` holds for all 3 steps."""
    chosen: dict[str, Any] = {
        "default_model": choice.model,
        **{f"{step}_model": choice.model for step in AgentStep},
        **{f"{step}_reasoning": choice.reasoning for step in AgentStep},
    }
    return AgentSettings(**drop_unset(chosen))


def drop_unset(values: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in values.items() if value is not None}


class ApiSettings(BaseSettings):
    """Chat server settings, read from `MUON_API_*` variables.

    `cors_origins` takes a comma-separated string. Each entry must be an http or https
    origin with a host and no path, and must match the browser origin exactly.
    """

    model_config = SettingsConfigDict(env_prefix="MUON_API_", env_file=ENV_FILE, extra="ignore")

    host: str = DEFAULT_API_HOST
    port: int = Field(default=DEFAULT_API_PORT, gt=0, le=MAX_PORT)
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [DEFAULT_CORS_ORIGIN]
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",")]
        return value

    @field_validator("cors_origins")
    @classmethod
    def validate_origin_format(cls, origins: list[str]) -> list[str]:
        for origin in origins:
            parts = urlsplit(origin)
            if parts.scheme not in ALLOWED_ORIGIN_SCHEMES or not parts.netloc or parts.path:
                raise ValueError(
                    f"cors origin {origin!r} must be an http or https origin with a host "
                    "and no path"
                )
        return origins


class Settings(BaseModel):
    """Settings every graph command needs.

    `LLMSettings`, `ExtractionSettings`, `EmbeddingSettings` and `AgentSettings` stay out, so a
    command that calls no model runs without their variables.
    """

    neo4j: Neo4jSettings = Field(default_factory=Neo4jSettings)
    ontology: OntologySettings = Field(default_factory=OntologySettings)
    universes: UniverseSettings = Field(default_factory=UniverseSettings)


@functools.cache
def get_settings() -> Settings:
    return Settings()
