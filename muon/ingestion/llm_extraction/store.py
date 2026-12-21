"""The files of 1 job folder: an artifact per input and a pending batch.

A job folder is `<root>/<universe>/<job>/<prompt label>/<model>/`. Every file here is JSON
with sorted keys and holds no time of its own, so equal inputs and responses give equal files.

Map: `Artifact` and `should_skip` (the item files), `Prices` (the cost of a call),
`PendingBatch` (`pending-batch.json`). `report.py` writes the run reports.
"""

from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, ValidationError, field_serializer

from muon.config import PROJECT_ROOT, LLMSettings
from muon.files import dump_json, write_text_atomically
from muon.ingestion.batch import GraphBatch, NodeRef, build_node_id, serialize_batch
from muon.ingestion.llm_extraction.job import (
    InputItem,
    Job,
    MapNote,
    MappedRecord,
)
from muon.ingestion.llm_extraction.mapper import ExtractionState
from muon.validation.report import Violation

ARTIFACT_ROOT = PROJECT_ROOT / "data" / "llm"
ITEMS_DIR_NAME = "items"
ITEM_SUFFIX = ".json"
SAFE_KEY_CHARACTERS = "-_."
PENDING_FILE_NAME = "pending-batch.json"
TOKENS_PER_PRICE = 1_000_000


class StoreError(Exception):
    """A file of a job folder cannot be read. The message names the path."""


class StoreModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class ArtifactUsage(StoreModel):
    """Tokens of 1 call, or of many. Cached input and reasoning are parts of their totals."""

    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0


class CallMode(StrEnum):
    DIRECT = "direct"
    BATCH = "batch"


class Artifact(StoreModel):
    """Everything 1 call took and gave. `failure` holds the reason of a `failed` state."""

    key: str
    owner: NodeRef
    input_hash: str
    job: str
    prompt_hash: str
    model: str
    mode: CallMode
    messages: tuple[Mapping[str, Any], ...]
    response: Mapping[str, Any] | None = None
    draft: Mapping[str, Any] | None = None
    records: tuple[MappedRecord, ...] = ()
    notes: tuple[MapNote, ...] = ()
    batch: GraphBatch | None = None
    state: ExtractionState
    failure: str | None = None
    violations: tuple[Violation, ...] = ()
    usage: ArtifactUsage = ArtifactUsage()

    @field_serializer("batch")
    def serialize_stored_batch(self, batch: GraphBatch | None) -> dict[str, object] | None:
        return None if batch is None else serialize_batch(batch)


class Prices(StoreModel):
    """Prices per 1 million tokens and the fraction the Batch API takes off them."""

    input: float
    cached_input: float
    output: float
    batch_discount: float


class PendingBatch(StoreModel):
    """A submitted batch: its id and the inputs its lines were built from."""

    batch_id: str
    inputs: tuple[InputItem, ...]


def resolve_job_folder(root: Path, job: Job, prompt_label: str, model: str) -> Path:
    return root / job.universe / job.name / prompt_label / build_node_id(model)


def find_other_pending(folder: Path) -> tuple[Path, ...]:
    """Return the pending batch files of the same job and model under other prompts."""
    paths = folder.parent.parent.glob(f"*/{folder.name}/{PENDING_FILE_NAME}")
    return tuple(sorted(path for path in paths if path.parent != folder))


def build_item_path(folder: Path, key: str) -> Path:
    """Return the file of a key. Distinct keys never share a file."""
    return folder / ITEMS_DIR_NAME / f"{quote(key, safe=SAFE_KEY_CHARACTERS)}{ITEM_SUFFIX}"


def read_artifact(folder: Path, key: str) -> Artifact | None:
    path = build_item_path(folder, key)
    return read_model(path, Artifact) if path.exists() else None


def write_artifact(folder: Path, artifact: Artifact) -> None:
    write_json(build_item_path(folder, artifact.key), artifact.model_dump(mode="json"))


def read_artifacts(folder: Path) -> tuple[Artifact, ...]:
    """Return every artifact of the folder, in key order."""
    paths = (folder / ITEMS_DIR_NAME).glob(f"*{ITEM_SUFFIX}")
    artifacts = (read_model(path, Artifact) for path in paths if not path.name.startswith("."))
    return tuple(sorted(artifacts, key=lambda artifact: artifact.key))


def should_skip(artifact: Artifact | None, input_hash: str) -> bool:
    """Whether a stored artifact answers this input. A `failed` one is tried again."""
    return (
        artifact is not None
        and artifact.input_hash == input_hash
        and artifact.state is not ExtractionState.FAILED
    )


def read_prices(settings: LLMSettings) -> Prices | None:
    """Return the prices of the settings, or `None` when any of the 3 is unset."""
    if (
        settings.input_price is None
        or settings.cached_input_price is None
        or settings.output_price is None
    ):
        return None
    return Prices(
        input=settings.input_price,
        cached_input=settings.cached_input_price,
        output=settings.output_price,
        batch_discount=settings.batch_discount,
    )


def compute_cost(usage: ArtifactUsage, prices: Prices, mode: CallMode) -> float:
    uncached = usage.input_tokens - usage.cached_input_tokens
    cost = (
        uncached * prices.input
        + usage.cached_input_tokens * prices.cached_input
        + usage.output_tokens * prices.output
    ) / TOKENS_PER_PRICE
    return cost * (1 - prices.batch_discount) if mode is CallMode.BATCH else cost


def add_usage(usages: Sequence[ArtifactUsage]) -> ArtifactUsage:
    return ArtifactUsage(
        **{
            name: sum(getattr(usage, name) for usage in usages)
            for name in ArtifactUsage.model_fields
        }
    )


def read_pending(folder: Path) -> PendingBatch | None:
    path = folder / PENDING_FILE_NAME
    return read_model(path, PendingBatch) if path.exists() else None


def write_pending(folder: Path, pending: PendingBatch) -> None:
    write_json(folder / PENDING_FILE_NAME, pending.model_dump(mode="json"))


def delete_pending(folder: Path) -> None:
    (folder / PENDING_FILE_NAME).unlink(missing_ok=True)


def read_model[ModelT: BaseModel](path: Path, model: type[ModelT]) -> ModelT:
    try:
        return model.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValidationError) as error:
        raise StoreError(f"Cannot read {path}: {error}") from error


def write_json(path: Path, content: object) -> None:
    write_text_atomically(path, dump_json(content))
