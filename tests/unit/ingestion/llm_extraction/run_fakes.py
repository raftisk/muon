"""A fake provider for extraction runs: canned drafts per input, batches and call counts."""

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2
from openai import AsyncOpenAI

from muon.config import DEFAULT_ONTOLOGY_DIR, DEFAULT_UNIVERSES_DIR, ExtractionSettings
from muon.ingestion.batch import NodeRef
from muon.ingestion.llm_extraction.job import InputItem
from muon.ingestion.llm_extraction.mapper import ExtractionState
from muon.ingestion.llm_extraction.run import PreparedJob, RunContext, prepare_job
from muon.ingestion.llm_extraction.slice import load_slice_sources
from muon.plugins import read_manifest
from tests.unit.ingestion.llm_extraction.feebas_job import SPECIES, FeebasJob, build_text_item
from tests.unit.ingestion.llm_extraction.test_draft import WORKED_EXAMPLE
from tests.unit.llm.fakes import (
    MOCK_MODEL,
    batch_body,
    build_mock_client,
    chat_completion_body,
    error_row,
    output_row,
)

FEEBAS = NodeRef(class_iri=SPECIES, id="feebas")
KEYS = ("a:evolution:1", "b:evolution:1", "c:evolution:1")
BATCH_ID = "batch-1"
STARTED_AT = datetime(2026, 12, 22, 10, 15, tzinfo=UTC)
PROMPT_TOKENS = 100
CACHED_TOKENS = 40
OUTPUT_TOKENS = 20
ACCEPTED = 202
SERVER_ERROR = 500
NOT_FOUND = 404
KEY_PATTERN = re.compile(r"^note (\S+)", re.MULTILINE)


def build_items(texts: dict[str, str] | None = None) -> tuple[InputItem, ...]:
    return tuple(
        build_text_item(key, FEEBAS, (texts or {}).get(key, f"note {key}")) for key in KEYS
    )


def build_answer(content: str | None = None) -> dict[str, Any]:
    body = chat_completion_body(content or json.dumps(WORKED_EXAMPLE))
    body["usage"] = {
        "prompt_tokens": PROMPT_TOKENS,
        "completion_tokens": OUTPUT_TOKENS,
        "total_tokens": PROMPT_TOKENS + OUTPUT_TOKENS,
        "prompt_tokens_details": {"cached_tokens": CACHED_TOKENS},
    }
    return body


@dataclass
class FakeProvider:
    """Answers chat calls and 1 batch. Keys of `failing_keys` fail on either path.

    The batch reads `in_progress` for the first `pending_polls` retrievals. `batch_fields`
    overrides the fields of the ended batch. With `has_batch_api` false, the submit is not found.
    """

    answers: dict[str, dict[str, Any]] = field(default_factory=dict)
    failing_keys: set[str] = field(default_factory=set)
    batch_status: str = "completed"
    batch_fields: dict[str, Any] = field(default_factory=dict)
    has_batch_api: bool = True
    pending_polls: int = 0
    chat_keys: list[str] = field(default_factory=list)
    chat_bodies: list[dict[str, Any]] = field(default_factory=list)
    submitted_requests: list[dict[str, Any]] = field(default_factory=list)
    submit_count: int = 0

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        match request.method, request.url.path:
            case "POST", "/v1/chat/completions":
                return self.answer_chat(json.loads(request.content))
            case "POST", "/v1/batches" if not self.has_batch_api:
                return httpx2.Response(NOT_FOUND, json={"error": {"message": "no such route"}})
            case "POST", "/v1/batches":
                self.submit_count += 1
                self.submitted_requests = json.loads(request.content)["requests"]
                return httpx2.Response(ACCEPTED, json=batch_body(BATCH_ID, "validating"))
            case "GET", path if path.startswith("/v1/batches/"):
                return self.read_batch()
        raise AssertionError(f"Unexpected request {request.method} {request.url.path}")

    def answer_chat(self, body: dict[str, Any]) -> httpx2.Response:
        match_ = KEY_PATTERN.search(body["messages"][-1]["content"])
        key = match_.group(1) if match_ else ""
        self.chat_keys.append(key)
        self.chat_bodies.append(body)
        if key in self.failing_keys:
            return httpx2.Response(SERVER_ERROR, json={"error": {"message": "boom"}})
        return httpx2.Response(200, json=self.answers.get(key, build_answer()))

    def read_batch(self) -> httpx2.Response:
        if self.pending_polls > 0:
            self.pending_polls -= 1
            return httpx2.Response(200, json=batch_body(BATCH_ID, "in_progress"))
        fields = {"results": self.build_results()} if self.batch_status == "completed" else {}
        body = batch_body(BATCH_ID, self.batch_status, **{**fields, **self.batch_fields})
        return httpx2.Response(200, json=body)

    def build_results(self) -> list[dict[str, Any]]:
        return [
            error_row(key, "server_error", "boom")
            if key in self.failing_keys
            else output_row(key, 200, self.answers.get(key, build_answer()))
            for key in (request["custom_id"] for request in self.submitted_requests)
        ]


class RecordingProgress:
    def __init__(self) -> None:
        self.totals: list[int] = []
        self.states: dict[str, ExtractionState] = {}
        self.messages: list[str] = []

    def start(self, total: int) -> None:
        self.totals.append(total)

    def advance(self, key: str, state: ExtractionState) -> None:
        self.states[key] = state

    def announce(self, message: str) -> None:
        self.messages.append(message)


def build_settings(**values: Any) -> ExtractionSettings:
    return ExtractionSettings(_env_file=None, **{"model": MOCK_MODEL, **values})


def prepare_feebas(job: FeebasJob | None = None) -> PreparedJob:
    job = job or FeebasJob()
    manifest = read_manifest(DEFAULT_UNIVERSES_DIR / job.universe)
    return prepare_job(job, load_slice_sources(DEFAULT_ONTOLOGY_DIR, job.universe), manifest)


def build_context(
    client: AsyncOpenAI, folder: Path, prepared: PreparedJob, **settings: Any
) -> RunContext:
    return RunContext(
        client=client,
        prepared=prepared,
        settings=build_settings(**settings),
        folder=folder,
        progress=RecordingProgress(),
        started_at=STARTED_AT,
    )


def build_client(provider: FakeProvider) -> AsyncOpenAI:
    return build_mock_client(provider.handle_request)
