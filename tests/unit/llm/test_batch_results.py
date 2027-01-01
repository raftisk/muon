import json
from collections.abc import Callable, Iterable, Iterator
from typing import Any, Literal

import httpx2
import pytest
from openai.types import CreateEmbeddingResponse
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
from pydantic import BaseModel

from muon.llm import (
    Batch,
    BatchOutput,
    BatchOutputError,
    BatchStateError,
    LLMBatchError,
    parse_chat_output,
    parse_embedding_output,
    read_batch_results,
    wait_for_batch,
)
from muon.llm.batch import MAX_UNAVAILABLE_POLLS, BatchUnavailableError
from tests.unit.llm.fakes import (
    MOCK_BASE_URL,
    MOCK_MODEL,
    batch_body,
    build_mock_client,
    chat_completion_body,
    embedding_body,
    error_row,
    output_row,
)

BATCH_ID = "batch-1"
BATCH_PATH = f"/v1/batches/{BATCH_ID}"
MESSAGES: list[ChatCompletionMessageParam] = [
    {"role": "user", "content": "How does Diglett evolve?"}
]
BAD_REQUEST = {"error": {"message": "max_tokens is too large", "type": "invalid_request_error"}}


class EvolutionTrigger(BaseModel):
    kind: Literal["level", "item", "trade"]
    level: int | None


class EvolutionDraft(BaseModel):
    target: str
    triggers: list[EvolutionTrigger]


DIGLETT_DRAFT = EvolutionDraft(
    target="dugtrio", triggers=[EvolutionTrigger(kind="level", level=26)]
)


def build_batch(status: str, **fields: Any) -> Batch:
    return Batch.model_validate(batch_body(BATCH_ID, status, **fields))


def serve_statuses(
    statuses: Iterator[str], requests: list[httpx2.Request]
) -> Callable[[httpx2.Request], httpx2.Response]:
    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=batch_body(BATCH_ID, next(statuses), results=[]))

    return handle_request


def draft_output(custom_id: str) -> BatchOutput:
    body = chat_completion_body(DIGLETT_DRAFT.model_dump_json())
    return BatchOutput.model_validate(output_row(custom_id, 200, body))


async def test_wait_polls_until_completed() -> None:
    requests: list[httpx2.Request] = []
    statuses = iter(["in_progress", "finalizing", "completed"])

    async with build_mock_client(serve_statuses(statuses, requests)) as client:
        batch = await wait_for_batch(client, BATCH_ID, poll_interval=0)

    assert batch.status == "completed"
    assert [request.url.path for request in requests] == [BATCH_PATH] * 3


async def test_wait_returns_a_failed_batch() -> None:
    requests: list[httpx2.Request] = []

    async with build_mock_client(
        serve_statuses(iter(["validating", "failed"]), requests)
    ) as client:
        batch = await wait_for_batch(client, BATCH_ID, poll_interval=0)

    assert batch.status == "failed"


def serve_codes(codes: Iterable[int]) -> Callable[[httpx2.Request], httpx2.Response]:
    """Answer each read with the next status code; a 200 is a running batch until the last one."""
    remaining = list(codes)

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        code = remaining.pop(0)
        if code != 200:
            return httpx2.Response(code, json={"error": {"message": "not readable yet"}})
        status = "in_progress" if remaining else "completed"
        return httpx2.Response(200, json=batch_body(BATCH_ID, status, results=[]))

    return handle_request


async def test_wait_polls_again_while_the_batch_is_unavailable() -> None:
    unavailable = [503] * MAX_UNAVAILABLE_POLLS
    # A readable answer starts the count again.
    codes = [*unavailable, 200, *unavailable, 200]

    async with build_mock_client(serve_codes(codes)) as client:
        batch = await wait_for_batch(client, BATCH_ID, poll_interval=0)

    assert batch.status == "completed"


async def test_wait_gives_up_on_a_batch_that_stays_unavailable() -> None:
    codes = [503] * (MAX_UNAVAILABLE_POLLS + 1)

    async with build_mock_client(serve_codes(codes)) as client:
        with pytest.raises(BatchUnavailableError, match=f"read batch {BATCH_ID}.*not readable yet"):
            await wait_for_batch(client, BATCH_ID, poll_interval=0)


async def test_wait_wraps_a_read_failure() -> None:
    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(500, json={"error": {"message": "down"}})

    async with build_mock_client(handle_request) as client:
        with pytest.raises(LLMBatchError, match=f"read batch {BATCH_ID} from {MOCK_BASE_URL}"):
            await wait_for_batch(client, BATCH_ID, poll_interval=0)


async def test_wait_polls_a_completed_batch_until_it_has_results() -> None:
    rows = [output_row("diglett", 200, chat_completion_body("done"))]
    bodies = iter(
        [batch_body(BATCH_ID, "completed"), batch_body(BATCH_ID, "completed", results=rows)]
    )

    async with build_mock_client(lambda request: httpx2.Response(200, json=next(bodies))) as client:
        batch = await wait_for_batch(client, BATCH_ID, poll_interval=0)

    assert [output.custom_id for output in read_batch_results(batch)] == ["diglett"]


def test_completed_batch_gives_one_output_per_request_in_any_order() -> None:
    rows = [
        output_row("meowth", 200, chat_completion_body("meowth")),
        output_row("rotom", 400, BAD_REQUEST),
        output_row("diglett", 200, chat_completion_body("diglett")),
    ]

    outputs = read_batch_results(build_batch("completed", results=rows))

    assert [output.is_success for output in outputs] == [True, False, True]
    for output in (outputs[0], outputs[2]):
        assert parse_chat_output(output).choices[0].message.content == output.custom_id


async def test_parsed_output_equals_parse_result() -> None:
    body = chat_completion_body(DIGLETT_DRAFT.model_dump_json())

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=body)

    async with build_mock_client(handle_request) as client:
        direct = await client.chat.completions.parse(
            model=MOCK_MODEL, messages=MESSAGES, response_format=EvolutionDraft
        )

    from_batch = parse_chat_output(draft_output("diglett"), EvolutionDraft)

    assert from_batch.choices[0].message.parsed == DIGLETT_DRAFT
    assert direct.choices[0].message.parsed == DIGLETT_DRAFT
    assert type(from_batch) is type(direct)
    # The SDK's generic ParsedChatCompletion warns when it serializes `parsed`.
    assert from_batch.model_dump(warnings=False) == direct.model_dump(warnings=False)


def test_output_without_model_parses_to_chat_completion() -> None:
    completion = parse_chat_output(draft_output("diglett"))

    assert isinstance(completion, ChatCompletion)
    assert completion.choices[0].message.content == DIGLETT_DRAFT.model_dump_json()


def test_failed_request_raises_on_parse() -> None:
    output = BatchOutput.model_validate(output_row("rotom", 400, BAD_REQUEST))

    with pytest.raises(BatchOutputError, match="rotom failed with status 400: max_tokens is too"):
        parse_chat_output(output, EvolutionDraft)


def test_an_error_inside_a_200_answer_raises_on_parse() -> None:
    body = chat_completion_body("")
    body["choices"][0].update(finish_reason="error", error={"message": "host is down"})

    with pytest.raises(BatchOutputError, match="host is down"):
        parse_chat_output(BatchOutput.model_validate(output_row("rotom", 200, body)))


def test_failed_batch_raises_with_its_error() -> None:
    batch = build_batch("failed", error={"message": "no such model"})

    with pytest.raises(BatchStateError, match=f"{BATCH_ID} failed: no such model"):
        read_batch_results(batch)


def test_expired_batch_gives_finished_and_expired_requests() -> None:
    rows = [
        output_row("diglett", 200, chat_completion_body("done")),
        error_row("meowth", "batch_expired", "This request could not be executed"),
    ]

    finished, expired = read_batch_results(build_batch("expired", results=rows))

    assert finished.is_success
    assert not expired.is_success
    with pytest.raises(BatchOutputError, match="meowth failed with status None: batch_expired"):
        parse_chat_output(expired)


def test_an_ended_batch_with_no_results_gives_none() -> None:
    assert read_batch_results(build_batch("cancelled")) == ()


@pytest.mark.parametrize("status", ["validating", "in_progress", "finalizing", "cancelling"])
def test_unfinished_batch_raises(status: str) -> None:
    with pytest.raises(BatchStateError, match=f"{BATCH_ID} is still {status}"):
        read_batch_results(build_batch(status))


async def test_an_unreadable_batch_is_named() -> None:
    body = batch_body(BATCH_ID, "completed", results=[{"no": "id"}])

    async with build_mock_client(lambda request: httpx2.Response(200, json=body)) as client:
        with pytest.raises(LLMBatchError, match=f"read batch {BATCH_ID}"):
            await wait_for_batch(client, BATCH_ID, poll_interval=0)


def test_embedding_output_parses_to_response() -> None:
    vectors = [[0.1, 0.2], [0.3, 0.4]]
    output = BatchOutput.model_validate(output_row("chunk-1", 200, embedding_body(vectors)))

    response = parse_embedding_output(output)

    assert isinstance(response, CreateEmbeddingResponse)
    assert [item.embedding for item in response.data] == vectors
    assert json.loads(response.model_dump_json())["model"] == MOCK_MODEL
