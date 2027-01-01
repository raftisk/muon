import json
from collections.abc import Callable
from typing import Any, Literal

import httpx2
import pytest
from openai.types import EmbeddingCreateParams
from openai.types.chat import ChatCompletionMessageParam
from openai.types.chat.completion_create_params import CompletionCreateParamsNonStreaming
from pydantic import BaseModel

from muon.llm.batch import (
    CHAT_ENDPOINT,
    EMBEDDING_ENDPOINT,
    BatchRequest,
    BatchSubmitError,
    build_chat_request,
    build_embedding_request,
    build_response_format,
    submit_batch,
)
from tests.unit.llm.fakes import (
    MOCK_BASE_URL,
    MOCK_MODEL,
    batch_body,
    build_mock_client,
    chat_completion_body,
)

BATCHES_PATH = "/v1/batches"
BATCH_ID = "batch-1"
MESSAGES: list[ChatCompletionMessageParam] = [
    {"role": "user", "content": "How does Diglett evolve?"}
]
EMBEDDING_PARAMS: EmbeddingCreateParams = {"model": MOCK_MODEL, "input": ["text"]}


class EvolutionTrigger(BaseModel):
    kind: Literal["level", "item", "trade"]
    level: int | None


class EvolutionDraft(BaseModel):
    target: str
    triggers: list[EvolutionTrigger]


def chat_params() -> CompletionCreateParamsNonStreaming:
    return {"model": MOCK_MODEL, "messages": MESSAGES, "temperature": 0}


def answer_all(
    response: httpx2.Response, requests: list[httpx2.Request]
) -> Callable[[httpx2.Request], httpx2.Response]:
    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return response

    return handle_request


def accept_batch() -> httpx2.Response:
    return httpx2.Response(202, json=batch_body(BATCH_ID, "validating"))


def decode_json(request: httpx2.Request) -> Any:
    return json.loads(request.content)


async def test_chat_request_response_format_matches_parse() -> None:
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        draft = EvolutionDraft(target="dugtrio", triggers=[{"kind": "level", "level": 26}])
        return httpx2.Response(200, json=chat_completion_body(draft.model_dump_json()))

    async with build_mock_client(handle_request) as client:
        await client.chat.completions.parse(**chat_params(), response_format=EvolutionDraft)

    request = build_chat_request("diglett", chat_params(), EvolutionDraft)

    sent_by_parse = decode_json(requests[0])["response_format"]
    assert json.loads(request.model_dump_json())["body"]["response_format"] == sent_by_parse
    assert sent_by_parse["json_schema"]["strict"] is True


def test_chat_request_with_a_model_uses_the_shared_response_format() -> None:
    request = build_chat_request("diglett", chat_params(), EvolutionDraft)

    assert request.body["response_format"] == build_response_format(EvolutionDraft)


def test_chat_request_without_model_carries_params() -> None:
    request = build_chat_request("diglett", chat_params())

    assert request.endpoint == CHAT_ENDPOINT
    assert request.body == dict(chat_params())


def test_embedding_request_targets_embeddings() -> None:
    request = build_embedding_request("chunk-1", EMBEDDING_PARAMS)

    assert request.endpoint == EMBEDDING_ENDPOINT
    assert request.body == EMBEDDING_PARAMS


async def test_submit_sends_the_requests_last_in_1_call() -> None:
    sent: list[httpx2.Request] = []
    requests = [
        build_chat_request(custom_id, chat_params(), EvolutionDraft)
        for custom_id in ("diglett", "meowth")
    ]

    async with build_mock_client(answer_all(accept_batch(), sent)) as client:
        batch = await submit_batch(client, requests)

    assert batch.id == BATCH_ID
    assert [request.url.path for request in sent] == [BATCHES_PATH]
    body = decode_json(sent[0])
    assert list(body) == ["endpoint", "model", "completion_window", "requests"]
    assert (body["endpoint"], body["model"]) == (CHAT_ENDPOINT, MOCK_MODEL)
    assert body["requests"] == [
        {"custom_id": request.custom_id, "body": json.loads(json.dumps(request.body))}
        for request in requests
    ]


async def test_submit_embedding_requests_targets_embeddings() -> None:
    sent: list[httpx2.Request] = []
    requests = [build_embedding_request(f"chunk-{index}", EMBEDDING_PARAMS) for index in range(2)]

    async with build_mock_client(answer_all(accept_batch(), sent)) as client:
        await submit_batch(client, requests)

    assert decode_json(sent[0])["endpoint"] == EMBEDDING_ENDPOINT


@pytest.mark.parametrize(
    ("requests", "message"),
    [
        ([], "no requests"),
        (
            [build_chat_request("diglett", chat_params())] * 2,
            "duplicate custom ids: \\['diglett'\\]",
        ),
        (
            [
                build_chat_request("diglett", chat_params()),
                build_embedding_request("chunk-1", EMBEDDING_PARAMS),
            ],
            "mixes endpoints",
        ),
        (
            [
                build_chat_request("diglett", chat_params()),
                build_chat_request("meowth", {"model": "other", "messages": MESSAGES}),
            ],
            "mixes models",
        ),
    ],
)
async def test_invalid_requests_fail_before_any_call(
    requests: list[BatchRequest], message: str
) -> None:
    sent: list[httpx2.Request] = []

    async with build_mock_client(answer_all(accept_batch(), sent)) as client:
        with pytest.raises(BatchSubmitError, match=message):
            await submit_batch(client, requests)

    assert sent == []


async def test_a_refused_submit_names_the_base_url_and_the_endpoint() -> None:
    refusal = httpx2.Response(404, json={"error": {"message": "no batch variant"}})

    async with build_mock_client(answer_all(refusal, [])) as client:
        with pytest.raises(BatchSubmitError, match="no batch variant") as caught:
            await submit_batch(client, [build_chat_request("diglett", chat_params())])

    assert MOCK_BASE_URL in str(caught.value)
    assert CHAT_ENDPOINT in str(caught.value)
    assert "may exist" not in str(caught.value)


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(500, json={"error": {"message": "down"}}),
        httpx2.Response(202, json={"unexpected": True}),
    ],
)
async def test_an_unclear_submit_is_sent_once_and_says_the_batch_may_exist(
    response: httpx2.Response,
) -> None:
    sent: list[httpx2.Request] = []

    async with build_mock_client(answer_all(response, sent)).copy(max_retries=2) as client:
        with pytest.raises(BatchSubmitError, match="The batch may exist"):
            await submit_batch(client, [build_chat_request("diglett", chat_params())])

    assert len(sent) == 1


async def test_a_lost_connection_is_not_sent_again() -> None:
    sent: list[httpx2.Request] = []

    def time_out(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        raise httpx2.ReadTimeout("too slow", request=request)

    async with build_mock_client(time_out).copy(max_retries=2) as client:
        with pytest.raises(BatchSubmitError, match="The batch may exist"):
            await submit_batch(client, [build_chat_request("diglett", chat_params())])

    assert len(sent) == 1
