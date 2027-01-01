import json
from typing import Any

import httpx2
import openai
import pytest
from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI
from pydantic import BaseModel, SecretStr

from muon.llm.transport import find_provider_error, read_error_status
from tests.unit.llm.fakes import (
    MOCK_API_KEY,
    MOCK_BASE_URL,
    MOCK_MODEL,
    Handler,
    build_mock_client,
    build_mock_http_client,
    chat_completion_body,
    error_line,
)

QUESTION = "What is the capital of France?"
NO_WAIT = {"retry-after-ms": "1"}


class Capital(BaseModel):
    capital: str


def build_choice_error(error: dict[str, Any]) -> dict[str, Any]:
    body = chat_completion_body("")
    body["choices"][0].update(finish_reason="error", error=error)
    return body


TOP_LEVEL_ERROR = {"error": {"code": 503, "message": "host is down"}}
CHOICE_ERROR = build_choice_error({"code": 503, "message": "host is down"})
BOTH_ERRORS = pytest.mark.parametrize("body", [TOP_LEVEL_ERROR, CHOICE_ERROR])


def answer_with(body: dict[str, Any]) -> Handler:
    return lambda request: httpx2.Response(200, json=body)


def build_chat_model(handler: Handler, is_streaming: bool = False) -> ChatOpenAI:
    return ChatOpenAI(
        base_url=MOCK_BASE_URL,
        api_key=SecretStr(MOCK_API_KEY),
        model=MOCK_MODEL,
        max_retries=0,
        streaming=is_streaming,
        http_async_client=build_mock_http_client(handler),
    )


async def parse_capital(client: AsyncOpenAI) -> Any:
    return await client.chat.completions.parse(
        model=MOCK_MODEL,
        messages=[{"role": "user", "content": QUESTION}],
        response_format=Capital,
    )


@BOTH_ERRORS
async def test_parse_raises_the_error_of_the_provider(body: dict[str, Any]) -> None:
    async with build_mock_client(answer_with(body)) as client:
        with pytest.raises(openai.APIStatusError, match="host is down") as caught:
            await parse_capital(client)

    assert caught.value.status_code == 503


@BOTH_ERRORS
async def test_a_chat_model_raises_the_error_of_the_provider(body: dict[str, Any]) -> None:
    with pytest.raises(openai.APIError, match="host is down"):
        await build_chat_model(answer_with(body)).ainvoke(QUESTION)


@BOTH_ERRORS
async def test_structured_output_raises_the_error_of_the_provider(body: dict[str, Any]) -> None:
    model = build_chat_model(answer_with(body))

    with pytest.raises(openai.APIError, match="host is down"):
        await model.with_structured_output(Capital, include_raw=True).ainvoke(QUESTION)


async def test_a_good_answer_keeps_its_extra_fields() -> None:
    body = chat_completion_body('{"capital": "Paris"}') | {"provider": "host-a", "error": None}

    async with build_mock_client(answer_with(body)) as client:
        completion = await parse_capital(client)

    assert completion.choices[0].message.parsed == Capital(capital="Paris")
    assert completion.model_extra["provider"] == "host-a"


@pytest.mark.parametrize("content_type", ["text/plain", "application/json"])
async def test_a_body_that_is_no_json_passes_through(content_type: str) -> None:
    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, text="not json", headers={"content-type": content_type})

    async with build_mock_http_client(handle_request) as client:
        response = await client.post(MOCK_BASE_URL)

    assert (response.status_code, response.text) == (200, "not json")


async def test_a_downloaded_batch_line_with_an_error_passes_through() -> None:
    line = error_line("a", "expired", "too late")

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, text=line, headers={"content-type": "application/json"})

    async with build_mock_client(handle_request) as client:
        content = await client.files.content("file-1")

    assert content.text == line


async def test_an_error_in_a_stream_raises() -> None:
    event = json.dumps({"error": {"code": 502, "message": "host is down"}})

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        headers = {"content-type": "text/event-stream"}
        return httpx2.Response(200, text=f"data: {event}\n\n", headers=headers)

    with pytest.raises(openai.APIError, match="host is down"):
        async for _ in build_chat_model(handle_request, is_streaming=True).astream(QUESTION):
            pass


async def test_an_error_is_retried_as_often_as_the_client_says() -> None:
    requests: list[httpx2.Request] = []

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=TOP_LEVEL_ERROR, headers=NO_WAIT)

    async with build_mock_client(handle_request).copy(max_retries=2) as client:
        with pytest.raises(openai.InternalServerError):
            await parse_capital(client)

    assert len(requests) == 3


@pytest.mark.parametrize(
    ("error", "status"),
    [
        ({"code": 429}, 429),
        ({"message": "no code"}, 502),
        ({"code": "server_error"}, 502),
        ({"code": 200}, 502),
    ],
)
def test_the_status_is_the_code_of_the_error(error: dict[str, Any], status: int) -> None:
    assert read_error_status(error) == status


def test_a_choice_that_ends_in_error_needs_no_error_object() -> None:
    body = {"choices": [{"finish_reason": "error"}]}

    error = find_provider_error(body)

    assert error is not None
    assert "finish_reason error" in error["message"]


@pytest.mark.parametrize("body", [[], "text", {}, {"choices": []}, {"choices": [None]}])
def test_other_bodies_hold_no_error(body: object) -> None:
    assert find_provider_error(body) is None
