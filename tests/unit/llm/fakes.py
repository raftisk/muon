"""Mock HTTP transport and canned provider responses for the llm tests.

openai 3.x sends requests through `httpx2`, so the mocks use `httpx2.MockTransport`.
"""

from collections.abc import Callable
from typing import Any

import httpx2
from openai import AsyncOpenAI

from muon.llm.transport import ProviderErrorTransport

MOCK_BASE_URL = "https://provider.test/v1"
MOCK_API_KEY = "test-key"
MOCK_MODEL = "test-model"

Handler = Callable[[httpx2.Request], httpx2.Response]


def build_mock_http_client(handler: Handler) -> httpx2.AsyncClient:
    """Return a client with the error check of the real one, over canned responses."""
    return httpx2.AsyncClient(transport=ProviderErrorTransport(httpx2.MockTransport(handler)))


def build_mock_client(handler: Handler) -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=MOCK_BASE_URL,
        api_key=MOCK_API_KEY,
        max_retries=0,
        http_client=build_mock_http_client(handler),
    )


def chat_completion_body(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": MOCK_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content, "refusal": None},
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
    }


def batch_body(batch_id: str, status: str, **fields: Any) -> dict[str, Any]:
    """Return a batch response; `fields` adds or overrides keys such as `results`."""
    return {
        "id": batch_id,
        "object": "batch",
        "endpoint": "/v1/chat/completions",
        "model": MOCK_MODEL,
        "completion_window": "24h",
        "status": status,
        "created_at": 0,
        "provider": "Host A",
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "usage": None,
        "results": None,
        "error": None,
        **fields,
    }


def output_row(custom_id: str, status_code: int, body: dict[str, Any]) -> dict[str, Any]:
    """Return the result of a request that reached the model."""
    response = {"status_code": status_code, "request_id": f"req-{custom_id}", "body": body}
    return {"id": f"row-{custom_id}", "custom_id": custom_id, "response": response, "error": None}


def error_row(custom_id: str, error_type: str, message: str) -> dict[str, Any]:
    """Return the result of a request that never ran."""
    error = {"type": error_type, "message": message}
    return {"id": f"row-{custom_id}", "custom_id": custom_id, "response": None, "error": error}


def embedding_body(vectors: list[list[float]]) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": index, "embedding": vector}
            for index, vector in enumerate(vectors)
        ],
        "model": MOCK_MODEL,
        "usage": {"prompt_tokens": len(vectors), "total_tokens": len(vectors)},
    }
