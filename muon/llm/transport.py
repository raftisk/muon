"""HTTP transport that turns a provider error inside a 200 answer into an error status.

Some providers answer 200 and put the error in the JSON body, at the top level or on the first
choice. The SDKs read such a body as a completion. `ProviderErrorTransport` returns it as an
error response, so the openai SDK and LangChain retry it and raise `openai.APIError`.
"""

import json
from collections.abc import Mapping
from typing import Any

import httpx2
import openai

ERROR_KEY = "error"
ERROR_FINISH_REASON = "error"
DEFAULT_ERROR_STATUS = 502
ERROR_STATUS_CODES = range(400, 600)
JSON_CONTENT_TYPE = "application/json"
MODEL_CALL_METHOD = "POST"
# They describe the body of the original answer, which the error response replaces.
BODY_HEADERS = ("content-length", "content-encoding", "transfer-encoding")


class ProviderErrorTransport(httpx2.AsyncBaseTransport):
    """Wraps `inner` and owns it. Event streams pass through unread."""

    def __init__(self, inner: httpx2.AsyncBaseTransport) -> None:
        self.inner = inner

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        response = await self.inner.handle_async_request(request)
        if not can_hold_error(request, response):
            return response
        content = await response.aread()
        try:
            body = json.loads(content)
        except ValueError:
            return response
        error = find_provider_error(body)
        if error is None:
            return response
        headers = response.headers.copy()
        for name in BODY_HEADERS:
            headers.pop(name, None)
        return httpx2.Response(read_error_status(error), headers=headers, json={ERROR_KEY: error})

    async def aclose(self) -> None:
        await self.inner.aclose()


def can_hold_error(request: httpx2.Request, response: httpx2.Response) -> bool:
    """Whether the answer is the JSON of a model call.

    A downloaded batch file is a GET. Its lines have an `error` of their own, which fails 1
    line and not the download.
    """
    return (
        request.method == MODEL_CALL_METHOD
        and response.status_code == httpx2.codes.OK
        and response.headers.get("content-type", "").startswith(JSON_CONTENT_TYPE)
    )


def find_provider_error(body: object) -> Mapping[str, Any] | None:
    """Return the error at the top level of `body` or on its first choice."""
    if not isinstance(body, Mapping):
        return None
    if isinstance(body.get(ERROR_KEY), Mapping):
        return dict(body[ERROR_KEY])
    choices = body.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    if not isinstance(choice, Mapping):
        return None
    if isinstance(choice.get(ERROR_KEY), Mapping):
        return dict(choice[ERROR_KEY])
    if choice.get("finish_reason") == ERROR_FINISH_REASON:
        return {
            "message": f"the provider ended the answer with finish_reason {ERROR_FINISH_REASON}"
        }
    return None


def read_error_status(error: Mapping[str, Any]) -> int:
    """Return the `code` of the error when it is an HTTP error status, else 502."""
    code = error.get("code")
    return code if isinstance(code, int) and code in ERROR_STATUS_CODES else DEFAULT_ERROR_STATUS


def build_http_client() -> httpx2.AsyncClient:
    """Return an HTTP client with the timeout and limits of the openai SDK and the error check."""
    inner = httpx2.AsyncHTTPTransport(limits=openai.DEFAULT_CONNECTION_LIMITS)
    return openai.DefaultAsyncHttpxClient(transport=ProviderErrorTransport(inner))
