"""Provider Batch API helpers over `AsyncOpenAI`.

Map: `build_chat_request` and `build_embedding_request` turn the params of a direct call into
`BatchRequest`s, and `submit_batch` sends them in the body of 1 call that creates 1 batch.
`wait_for_batch` polls a batch id until the batch ends, `read_batch_results` returns the
`BatchOutput`s it holds, and `parse_chat_output` and `parse_embedding_output` turn an output
into the SDK type a direct call returns.

The calls go through `client.post` and `client.get`, because `client.batches` of the SDK
needs an uploaded input file.

Hazard: structured requests and outputs use the private SDK functions behind
`chat.completions.parse`, so a batch sends the same `response_format` and parses the
same way as a direct call. The parity tests in `tests/unit/llm/` fail when an SDK
upgrade changes either one.
"""

import asyncio
from collections import Counter
from collections.abc import Sequence
from http import HTTPStatus
from typing import Any, Final, Literal, cast, overload

import openai
from openai import AsyncOpenAI, omit
from openai.lib._parsing._completions import parse_chat_completion, type_to_response_format_param
from openai.types import CreateEmbeddingResponse, EmbeddingCreateParams
from openai.types.chat import ChatCompletion, ParsedChatCompletion
from openai.types.chat.completion_create_params import CompletionCreateParamsNonStreaming
from openai.types.shared_params import ResponseFormatJSONSchema
from pydantic import BaseModel, Field, ValidationError

from muon.llm.transport import find_provider_error

BatchEndpoint = Literal["/v1/chat/completions", "/v1/embeddings"]

CHAT_ENDPOINT: Final = "/v1/chat/completions"
EMBEDDING_ENDPOINT: Final = "/v1/embeddings"
COMPLETION_WINDOW: Final = "24h"
BATCHES_PATH = "/batches"

TERMINAL_STATUSES = frozenset({"completed", "failed", "expired", "cancelled"})
FAILED_STATUS = "failed"
COMPLETED_STATUS = "completed"
DEFAULT_POLL_INTERVAL_SECONDS = 30.0
# A provider can answer 503 for a batch it has just accepted.
MAX_UNAVAILABLE_POLLS = 10
SUCCESS_STATUS_CODES = range(200, 300)
UNKNOWN_FAILURE = "no message from the provider"
# After these the provider may still have created the batch.
UNCLEAR_SUBMIT_ERRORS = (openai.APIConnectionError, openai.InternalServerError, ValidationError)


class LLMBatchError(Exception):
    """Base for every error the batch helpers raise."""


class BatchSubmitError(LLMBatchError):
    """The requests cannot form 1 batch, or the provider did not accept the batch."""


class BatchStateError(LLMBatchError):
    """The batch is not in a state its results can be read from."""


class BatchUnavailableError(LLMBatchError):
    """The provider cannot show the batch for now."""


class BatchOutputError(LLMBatchError):
    """A request of a batch failed, so it has no answer to parse."""


class BatchRequest(BaseModel):
    """1 request of a batch. All requests of a batch share the endpoint."""

    custom_id: str = Field(min_length=1)
    endpoint: BatchEndpoint = Field(exclude=True)
    body: dict[str, Any]


class BatchOutputResponse(BaseModel):
    status_code: int
    request_id: str | None = None
    body: dict[str, Any]


class BatchOutputFailure(BaseModel):
    type: str | None = None
    message: str | None = None


class BatchOutput(BaseModel):
    """The result of 1 request.

    A request that reached the model has a `response`, with an HTTP status that may be an
    error. A request that never ran, such as one cut by expiry, has an `error` instead.
    """

    custom_id: str
    response: BatchOutputResponse | None = None
    error: BatchOutputFailure | None = None

    @property
    def is_success(self) -> bool:
        return (
            self.error is None
            and self.response is not None
            and self.response.status_code in SUCCESS_STATUS_CODES
        )


class Batch(BaseModel):
    """A batch as the provider reports it. `results` is set once the batch has ended.

    `provider` names the host that runs it, and `usage` holds the tokens and cost of all
    requests, as the provider writes them.
    """

    id: str
    status: str
    provider: str | None = None
    usage: dict[str, Any] | None = None
    results: tuple[BatchOutput, ...] | None = None
    error: BatchOutputFailure | None = None

    @property
    def has_ended(self) -> bool:
        """Whether the batch has its final status and, when completed, its results."""
        is_settling = self.status == COMPLETED_STATUS and self.results is None
        return self.status in TERMINAL_STATUSES and not is_settling


def build_response_format(response_model: type[BaseModel]) -> ResponseFormatJSONSchema:
    """Return the strict `response_format` that `chat.completions.parse` sends for a model."""
    return cast(ResponseFormatJSONSchema, type_to_response_format_param(response_model))


def build_chat_request(
    custom_id: str,
    params: CompletionCreateParamsNonStreaming,
    response_model: type[BaseModel] | None = None,
) -> BatchRequest:
    """Return the batch form of `chat.completions.create(**params)`.

    With `response_model`, the request asks for the strict `response_format` that
    `chat.completions.parse(response_format=response_model)` sends.
    """
    body: dict[str, Any] = dict(params)
    if response_model is not None:
        body["response_format"] = build_response_format(response_model)
    return BatchRequest(custom_id=custom_id, endpoint=CHAT_ENDPOINT, body=body)


def build_embedding_request(custom_id: str, params: EmbeddingCreateParams) -> BatchRequest:
    """Return the batch form of `embeddings.create(**params)`."""
    return BatchRequest(custom_id=custom_id, endpoint=EMBEDDING_ENDPOINT, body=dict(params))


def check_batch_requests(requests: Sequence[BatchRequest]) -> tuple[BatchEndpoint, str]:
    """Return the endpoint and model shared by `requests`, or raise if they cannot form 1 batch."""
    if not requests:
        raise BatchSubmitError("Cannot submit a batch with no requests")
    counts = Counter(request.custom_id for request in requests)
    duplicates = sorted(custom_id for custom_id, count in counts.items() if count > 1)
    if duplicates:
        raise BatchSubmitError(f"Cannot submit a batch with duplicate custom ids: {duplicates}")
    endpoints = sorted({request.endpoint for request in requests})
    if len(endpoints) > 1:
        raise BatchSubmitError(f"Cannot submit a batch that mixes endpoints: {endpoints}")
    models = sorted({str(request.body["model"]) for request in requests})
    if len(models) > 1:
        raise BatchSubmitError(f"Cannot submit a batch that mixes models: {models}")
    return requests[0].endpoint, models[0]


async def submit_batch(client: AsyncOpenAI, requests: Sequence[BatchRequest]) -> Batch:
    """Create 1 batch of `requests` and return it.

    The caller keeps the returned batch id to collect the results, possibly from another
    process. The call is never retried, because a lost answer may belong to a batch that
    exists and is billed.
    """
    endpoint, model = check_batch_requests(requests)
    # The provider reads the body as a stream and needs the other fields before `requests`.
    body = {
        "endpoint": endpoint,
        "model": model,
        "completion_window": COMPLETION_WINDOW,
        "requests": [request.model_dump(mode="json") for request in requests],
    }
    target = f"a batch of {len(requests)} requests on {endpoint} at {client.base_url}"
    try:
        created = await client.post(
            BATCHES_PATH, cast_to=object, body=body, options={"max_retries": 0}
        )
        return Batch.model_validate(created)
    except UNCLEAR_SUBMIT_ERRORS as error:
        raise BatchSubmitError(
            f"No usable answer after sending {target}: {error}. The batch may exist, so check "
            "the batch list of the provider before the next run"
        ) from error
    except openai.APIError as error:
        raise BatchSubmitError(f"Failed to create {target}: {error}") from error


async def wait_for_batch(
    client: AsyncOpenAI, batch_id: str, poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS
) -> Batch:
    """Poll `batch_id` every `poll_interval` seconds and return it once it has ended.

    A batch ends as `completed`, `failed`, `expired` or `cancelled`. There is no own
    deadline, because the provider ends every batch within its completion window; wrap
    the call in `asyncio.timeout` for a shorter one. `MAX_UNAVAILABLE_POLLS` polls in a row
    may find the batch unavailable, and the next one raises.
    """
    unavailable_polls = 0
    while True:
        try:
            batch = await read_batch(client, batch_id)
        except BatchUnavailableError:
            unavailable_polls += 1
            if unavailable_polls > MAX_UNAVAILABLE_POLLS:
                raise
        else:
            unavailable_polls = 0
            if batch.has_ended:
                return batch
        await asyncio.sleep(poll_interval)


async def read_batch(client: AsyncOpenAI, batch_id: str) -> Batch:
    """Return the batch as it is now. Raise `BatchUnavailableError` on a 503."""
    try:
        found = await client.get(f"{BATCHES_PATH}/{batch_id}", cast_to=object)
        return Batch.model_validate(found)
    except (openai.APIError, ValidationError) as error:
        is_unavailable = (
            isinstance(error, openai.APIStatusError)
            and error.status_code == HTTPStatus.SERVICE_UNAVAILABLE
        )
        error_class = BatchUnavailableError if is_unavailable else LLMBatchError
        raise error_class(
            f"Failed to read batch {batch_id} from {client.base_url}: {error}"
        ) from error


def read_batch_results(batch: Batch) -> tuple[BatchOutput, ...]:
    """Return the outputs of an ended batch.

    They keep the provider's order, which need not match the input; `custom_id` is the join
    key. An expired or cancelled batch gives what the provider kept, so a request can have no
    output.
    """
    if not batch.has_ended:
        raise BatchStateError(f"Batch {batch.id} is still {batch.status}; no results yet")
    if batch.status == FAILED_STATUS:
        raise BatchStateError(f"Batch {batch.id} failed: {describe_failure(batch.error)}")
    return batch.results or ()


def require_success(output: BatchOutput) -> dict[str, Any]:
    """Return the response body of a successful output, or raise `BatchOutputError`."""
    response = output.response
    status = response.status_code if response is not None else None
    body_error = find_provider_error(response.body) if response is not None else None
    if output.is_success and response is not None and body_error is None:
        return response.body
    failure = output.error
    if failure is None and body_error is not None:
        failure = BatchOutputFailure(message=str(body_error.get("message") or UNKNOWN_FAILURE))
    raise BatchOutputError(
        f"Batch request {output.custom_id} failed with status {status}: {describe_failure(failure)}"
    )


def describe_failure(failure: BatchOutputFailure | None) -> str:
    message = (failure.message if failure else None) or UNKNOWN_FAILURE
    return f"{failure.type}: {message}" if failure and failure.type else message


@overload
def parse_chat_output(output: BatchOutput) -> ChatCompletion: ...


@overload
def parse_chat_output[ModelT: BaseModel](
    output: BatchOutput, response_model: type[ModelT]
) -> ParsedChatCompletion[ModelT]: ...


def parse_chat_output[ModelT: BaseModel](
    output: BatchOutput, response_model: type[ModelT] | None = None
) -> ChatCompletion | ParsedChatCompletion[ModelT]:
    """Return the chat completion of a successful output.

    With `response_model`, the result is the `ParsedChatCompletion` that
    `chat.completions.parse` returns for the same response body.
    """
    completion = ChatCompletion.model_validate(require_success(output))
    if response_model is None:
        return completion
    return parse_chat_completion(
        response_format=response_model, input_tools=omit, chat_completion=completion
    )


def parse_embedding_output(output: BatchOutput) -> CreateEmbeddingResponse:
    """Return the embedding response of a successful output."""
    return CreateEmbeddingResponse.model_validate(require_success(output))
