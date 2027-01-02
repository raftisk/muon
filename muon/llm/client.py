"""Builds `AsyncOpenAI` and LangChain chat clients from the connection settings."""

from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI

from muon.config import DEFAULT_REASONING, LLMSettings, ReasoningLevel
from muon.llm.transport import build_http_client


class ModelCallError(Exception):
    """A model call failed after the SDK retries; names the step and the model."""

    def __init__(self, step: str, model: str, reason: str) -> None:
        super().__init__(f"Model call failed in the {step} step (model {model}): {reason}")
        self.step = step
        self.model = model


def create_client(connection: LLMSettings) -> AsyncOpenAI:
    """Return a client for the endpoint, key, timeout and retries in `connection`.

    The caller owns the client's lifetime and closes it, usually with `async with`.
    The model is not bound to the client: each call passes the model of its own settings class.
    """
    return AsyncOpenAI(
        base_url=connection.base_url,
        api_key=connection.api_key.get_secret_value(),
        timeout=connection.timeout,
        max_retries=connection.max_retries,
        http_client=build_http_client(),
    )


def create_chat_model(
    connection: LLMSettings, model: str, reasoning: ReasoningLevel = DEFAULT_REASONING
) -> ChatOpenAI:
    """Return a LangChain chat model of `model` for the endpoint, key, timeout and retries.

    `reasoning` is always sent as `reasoning_effort`. Streamed calls report token usage on the
    last chunk.
    """
    return ChatOpenAI(
        base_url=connection.base_url,
        api_key=connection.api_key,
        model=model,
        timeout=connection.timeout,
        max_retries=connection.max_retries,
        reasoning_effort=reasoning,
        stream_usage=True,
        http_async_client=build_http_client(),
    )
