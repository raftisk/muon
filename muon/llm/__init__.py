"""Model access layer: `AsyncOpenAI` clients built from settings, Batch API helpers and
the cost of an answer.

Callers use the openai SDK directly for chat and embedding calls. The agent uses the
LangChain chat model from `create_chat_model`.
"""

from muon.llm.batch import (
    Batch,
    BatchOutput,
    BatchOutputError,
    BatchRequest,
    BatchStateError,
    BatchSubmitError,
    LLMBatchError,
    build_chat_request,
    build_embedding_request,
    parse_chat_output,
    parse_embedding_output,
    read_batch_results,
    submit_batch,
    wait_for_batch,
)
from muon.llm.client import ModelCallError, create_chat_model, create_client
from muon.llm.cost import read_charged_cost, share_batch_cost

__all__ = [
    "Batch",
    "BatchOutput",
    "BatchOutputError",
    "BatchRequest",
    "BatchStateError",
    "BatchSubmitError",
    "LLMBatchError",
    "ModelCallError",
    "build_chat_request",
    "build_embedding_request",
    "create_chat_model",
    "create_client",
    "parse_chat_output",
    "parse_embedding_output",
    "read_batch_results",
    "read_charged_cost",
    "share_batch_cost",
    "submit_batch",
    "wait_for_batch",
]
