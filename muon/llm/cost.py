"""The cost a provider reports with an answer or a batch, read from the fields of its usage."""

from collections.abc import Mapping
from typing import Any

from openai.types import CompletionUsage
from pydantic import BaseModel, Field, ValidationError


class CostDetails(BaseModel):
    upstream_inference_cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class ChargedUsage(BaseModel):
    """`is_byok` marks calls billed by the model vendor to a key of the user.

    `cost` then holds only what the provider itself charged.
    """

    cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    is_byok: bool | None = None
    cost_details: CostDetails | None = None


def read_charged_cost(usage: CompletionUsage | None) -> float | None:
    """Return what 1 call cost, or `None` when the provider reports no readable cost."""
    return None if usage is None else read_cost_fields(usage.model_extra or {})


def share_batch_cost(
    batch_usage: Mapping[str, Any] | None, usages: Mapping[str, CompletionUsage | None]
) -> dict[str, float]:
    """Split the cost of a batch over its answers, by their total tokens.

    The shares add up to the charged cost. 1 share is approximate, because input and output
    tokens have different prices. The result is empty when an answer reports a cost of its own,
    or when the batch cost or the tokens are unknown.
    """
    cost = read_cost_fields(batch_usage or {})
    if cost is None or any(read_charged_cost(usage) is not None for usage in usages.values()):
        return {}
    tokens = {key: usage.total_tokens for key, usage in usages.items() if usage is not None}
    total = sum(tokens.values())
    return {key: cost * count / total for key, count in tokens.items()} if total else {}


def read_cost_fields(fields: Mapping[str, Any]) -> float | None:
    """Return the cost in the usage `fields` of a call or a batch.

    A cost billed by the vendor needs the vendor amount too. Without it the cost is unknown.
    """
    try:
        charged = ChargedUsage.model_validate(fields)
    except ValidationError:
        return None
    if charged.cost is None or not charged.is_byok:
        return charged.cost
    details = charged.cost_details or CostDetails()
    if details.upstream_inference_cost is None:
        return None
    return charged.cost + details.upstream_inference_cost
