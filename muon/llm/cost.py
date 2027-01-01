"""The cost a provider reports with an answer, read from the extra fields of its usage."""

from openai.types import CompletionUsage
from pydantic import BaseModel, Field, ValidationError


class CostDetails(BaseModel):
    upstream_inference_cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class ChargedUsage(BaseModel):
    """`is_byok` marks a call billed by the model vendor to a key of the user.

    `cost` then holds only what the provider itself charged.
    """

    cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    is_byok: bool | None = None
    cost_details: CostDetails | None = None


def read_charged_cost(usage: CompletionUsage | None) -> float | None:
    """Return what 1 call cost, or `None` when the provider reports no readable cost.

    A call billed by the vendor needs the vendor amount too. Without it the cost is unknown.
    """
    if usage is None:
        return None
    try:
        charged = ChargedUsage.model_validate(usage.model_extra or {})
    except ValidationError:
        return None
    if charged.cost is None or not charged.is_byok:
        return charged.cost
    details = charged.cost_details or CostDetails()
    if details.upstream_inference_cost is None:
        return None
    return charged.cost + details.upstream_inference_cost
