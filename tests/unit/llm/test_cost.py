from typing import Any

import pytest
from openai.types import CompletionUsage

from muon.llm import read_charged_cost


def build_usage(**extra: Any) -> CompletionUsage:
    tokens = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    return CompletionUsage.model_validate(tokens | extra)


def test_the_cost_of_the_provider_is_read() -> None:
    usage = build_usage(cost=0.002, is_byok=False, cost_details={"upstream_inference_cost": None})

    assert read_charged_cost(usage) == 0.002


def test_a_call_billed_by_the_vendor_adds_the_vendor_amount() -> None:
    usage = build_usage(cost=0.001, is_byok=True, cost_details={"upstream_inference_cost": 0.02})

    assert read_charged_cost(usage) == pytest.approx(0.021)


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"cost": None},
        {"cost": "free"},
        {"cost": -1},
        {"cost": 0, "is_byok": True},
        {"cost": 0, "is_byok": True, "cost_details": {"upstream_inference_cost": "?"}},
    ],
)
def test_a_missing_or_unreadable_cost_is_none(extra: dict[str, Any]) -> None:
    assert read_charged_cost(build_usage(**extra)) is None


def test_an_answer_with_no_usage_has_no_cost() -> None:
    assert read_charged_cost(None) is None
