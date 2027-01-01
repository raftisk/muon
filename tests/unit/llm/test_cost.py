from typing import Any

import pytest
from openai.types import CompletionUsage

from muon.llm import read_charged_cost, share_batch_cost


def build_usage(total_tokens: int = 2, **extra: Any) -> CompletionUsage:
    tokens = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": total_tokens}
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


def test_the_shares_of_a_batch_follow_the_tokens() -> None:
    usages = {"a": build_usage(100), "b": build_usage(300), "failed": None}

    assert share_batch_cost({"cost": 0.4}, usages) == pytest.approx({"a": 0.1, "b": 0.3})


def test_the_shares_of_a_batch_hold_the_vendor_amount() -> None:
    usage = {"cost": 0.1, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.9}}

    shares = share_batch_cost(usage, {"a": build_usage(1), "b": build_usage(3)})

    assert sum(shares.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("batch_usage", "usage"),
    [
        (None, build_usage()),
        ({"cost": None}, build_usage()),
        ({"cost": 0.4}, build_usage(cost=0.3)),
        ({"cost": 0.4}, build_usage(0)),
        ({"cost": 0.4}, None),
    ],
)
def test_a_batch_cost_is_not_shared(
    batch_usage: dict[str, Any] | None, usage: CompletionUsage | None
) -> None:
    assert share_batch_cost(batch_usage, {"a": usage}) == {}
