from decimal import Decimal
from typing import Any

import pandas as pd
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from dflow import DFlow, Estimate


def metered_model(cost: str | None = None) -> tuple[FunctionModel, list[int]]:
    """Every call uses 10 input and 2 output tokens, priced at `cost` dollars when given."""
    calls: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(1)
        price: dict[str, Any] = {} if cost is None else {"cost": Decimal(cost)}
        return ModelResponse(
            parts=[TextPart("ok")], usage=RequestUsage(input_tokens=10, output_tokens=2, **price)
        )

    return FunctionModel(respond, model_name="metered"), calls


HUNDRED = pd.DataFrame({"review": [f"review {i}" for i in range(100)]})


def test_estimate_runs_a_few_rows_and_scales_up() -> None:
    model, calls = metered_model(cost="0.001")
    flow = DFlow(model=model)

    estimate = flow.estimate(HUNDRED, prompt="{review}")

    assert len(calls) == 5
    assert estimate == Estimate(
        rows=100, calls=100, sampled=5, input_tokens=1000, output_tokens=200, cost=Decimal("0.1")
    )
    assert str(estimate) == (
        "100 rows: about 1,000 input tokens, 200 output tokens, about $0.10 (from 5 sample rows)"
    )


def test_estimate_counts_repeated_rows_once() -> None:
    model, calls = metered_model()
    df = pd.DataFrame({"review": ["a", "b", "c", "d"] * 25})

    estimate = DFlow(model=model).estimate(df, prompt="{review}")

    assert len(calls) == 4
    assert (estimate.rows, estimate.calls, estimate.sampled) == (100, 4, 4)
    assert (estimate.input_tokens, estimate.output_tokens) == (40, 8)
    assert estimate.cost is None


def test_estimate_with_ask_repeats_counts_every_row() -> None:
    model, _calls = metered_model()
    df = pd.DataFrame({"review": ["a"] * 20})

    estimate = DFlow(model=model, ask_repeats=True).estimate(df, prompt="{review}")

    assert (estimate.calls, estimate.input_tokens) == (20, 200)


def test_the_sample_is_spread_over_the_frame_and_its_size_can_be_set() -> None:
    seen: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(
            str(next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart)))
        )
        return ModelResponse(parts=[TextPart("ok")])

    DFlow(model=FunctionModel(respond), concurrency=1).estimate(
        HUNDRED, prompt="{review}", sample=3
    )

    assert sorted(seen) == ["review 0", "review 50", "review 99"]


def test_the_sample_is_paid_for_and_shows_in_usage() -> None:
    model, _calls = metered_model()
    flow = DFlow(model=model)

    flow.estimate(HUNDRED, prompt="{review}")

    assert (flow.usage.rows, flow.usage.input_tokens) == (5, 50)


def test_estimate_of_an_empty_frame_is_zero_and_calls_nothing() -> None:
    model, calls = metered_model()

    estimate = DFlow(model=model).estimate(HUNDRED.head(0), prompt="{review}")

    assert calls == []
    assert (estimate.rows, estimate.calls, estimate.input_tokens) == (0, 0, 0)


async def test_async_form_and_typed_output() -> None:
    model, calls = metered_model()

    estimate = await DFlow(model=model).aestimate(
        HUNDRED, prompt="{review}", output_type=str, system_prompt="Be brief.", sample=2
    )

    assert len(calls) == 2
    assert estimate.sampled == 2


def test_a_sample_below_one_is_rejected() -> None:
    with pytest.raises(ValueError, match="sample"):
        DFlow(model="test").estimate(HUNDRED, prompt="{review}", sample=0)
