from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from dflow import DFlow, Usage


def priced_model(cost: str | None) -> FunctionModel:
    """Every call uses 12 tokens and, when `cost` is given, reports that price in dollars."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        price: dict[str, Any] = {} if cost is None else {"cost": Decimal(cost)}
        return ModelResponse(
            parts=[TextPart("ok")],
            usage=RequestUsage(input_tokens=10, output_tokens=2, **price),
        )

    return FunctionModel(respond, model_name=f"priced-{cost}")


DF = pd.DataFrame({"review": ["a", "b", "c"]})


def test_cost_adds_up_what_each_call_was_priced_at() -> None:
    flow = DFlow(model=priced_model("0.0015"))

    flow.map_column(DF, prompt="{review}", output_column="x")

    assert flow.last_run.cost == Decimal("0.0045")
    assert str(flow.last_run) == "3 rows: 30 input tokens, 6 output tokens, about $0.0045"


def test_cost_is_unknown_when_the_model_has_no_known_price() -> None:
    flow = DFlow(model=priced_model(None))

    flow.map_column(DF, prompt="{review}", output_column="x")

    assert flow.last_run.cost is None
    assert str(flow.last_run) == "3 rows: 30 input tokens, 6 output tokens"


def test_cost_adds_up_over_calls_and_keeps_a_known_part() -> None:
    priced, unpriced = priced_model("0.0015"), priced_model(None)
    flow = DFlow(model=priced)

    flow.map_column(DF, prompt="{review}", output_column="x")
    flow.map_column(DF, prompt="again {review}", output_column="y", model=unpriced)
    flow.map_column(DF.head(1), prompt="more {review}", output_column="z")

    assert flow.usage.cost == Decimal("0.0060")


def test_cached_rows_cost_nothing(tmp_path: Path) -> None:
    flow = DFlow(model=priced_model("0.0015"), cache=tmp_path / "answers.jsonl")
    flow.map_column(DF, prompt="{review}", output_column="x")

    flow.map_column(DF, prompt="{review}", output_column="x")

    assert flow.last_run.cost is None
    assert flow.usage.cost == Decimal("0.0045")


def test_usage_values_still_compare_equal_without_a_cost() -> None:
    assert Usage(rows=1) + Usage(rows=2) == Usage(rows=3)
    assert (Usage(cost=Decimal("1")) + Usage(cost=Decimal("2"))).cost == Decimal("3")


def test_large_and_tiny_costs_read_sensibly() -> None:
    assert str(Usage(rows=1, cost=Decimal("12.3456"))).endswith("about $12.35")
    assert str(Usage(rows=1, cost=Decimal("0.00004"))).endswith("about $0.00004")
    assert str(Usage(rows=1, cost=Decimal("0.000023142"))).endswith("about $0.000023")
