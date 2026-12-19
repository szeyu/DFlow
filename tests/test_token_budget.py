from pathlib import Path

import pandas as pd
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from dflow import DFlow, TokenBudgetExceeded, Usage


def metered_model() -> tuple[FunctionModel, list[int]]:
    """Every call costs 10 input tokens and 2 output tokens: 12 in all."""
    calls: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(1)
        return ModelResponse(
            parts=[TextPart("ok")], usage=RequestUsage(input_tokens=10, output_tokens=2)
        )

    return FunctionModel(respond, model_name="metered"), calls


DF = pd.DataFrame({"review": ["a", "b", "c", "d", "e"]})


def test_run_stops_with_an_error_once_the_budget_is_spent() -> None:
    model, calls = metered_model()
    flow = DFlow(model=model, token_budget=24, concurrency=1)

    with pytest.raises(TokenBudgetExceeded, match="24"):
        flow.map_column(DF, prompt="{review}", output_column="x")

    assert len(calls) == 2
    assert flow.last_run == Usage(rows=2, input_tokens=20, output_tokens=4)


def test_with_errors_nulled_the_rows_past_the_budget_are_left_empty() -> None:
    model, calls = metered_model()
    flow = DFlow(model=model, token_budget=24, concurrency=1)

    with pytest.warns(RuntimeWarning, match="3 of 5 rows failed.*TokenBudgetExceeded"):
        out = flow.map_column(DF, prompt="{review}", output_column="x", on_error="null")

    assert out["x"].isna().tolist() == [False, False, True, True, True]
    assert len(calls) == 2


def test_the_budget_covers_every_call_made_with_the_flow() -> None:
    model, calls = metered_model()
    flow = DFlow(model=model, token_budget=24, concurrency=1)
    flow.map_column(DF.head(2), prompt="{review}", output_column="x")

    with pytest.raises(TokenBudgetExceeded):
        flow.map_column(DF.head(1), prompt="again {review}", output_column="y")

    assert len(calls) == 2


def test_rows_already_in_the_cache_are_answered_even_when_the_budget_is_spent(
    tmp_path: Path,
) -> None:
    model, calls = metered_model()
    flow = DFlow(model=model, token_budget=24, concurrency=1, cache=tmp_path / "answers.jsonl")
    flow.map_column(DF.head(2), prompt="{review}", output_column="x")

    out = flow.map_column(DF.head(2), prompt="{review}", output_column="x")

    assert out["x"].tolist() == ["ok", "ok"]
    assert len(calls) == 2


def test_no_budget_means_no_limit() -> None:
    model, calls = metered_model()

    DFlow(model=model).map_column(DF, prompt="{review}", output_column="x")

    assert len(calls) == 5


def test_a_budget_below_one_is_rejected() -> None:
    with pytest.raises(ValueError, match="token_budget"):
        DFlow(model="test", token_budget=0)


def test_usage_says_row_for_one_and_rows_for_more() -> None:
    assert str(Usage(rows=1, input_tokens=10, output_tokens=2)).startswith("1 row:")
    assert str(Usage(rows=2)).startswith("2 rows:")
