"""A row that was sent to the model is paid for, so its answer is kept whatever happens next."""

import asyncio
from pathlib import Path

import pandas as pd
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from dflow import DFlow, TokenBudgetExceeded, Usage


def slow_model(fail_on: str | None = None) -> tuple[FunctionModel, list[str]]:
    """Each call takes a moment, so several are in flight when one fails. 12 tokens a call."""
    calls: list[str] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = str(next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart)))
        calls.append(prompt)
        if prompt == fail_on:
            raise RuntimeError("provider exploded")
        await asyncio.sleep(0.05)
        return ModelResponse(
            parts=[TextPart(f"{prompt}#{len(calls)}")],
            usage=RequestUsage(input_tokens=10, output_tokens=2),
        )

    return FunctionModel(respond, model_name="slow"), calls


DF = pd.DataFrame({"review": ["a", "b", "c", "d", "e", "f", "g", "h"]})


def test_rows_in_flight_when_another_row_raises_are_finished_and_cached(tmp_path: Path) -> None:
    broken, sent = slow_model(fail_on="a")
    flow = DFlow(model=broken, concurrency=4, cache=tmp_path / "answers.jsonl")

    with pytest.raises(RuntimeError, match="provider exploded"):
        flow.map_column(DF, prompt="{review}", output_column="x")

    assert sorted(sent) == ["a", "b", "c", "d"]
    assert flow.last_run == Usage(rows=3, input_tokens=30, output_tokens=6)

    fixed, sent_again = slow_model()
    DFlow(model=fixed, cache=tmp_path / "answers.jsonl").map_column(
        DF, prompt="{review}", output_column="x"
    )
    assert sorted(sent_again) == ["a", "e", "f", "g", "h"]


def test_rows_in_flight_when_the_budget_runs_out_are_counted() -> None:
    model, sent = slow_model()
    flow = DFlow(model=model, concurrency=4, token_budget=1)

    with pytest.raises(TokenBudgetExceeded):
        flow.map_column(DF, prompt="{review}", output_column="x")

    assert flow.usage.rows == len(sent) == 4
    assert flow.usage.input_tokens == 40


async def test_two_calls_at_once_share_one_budget() -> None:
    model, sent = slow_model()
    flow = DFlow(model=model, concurrency=1, token_budget=24)

    with pytest.warns(RuntimeWarning, match="TokenBudgetExceeded"):
        results = await _both(flow)

    assert not any(isinstance(result, Exception) for result in results)
    # Each call alone would send two rows before reaching the budget, four in all. Sharing one
    # count stops them after two or three, depending on which answer lands first.
    assert len(sent) in (2, 3)
    assert flow.usage.input_tokens == 10 * len(sent)


async def _both(flow: DFlow) -> list[object]:
    return list(
        await asyncio.gather(
            flow.amap_column(
                DF.head(3), prompt="first {review}", output_column="x", on_error="null"
            ),
            flow.amap_column(
                DF.head(3), prompt="second {review}", output_column="x", on_error="null"
            ),
            return_exceptions=True,
        )
    )


def test_asking_every_row_keeps_one_cached_answer_per_row(tmp_path: Path) -> None:
    df = pd.DataFrame({"review": ["same", "same", "same"]})
    model, sent = slow_model()
    flow = DFlow(model=model, ask_repeats=True, concurrency=1, cache=tmp_path / "answers.jsonl")

    first = flow.map_column(df, prompt="{review}", output_column="x")
    second = flow.map_column(df, prompt="{review}", output_column="x")

    assert len(set(first["x"])) == 3
    assert second["x"].tolist() == first["x"].tolist()
    assert len(sent) == 3
