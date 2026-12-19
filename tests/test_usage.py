from pathlib import Path

import pandas as pd
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from dflow import DFlow, Usage


def metered_model(fail_on: str | None = None) -> FunctionModel:
    """Every call reports 10 input tokens and 2 output tokens."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart))
        if prompt == fail_on:
            raise RuntimeError("provider exploded")
        return ModelResponse(
            parts=[TextPart("ok")], usage=RequestUsage(input_tokens=10, output_tokens=2)
        )

    return FunctionModel(respond, model_name="metered")


DF = pd.DataFrame({"review": ["a", "b", "c"]})


def test_last_run_reports_rows_and_tokens() -> None:
    flow = DFlow(model=metered_model())

    flow.map_column(DF, prompt="{review}", output_column="x")

    assert flow.last_run == Usage(rows=3, input_tokens=30, output_tokens=6)


def test_usage_adds_up_over_every_call_on_the_flow() -> None:
    flow = DFlow(model=metered_model())

    out = flow.map_column(DF, prompt="{review}", output_column="x")
    flow.map_column(out.head(1), prompt="{x}", output_column="y")

    assert flow.last_run == Usage(rows=1, input_tokens=10, output_tokens=2)
    assert flow.usage == Usage(rows=4, input_tokens=40, output_tokens=8)


def test_a_new_flow_has_used_nothing() -> None:
    flow = DFlow(model=metered_model())

    assert flow.usage == Usage()
    assert flow.last_run == Usage()


def test_failed_rows_are_counted_and_cost_nothing() -> None:
    flow = DFlow(model=metered_model(fail_on="b"))

    with pytest.warns(RuntimeWarning):
        flow.map_column(DF, prompt="{review}", output_column="x", on_error="null")

    assert flow.last_run == Usage(rows=3, failed=1, input_tokens=20, output_tokens=4)


def test_rows_answered_from_the_cache_cost_no_tokens(tmp_path: Path) -> None:
    flow = DFlow(model=metered_model(), cache=tmp_path / "answers.jsonl")

    flow.map_column(DF.head(2), prompt="{review}", output_column="x")
    flow.map_column(DF, prompt="{review}", output_column="x")

    assert flow.last_run == Usage(rows=3, from_cache=2, input_tokens=10, output_tokens=2)


def test_usage_reads_as_a_sentence() -> None:
    usage = Usage(rows=1200, from_cache=200, failed=3, input_tokens=340_000, output_tokens=28_000)

    assert str(usage) == (
        "1,200 rows (200 from cache, 3 failed): 340,000 input tokens, 28,000 output tokens"
    )
    assert str(Usage(rows=2, input_tokens=20, output_tokens=4)) == (
        "2 rows: 20 input tokens, 4 output tokens"
    )


def test_a_call_that_raises_still_reports_the_rows_it_paid_for() -> None:
    flow = DFlow(model=metered_model(fail_on="c"), concurrency=1)
    flow.map_column(DF.head(1), prompt="{review}", output_column="x")

    with pytest.raises(RuntimeError, match="provider exploded"):
        flow.map_column(DF, prompt="{review}", output_column="x")

    assert flow.last_run == Usage(rows=2, input_tokens=20, output_tokens=4)
    assert flow.usage == Usage(rows=3, input_tokens=30, output_tokens=6)
