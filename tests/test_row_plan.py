"""An estimate and a real run decide which rows are sent from one plan, so they agree."""

import asyncio
from pathlib import Path

import pandas as pd
import pytest
from pydantic import BaseModel
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from dflow import DFlow
from dflow._cli import main


def metered(answer: object = "ok", delay: float = 0) -> tuple[FunctionModel, list[int]]:
    """Every call uses 10 input and 2 output tokens."""
    sent: list[int] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(1)
        await asyncio.sleep(delay)
        usage = RequestUsage(input_tokens=10, output_tokens=2)
        if info.output_tools:
            args = answer if isinstance(answer, dict) else {"response": answer}
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)], usage=usage)
        return ModelResponse(parts=[TextPart(str(answer))], usage=usage)

    return FunctionModel(respond, model_name="metered"), sent


def test_estimate_of_repeats_that_are_all_asked_is_not_fooled_by_the_cache(tmp_path: Path) -> None:
    model, sent = metered()
    flow = DFlow(model=model, ask_repeats=True, cache=tmp_path / "answers.jsonl")
    same = pd.DataFrame({"review": ["same"] * 6})

    first = flow.estimate(same, prompt="{review}", sample=2)
    second = flow.estimate(same, prompt="{review}", sample=2)
    flow.map_column(same, prompt="{review}", output_column="x")

    assert (first.calls, first.input_tokens) == (6, 60)
    assert (second.calls, second.input_tokens) == (4, 40)
    assert len(sent) == 6


def test_estimate_raises_for_an_unusable_row_before_paying_as_a_run_does() -> None:
    model, sent = metered()
    df = pd.DataFrame({"n": [1, "two", 3]})

    with pytest.raises(ValueError, match="format code"):
        DFlow(model=model).estimate(df, prompt="{n:d}")
    with pytest.raises(ValueError, match="format code"):
        DFlow(model=model).estimate(df.iloc[[1]], prompt="{n:d}", on_error="null")
    assert sent == []


def test_estimate_skips_unusable_rows_when_failures_are_nulled() -> None:
    model, sent = metered()
    df = pd.DataFrame({"n": [1, "two", 3]})

    estimate = DFlow(model=model).estimate(df, prompt="{n:d}", on_error="null")

    assert (estimate.rows, estimate.calls, len(sent)) == (3, 2, 2)


def test_estimate_takes_the_same_arguments_as_map_column_with_a_typed_answer() -> None:
    class Mood(BaseModel):
        mood: str

    model, sent = metered({"mood": "glad"})
    flow = DFlow(model=model)
    df = pd.DataFrame({"review": ["a", "b"]})
    examples = pd.DataFrame({"review": ["c"], "out": ['{"mood": "sad"}']})
    ask = {"prompt": "{review}", "output_column": "out", "output_type": Mood, "examples": examples}

    flow.estimate(df, **ask)
    flow.map_column(df, **ask)

    assert len(sent) == 4


async def test_a_sync_call_in_cleanup_after_a_timeout_runs_to_the_end() -> None:
    model, sent = metered(delay=0.3)
    flow = DFlow(model=model)
    df = pd.DataFrame({"review": ["a"]})
    out = None

    with pytest.raises(TimeoutError):
        try:
            async with asyncio.timeout(0.01):
                await asyncio.sleep(1)
        finally:
            out = flow.map_column(df, prompt="{review}", output_column="x")

    assert out is not None and out["x"].tolist() == ["ok"]
    assert len(sent) == 1


def test_compare_can_name_the_answer_column() -> None:
    model, _sent = metered()
    df = pd.DataFrame({"review": ["a"], "answer": ["ok"]})

    comparison = DFlow(model=model).compare(
        df, prompt="{review}", expected="answer", models=[model], answer_column="got"
    )

    assert comparison.results[0].score.matched == 1


def test_a_format_spec_with_a_comma_or_a_space_is_applied() -> None:
    df = pd.DataFrame({"amount": [1234567], "review": ["x"]})
    flow = DFlow(model="test")

    assert flow.preview(df, prompt="{amount:,}|{amount: >9}|{amount:,.2f}") == [
        "1,234,567|  1234567|1,234,567.00"
    ]
    assert flow.preview(df, prompt='{review: good, bad} {"amount": 1, "b": 2}') == [
        '{review: good, bad} {"amount": 1, "b": 2}'
    ]


def test_preview_and_estimate_on_the_command_line_need_no_out_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reviews = tmp_path / "reviews.csv"
    reviews.write_text("review\ngood\nbad\n")
    base = ["run", str(reviews), "--prompt", "{review}", "--model", "test"]

    assert main([*base, "--preview"]) == 0
    assert main([*base, "--estimate", "--skip-failed"]) == 0
    assert "2 rows: about" in capsys.readouterr().out

    with pytest.raises(SystemExit) as stopped:
        main(base)
    assert stopped.value.code == 1
    assert "--out" in capsys.readouterr().err
