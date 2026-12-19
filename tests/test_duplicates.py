from pathlib import Path

import pandas as pd
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from dflow import DFlow, Usage


def model(fail_on: str | None = None) -> tuple[FunctionModel, list[str]]:
    calls: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = str(next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart)))
        calls.append(prompt)
        if prompt == fail_on:
            raise RuntimeError("provider exploded")
        return ModelResponse(
            parts=[TextPart(f"{prompt}#{len(calls)}")],
            usage=RequestUsage(input_tokens=10, output_tokens=2),
        )

    return FunctionModel(respond, model_name="dupes"), calls


DF = pd.DataFrame({"review": ["a", "b", "a", "a", "b"]})


def test_rows_that_ask_the_same_thing_are_sent_once() -> None:
    fake, calls = model()

    out = DFlow(model=fake, concurrency=1).map_column(DF, prompt="{review}", output_column="x")

    assert sorted(calls) == ["a", "b"]
    assert out["x"].tolist() == ["a#1", "b#2", "a#1", "a#1", "b#2"]


def test_usage_counts_the_repeats_and_only_the_tokens_paid_for() -> None:
    fake, _calls = model()
    flow = DFlow(model=fake, concurrency=1)

    flow.map_column(DF, prompt="{review}", output_column="x")

    assert flow.last_run == Usage(rows=5, repeated=3, input_tokens=20, output_tokens=4)
    assert str(flow.last_run) == "5 rows (3 repeated): 20 input tokens, 4 output tokens"


def test_a_failed_question_fails_each_row_that_asked_it() -> None:
    fake, calls = model(fail_on="a")

    with pytest.warns(RuntimeWarning, match="3 of 5 rows failed"):
        out = DFlow(model=fake, concurrency=1).map_column(
            DF, prompt="{review}", output_column="x", on_error="null"
        )

    assert out["x"].isna().tolist() == [True, False, True, True, False]
    assert sorted(calls) == ["a", "b"]


def test_every_row_can_be_asked_separately() -> None:
    fake, calls = model()

    out = DFlow(model=fake, concurrency=1, ask_repeats=True).map_column(
        DF, prompt="{review}", output_column="x"
    )

    assert len(calls) == 5
    assert len(set(out["x"])) == 5


def test_progress_still_counts_every_row(capsys: pytest.CaptureFixture[str], monkeypatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "tqdm", None)
    monkeypatch.setitem(sys.modules, "tqdm.auto", None)
    fake, _calls = model()

    DFlow(model=fake, progress=True).map_column(DF, prompt="{review}", output_column="x")

    assert "DFlow: 5/5 rows" in capsys.readouterr().err


def test_repeats_and_the_cache_work_together(tmp_path: Path) -> None:
    fake, calls = model()
    flow = DFlow(model=fake, cache=tmp_path / "answers.jsonl", concurrency=1)

    flow.map_column(DF, prompt="{review}", output_column="x")
    flow.map_column(DF, prompt="{review}", output_column="x")

    assert len(calls) == 2
    assert flow.last_run == Usage(rows=5, from_cache=5)
