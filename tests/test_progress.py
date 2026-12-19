import sys

import pandas as pd
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dflow import DFlow


def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    prompt = next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart))
    if prompt == "explode":
        raise RuntimeError("provider exploded")
    return ModelResponse(parts=[TextPart("ok")])


MODEL = FunctionModel(respond, model_name="progress")
DF = pd.DataFrame({"review": ["a", "b", "c"]})


@pytest.fixture(params=["tqdm", "plain"])
def renderer(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run each test with tqdm installed and with it missing."""
    if request.param == "plain":
        monkeypatch.setitem(sys.modules, "tqdm", None)
        monkeypatch.setitem(sys.modules, "tqdm.auto", None)
    return request.param


def test_progress_counts_up_to_the_number_of_rows(
    renderer: str, capsys: pytest.CaptureFixture[str]
) -> None:
    DFlow(model=MODEL, progress=True).map_column(DF, prompt="{review}", output_column="x")

    assert "3/3" in capsys.readouterr().err


def test_nothing_is_printed_unless_asked(renderer: str, capsys: pytest.CaptureFixture[str]) -> None:
    DFlow(model=MODEL).map_column(DF, prompt="{review}", output_column="x")

    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == ""


def test_progress_can_be_set_for_one_call(
    renderer: str, capsys: pytest.CaptureFixture[str]
) -> None:
    quiet, loud = DFlow(model=MODEL), DFlow(model=MODEL, progress=True)

    quiet.map_column(DF, prompt="{review}", output_column="x", progress=True)
    assert "3/3" in capsys.readouterr().err

    loud.map_column(DF, prompt="{review}", output_column="x", progress=False)
    assert capsys.readouterr().err == ""


def test_failed_rows_still_move_the_count(
    renderer: str, capsys: pytest.CaptureFixture[str]
) -> None:
    df = pd.DataFrame({"review": ["a", "explode", "c"]})

    with pytest.warns(RuntimeWarning):
        DFlow(model=MODEL, progress=True).map_column(
            df, prompt="{review}", output_column="x", on_error="null"
        )

    assert "3/3" in capsys.readouterr().err


def test_rows_from_the_cache_move_the_count(
    renderer: str, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    flow = DFlow(model=MODEL, cache=tmp_path / "answers.jsonl")
    flow.map_column(DF, prompt="{review}", output_column="x")

    flow.map_column(DF, prompt="{review}", output_column="x", progress=True)

    assert "3/3" in capsys.readouterr().err


def test_plain_progress_on_a_long_run_prints_a_few_lines_not_one_per_row(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "tqdm", None)
    monkeypatch.setitem(sys.modules, "tqdm.auto", None)
    df = pd.DataFrame({"review": ["a"] * 200})

    DFlow(model=MODEL, progress=True).map_column(df, prompt="{review}", output_column="x")

    lines = capsys.readouterr().err.splitlines()
    assert lines[-1] == "DFlow: 200/200 rows"
    assert len(lines) <= 11
