import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from dflow import DFlow
from dflow._cli import main

posix_only = pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX file modes"
)


def metered() -> tuple[FunctionModel, list[int]]:
    sent: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(1)
        return ModelResponse(
            parts=[TextPart("ok")], usage=RequestUsage(input_tokens=10, output_tokens=2)
        )

    return FunctionModel(respond, model_name="m"), sent


@pytest.fixture
def reviews(tmp_path: Path) -> Path:
    path = tmp_path / "reviews.csv"
    path.write_text("review\ngood\nbad\n")
    return path


def run(reviews: Path, *more: object) -> int:
    base = ["run", str(reviews), "--prompt", "{review}", "--model", "test", "--quiet"]
    return main([*base, *map(str, more)])


@posix_only
def test_an_output_file_that_cannot_be_written_is_refused_before_the_run(
    reviews: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, cache = tmp_path / "out.csv", tmp_path / "answers.jsonl"
    out.write_text("old\n")
    out.chmod(0o444)

    with pytest.raises(SystemExit):
        run(reviews, "--out", out, "--cache", cache)

    assert "cannot write" in capsys.readouterr().err
    assert not cache.exists() or cache.read_text() == ""
    assert out.read_text() == "old\n"


def test_an_output_that_is_a_folder_is_refused_and_a_probe_leaves_no_file_behind(
    reviews: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "d.csv"
    folder.mkdir()

    with pytest.raises(SystemExit):
        run(reviews, "--out", folder)
    assert "cannot write" in capsys.readouterr().err

    out = tmp_path / "out.csv"
    with pytest.raises(SystemExit):
        run(tmp_path / "missing.csv", "--out", out)
    assert not out.exists()


def test_reaching_the_token_budget_on_the_command_line_says_how_to_keep_the_rows(
    reviews: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        run(reviews, "--out", tmp_path / "out.csv", "--token-budget", "1", "--concurrency", "1")

    said = capsys.readouterr().err
    assert "token budget" in said
    assert "--cache" in said and "--skip-failed" in said


def test_an_answer_stored_after_a_line_cut_short_is_read_back(tmp_path: Path) -> None:
    cache = tmp_path / "answers.jsonl"
    cache.write_text('{"key": "abc", "val')
    model, sent = metered()
    df = pd.DataFrame({"review": ["a", "b"]})

    for _ in range(2):
        DFlow(model=model, cache=cache).map_column(df, prompt="{review}", output_column="x")

    assert len(sent) == 2


@posix_only
def test_a_read_only_cache_works_while_every_row_is_in_it(tmp_path: Path) -> None:
    cache = tmp_path / "answers.jsonl"
    model, sent = metered()
    df = pd.DataFrame({"review": ["a", "b"]})
    ask: dict[str, Any] = {"prompt": "{review}", "output_column": "x"}
    DFlow(model=model, cache=cache).map_column(df, **ask)
    cache.chmod(0o444)
    try:
        out = DFlow(model=model, cache=cache).map_column(df, **ask)
        with pytest.raises(OSError, match="cache"):
            DFlow(model=model, cache=cache).map_column(df, prompt="new {review}", output_column="x")
    finally:
        cache.chmod(0o644)

    assert out["x"].tolist() == ["ok", "ok"]
    assert len(sent) == 2
